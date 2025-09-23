# ruff: noqa: RUF001  # Intentional Cyrillic/emoji test data
from app.model.postprocess import TokenLabel, Span, token_labels_to_spans, merge_token_labels, resolve_overlaps
import pytest

def assert_spans_equal(actual, expected):
    assert len(actual) == len(expected), f"expected {len(expected)} spans, got {len(actual)}: {actual}"
    for a, e in zip(actual, expected, strict=True):
        assert a.start_index == e.start_index and a.end_index == e.end_index and a.entity == e.entity, (
            f"span mismatch: got {a}, expected {e}"
        )

def test_merge_adjacent_same_type_including_spaces():
    # "партия 1 кг" -> TYPE(0,6), VOLUME(7,11)
    text = "партия 1 кг"
    toks = [
        TokenLabel("партия", 0, 6, "B-TYPE"),
        TokenLabel(" ", 6, 7, "O"),
        TokenLabel("1", 7, 8, "B-VOLUME"),
        TokenLabel(" ", 8, 9, "O"),
        TokenLabel("кг", 9, 11, "I-VOLUME"),
    ]
    spans = token_labels_to_spans(toks, source_text=text)
    expected = [Span(0, 6, "B-TYPE"), Span(7, 11, "B-VOLUME")]
    assert_spans_equal(spans, expected)

def test_overlap_resolution_priority():
    # BRAND covers 0-8, VOLUME covers 5-8 -> VOLUME should win
    text = "бренд100"
    toks = [
        TokenLabel("бренд100", 0, 8, "B-BRAND"),
        TokenLabel("100", 5, 8, "B-VOLUME"),
    ]
    spans = token_labels_to_spans(toks, source_text=text)
    expected = [Span(5, 8, "B-VOLUME")]
    assert_spans_equal(spans, expected)

def test_unicode_boundaries():
    # Use Cyrillic + emoji + PERCENT expression to ensure char indices are honored
    # text positions: "а"(0-1), "🔥"(1-2), "б"(2-3), " "(3-4), "50%"(4-7)
    text = "а🔥б 50%"
    toks = [
        TokenLabel("а", 0, 1, "O"),
        TokenLabel("🔥", 1, 2, "O"),
        TokenLabel("б", 2, 3, "B-TYPE"),
        TokenLabel(" ", 3, 4, "O"),
        TokenLabel("50%", 4, 7, "B-PERCENT"),
    ]
    spans = token_labels_to_spans(toks, source_text=text)
    expected = [Span(2, 3, "B-TYPE"), Span(4, 7, "B-PERCENT")]
    assert_spans_equal(spans, expected)

def test_empty_whitespace_input_returns_empty():
    # empty token list
    assert token_labels_to_spans([], source_text="") == []
    # tokens labeled O with whitespace-only source_text
    toks = [TokenLabel(" ", 0, 1, "O"), TokenLabel("  ", 1, 3, "O")]
    assert token_labels_to_spans(toks, source_text="   ") == []

def test_hyphenated_word_handling():
    # "супер-пакет" indices: "супер"(0-5), "-"(5-6), "пакет"(6-11)
    text = "супер-пакет"
    toks = [
        TokenLabel("супер", 0, 5, "B-TYPE"),
        TokenLabel("-", 5, 6, "O"),
        TokenLabel("пакет", 6, 11, "I-TYPE"),
    ]
    spans = token_labels_to_spans(toks, source_text=text)
    # expect merge across hyphen into single TYPE span
    expected = [Span(0, 11, "B-TYPE")]
    assert_spans_equal(spans, expected)


def test_token_labels_to_spans_merges_bio_sequence():
    text = "fresh cow milk 2 l Brand Y"
    toks = [
        TokenLabel("fresh", 0, 5, "B-TYPE"),
        TokenLabel(" ", 5, 6, "O"),
        TokenLabel("cow", 6, 9, "I-TYPE"),
        TokenLabel(" ", 9, 10, "O"),
        TokenLabel("milk", 10, 14, "I-TYPE"),
        TokenLabel(" ", 14, 15, "O"),
        TokenLabel("2", 15, 16, "B-VOLUME"),
        TokenLabel(" ", 16, 17, "O"),
        TokenLabel("l", 17, 18, "I-VOLUME"),
        TokenLabel(" ", 18, 19, "O"),
        TokenLabel("Brand", 19, 24, "B-BRAND"),
        TokenLabel(" ", 24, 25, "O"),
        TokenLabel("Y", 25, 26, "I-BRAND"),
    ]
    spans = token_labels_to_spans(toks, source_text=text)
    expected = [
        Span(0, 14, "B-TYPE"),
        Span(15, 18, "B-VOLUME"),
        Span(19, 26, "B-BRAND"),
    ]
    assert_spans_equal(spans, expected)
