import types
from types import SimpleNamespace

import pytest

from app.model import regex_fallback
from app.model.postprocess import Span


def _enable_fallback(monkeypatch, enabled: bool = True):
    # Replace get_settings in the regex_fallback module to control ENABLE_REGEX_FALLBACK
    monkeypatch.setattr(
        regex_fallback,
        "get_settings",
        lambda: SimpleNamespace(ENABLE_REGEX_FALLBACK=enabled),
        raising=True,
    )


def test_detect_volume_and_percent_matches(monkeypatch):
    _enable_fallback(monkeypatch, True)
    text = "Товар 1 л, маленькая 500ml банка и скидка 2,5 % сегодня"
    toks = regex_fallback.detect_fallback(text)
    # Expect to find 1 л, 500ml, 2,5 %
    texts = [t.text for t in toks]
    labels = [t.label.value for t in toks]
    assert "1 л" in texts or "1 л" in [t for t in texts]  # presence check
    assert "500ml" in texts
    assert "2,5 %" in texts or "2,5 %" in texts
    assert "B-VOLUME" in labels
    assert "B-PERCENT" in labels
    # offsets sanity: start < end and substring matches
    for t in toks:
        assert t.start < t.end
        assert text[t.start:t.end] == t.text


def test_merge_with_model_spans_prefers_numeric(monkeypatch):
    _enable_fallback(monkeypatch, True)
    text = "Coca-Cola 500ml bottle"
    # model incorrectly predicted BRAND covering "Coca-Cola 500ml" (0..15)
    model_spans = [Span(start_index=0, end_index=15, entity="B-BRAND")]
    fallback_toks = regex_fallback.detect_fallback(text)
    merged = regex_fallback.merge_with_model_spans(model_spans, fallback_toks, source_text=text)
    # Ensure the numeric VOLUME span wins and BRAND is discarded
    assert any(s.entity == "B-VOLUME" for s in merged)
    assert not any(s.entity == "B-BRAND" for s in merged)


def test_toggle_disable_fallback(monkeypatch):
    _enable_fallback(monkeypatch, False)
    text = "1 л 500ml 2,5 %"
    toks = regex_fallback.detect_fallback(text)
    assert toks == []


def test_integration_with_postprocess(monkeypatch):
    _enable_fallback(monkeypatch, True)
    text = "Напиток 0.5 л и акция 20% сегодня"
    # Model predicts a TYPE covering "Напиток 0.5 л и акция" (overlaps both)
    model_spans = [Span(start_index=0, end_index=23, entity="B-TYPE")]
    fallback_toks = regex_fallback.detect_fallback(text)
    final = regex_fallback.merge_with_model_spans(model_spans, fallback_toks, source_text=text)
    # final spans should be non-overlapping and numeric spans (VOLUME/PERCENT) should be present
    # verify no overlaps
    for i in range(len(final)):
        for j in range(i + 1, len(final)):
            a = final[i]
            b = final[j]
            assert not (a.start_index < b.end_index and b.start_index < a.end_index)
    # ensure at least one numeric entity present
    assert any(s.entity in ("B-VOLUME", "B-PERCENT") for s in final)
