"""
app/model/postprocess.py

BIO post-processing utilities.

Exports:
- TokenLabel: dataclass for token-level label with offsets
- Span: dataclass for output spans (start_index, end_index exclusive, entity)
- merge_token_labels(token_labels, source_text=None) -> List[Span]
- resolve_overlaps(spans) -> List[Span]
- token_labels_to_spans(token_labels, source_text=None) -> List[Span]

Notes:
- Token offsets are expected to be Unicode character indices (Python string indices).
- source_text is optional but recommended. When provided, whitespace checks between tokens
  use source_text[prev.end:cur.start] to decide merges across gaps.
- Overlaps are resolved by keeping a single winning span per overlap group.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from app.model.types import Label

# Public dataclasses
@dataclass(frozen=True)
class TokenLabel:
    """
    Represents a single token with its label and character offsets.

    Attributes:
        text: token text (for convenience; not used to compute offsets)
        start: start char index (inclusive)
        end: end char index (exclusive)
        label: BIO label from :class:`app.model.types.Label`
    """

    text: str
    start: int
    end: int
    label: Label

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"Invalid offsets: start={self.start}, end={self.end}")
        object.__setattr__(self, "label", Label.from_value(self.label))


@dataclass(frozen=True)
class Span:
    """
    Output entity span.

    Attributes:
        start_index: inclusive start char index
        end_index: exclusive end char index
        entity: label string (BIO tag, e.g. "B-TYPE")
    """

    start_index: int
    end_index: int
    entity: str


# Internal constants for priority comparisons (based on base label)
_HIGH_PRIORITY_BASES = {"VOLUME", "PERCENT"}
_LABEL_ORDER = {"VOLUME": 4, "PERCENT": 3, "BRAND": 2, "TYPE": 1}


def _normalize_token(token: TokenLabel | object) -> TokenLabel:
    """Coerce objects with token-like attributes into TokenLabel."""
    if isinstance(token, TokenLabel):
        return token

    text = getattr(token, "text", "")
    start = int(getattr(token, "start", 0))
    end = int(getattr(token, "end", 0))
    label = getattr(token, "label", Label.O)
    return TokenLabel(text=text, start=start, end=end, label=label)


def _can_merge(current_end: int, next_start: int, source_text: Optional[str]) -> bool:
    """Return True if two segments should be merged based on position and gap."""
    if next_start <= current_end:
        return True
    if source_text is None:
        return False
    if current_end < 0 or next_start > len(source_text) or current_end >= next_start:
        return False
    gap = source_text[current_end:next_start]
    if not gap:
        return False
    if gap.isspace():
        return True
    return all(not ch.isalnum() for ch in gap)


def merge_token_labels(token_labels: List[TokenLabel], source_text: Optional[str] = None) -> List[Span]:
    """
    Merge BIO token labels into candidate spans while preserving entity boundaries.

    - Filters out tokens labeled "O".
    - Collapses B- followed by I- tokens of the same base label into a single span.
    - Maintains the leading B- tag for the merged span to mark entity start.
    """
    if source_text is not None and source_text.strip() == "":
        return []

    normalized = [_normalize_token(t) for t in token_labels]
    filtered = [t for t in normalized if t.label != Label.O]
    if not filtered:
        return []

    filtered.sort(key=lambda t: (t.start, -t.end))

    merged: List[Span] = []
    current = None  # type: Optional[dict]

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        merged.append(
            Span(
                start_index=current["start"],
                end_index=current["end"],
                entity=current["label"].value,
            )
        )
        current = None

    for tok in filtered:
        label = tok.label
        base = label.base
        prefix = label.prefix

        if current is None:
            span_label = label if label.is_begin() or label is Label.O else Label.from_value(f"B-{base}")
            current = {"start": tok.start, "end": tok.end, "base": base, "label": span_label}
            continue

        assert current is not None
        same_base = base == current["base"]
        if same_base and label.is_inside() and _can_merge(current["end"], tok.start, source_text):
            current["end"] = max(current["end"], tok.end)
            continue

        if same_base and label.is_begin() and _can_merge(current["end"], tok.start, source_text):
            flush()
            current = {"start": tok.start, "end": tok.end, "base": base, "label": label}
            continue

        flush()
        span_label = label if label.is_begin() or label is Label.O else Label.from_value(f"B-{base}")
        current = {"start": tok.start, "end": tok.end, "base": base, "label": span_label}

    flush()
    merged.sort(key=lambda s: (s.start_index, s.end_index))
    return merged


def _spans_overlap(a: Span, b: Span) -> bool:
    return (a.start_index < b.end_index) and (b.start_index < a.end_index)


def _choose_winner(spans: List[Span]) -> Span:
    """
    Choose winner from a list of overlapping spans according to rules:
    1. Prefer spans whose base label is in `_HIGH_PRIORITY_BASES`.
    2. Prefer the longest span (end - start).
    3. Tie-breaker by base label precedence: VOLUME > PERCENT > BRAND > TYPE.
    4. Final fallback: leftmost (smallest start_index, then longest).
    """
    annotated: List[Tuple[Span, Label]] = [(span, Label.from_value(span.entity)) for span in spans]

    high = [item for item in annotated if item[1].base in _HIGH_PRIORITY_BASES]
    candidates = high if high else annotated

    max_len = max((span.end_index - span.start_index) for span, _ in candidates)
    candidates = [item for item in candidates if (item[0].end_index - item[0].start_index) == max_len]

    best_order = max((_LABEL_ORDER.get(label.base, 0) for _, label in candidates))
    candidates = [item for item in candidates if _LABEL_ORDER.get(item[1].base, 0) == best_order]

    candidates.sort(key=lambda item: (item[0].start_index, -(item[0].end_index - item[0].start_index)))
    return candidates[0][0]


def resolve_overlaps(spans: List[Span]) -> List[Span]:
    """
    Resolve overlapping spans by selecting a single winner per overlap group.
    """
    if not spans:
        return []

    spans_sorted = sorted(spans, key=lambda s: (s.start_index, -s.end_index))
    result: List[Span] = []
    i = 0
    n = len(spans_sorted)

    while i < n:
        group = [spans_sorted[i]]
        j = i + 1
        while j < n:
            next_span = spans_sorted[j]
            if any(_spans_overlap(next_span, g) for g in group):
                group.append(next_span)
                j += 1
            else:
                break

        if len(group) == 1:
            result.append(group[0])
        else:
            result.append(_choose_winner(group))

        i = j

    result.sort(key=lambda s: s.start_index)
    cleaned: List[Span] = []
    for span in result:
        if not cleaned or not _spans_overlap(cleaned[-1], span):
            cleaned.append(span)
    return cleaned


def token_labels_to_spans(token_labels: List[TokenLabel], source_text: Optional[str] = None) -> List[Span]:
    """
    Convenience pipeline: merge token labels then resolve overlaps.
    """
    merged = merge_token_labels(token_labels, source_text=source_text)
    return resolve_overlaps(merged)


# Small usage example (doctest-style comment)
#
# >>> from app.model.postprocess import TokenLabel, token_labels_to_spans
# >>> text = "партия 1 кг"
# >>> toks = [TokenLabel("партия", 0, 6, "B-TYPE"), TokenLabel(" ", 6,7,"O"),
# ...         TokenLabel("1",7,8,"B-VOLUME"), TokenLabel(" ",8,9,"O"),
# ...         TokenLabel("кг",9,11,"I-VOLUME")]
# >>> token_labels_to_spans(toks, source_text=text)
# [Span(start_index=0, end_index=6, entity='B-TYPE'), Span(start_index=7, end_index=11, entity='B-VOLUME')]
#
# Note: token offsets must match the source_text's character indices (Unicode-aware).


__all__ = ["TokenLabel", "Span", "merge_token_labels", "resolve_overlaps", "token_labels_to_spans"]
