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
  use source_text[prev.end:cur.start].isspace() to decide merges across gaps.
- The implementation prefers discarding losing spans when resolving overlaps (MVP).
"""
from dataclasses import dataclass
from typing import List, Optional, Literal, Tuple

Label = Literal["TYPE", "BRAND", "VOLUME", "PERCENT", "O"]

# Public dataclasses
@dataclass(frozen=True)
class TokenLabel:
    """
    Represents a single token with its label and character offsets.

    Attributes:
        text: token text (for convenience; not used to compute offsets)
        start: start char index (inclusive)
        end: end char index (exclusive)
        label: one of "TYPE","BRAND","VOLUME","PERCENT","O"
    """
    text: str
    start: int
    end: int
    label: Label

@dataclass(frozen=True)
class Span:
    """
    Output entity span.

    Attributes:
        start_index: inclusive start char index
        end_index: exclusive end char index
        entity: label string ("TYPE","BRAND","VOLUME","PERCENT")
    """
    start_index: int
    end_index: int
    entity: str

# Internal constants for priority
_HIGH_PRIORITY = {"VOLUME", "PERCENT"}
_LABEL_ORDER = {"VOLUME": 4, "PERCENT": 3, "BRAND": 2, "TYPE": 1}

def _is_whitespace_slice(source_text: str, a: int, b: int) -> bool:
    """
    Return True if source_text[a:b] exists and is all whitespace.
    If indices are out of range or empty, return False.
    """
    if a < 0 or b < 0 or a >= len(source_text) or b > len(source_text) or a >= b:
        return False
    return source_text[a:b].isspace()

def merge_token_labels(token_labels: List[TokenLabel], source_text: Optional[str] = None) -> List[Span]:
    """
    Merge adjacent token labels of the same type into candidate spans.

    Rules:
    - Filters out tokens labeled "O".
    - If source_text is provided and source_text.strip() is empty -> returns [].
    - Merges tokens with same label when:
        * their ranges touch (prev.end == cur.start) OR
        * there is only whitespace between them in source_text (source_text[prev.end:cur.start].isspace()) OR
        * they overlap (cur.start <= prev.end)
    - Merged span start = first.start, end = last.end (end exclusive).
    - Returns spans sorted by start_index.
    """
    # Filter out O labels
    filtered = [t for t in token_labels if t.label != "O"]
    if not filtered:
        return []

    if source_text is not None and source_text.strip() == "":
        return []

    # Sort by start to be deterministic
    filtered.sort(key=lambda t: (t.start, -t.end))

    merged: List[Span] = []
    cur_start = filtered[0].start
    cur_end = filtered[0].end
    cur_label = filtered[0].label

    for tok in filtered[1:]:
        # If same label candidate to merge
        if tok.label == cur_label:
            touching_or_overlap = tok.start <= cur_end  # overlap or touch
            mergeable_gap = False
            if (not touching_or_overlap) and source_text is not None:
                # check gap slice
                a, b = cur_end, tok.start
                if a < b and a >= 0 and b <= len(source_text):
                    gap = source_text[a:b]
                    # merge if gap is whitespace or consists only of non-alphanumeric characters
                    if gap.isspace():
                        mergeable_gap = True
                    else:
                        # if every character in gap is not alphanumeric, treat as punctuation (hyphen/dash)
                        if gap and all(not ch.isalnum() for ch in gap):
                            mergeable_gap = True

            if touching_or_overlap or mergeable_gap:
                # merge
                cur_end = max(cur_end, tok.end)
                continue

        # otherwise, flush current and start new
        merged.append(Span(start_index=cur_start, end_index=cur_end, entity=cur_label))
        cur_start = tok.start
        cur_end = tok.end
        cur_label = tok.label

    # flush last
    merged.append(Span(start_index=cur_start, end_index=cur_end, entity=cur_label))

    # Ensure sorted and non-overlapping ordering (overlaps resolved later)
    merged.sort(key=lambda s: s.start_index)
    return merged

def _spans_overlap(a: Span, b: Span) -> bool:
    return (a.start_index < b.end_index) and (b.start_index < a.end_index)

def _choose_winner(spans: List[Span]) -> Span:
    """
    Choose winner from a list of overlapping spans according to rules:
    1. If any span has label in _HIGH_PRIORITY, prefer among those.
    2. Else prefer the longest span (end - start).
    3. Tie-breaker by label precedence: VOLUME > PERCENT > BRAND > TYPE
    4. Final fallback: leftmost (smallest start_index)
    """
    # Step 1: high priority
    high = [s for s in spans if s.entity in _HIGH_PRIORITY]
    candidates = high if high else spans

    # Step 2: prefer longest
    max_len = max((s.end_index - s.start_index) for s in candidates)
    candidates = [s for s in candidates if (s.end_index - s.start_index) == max_len]

    # Step 3: tie-break by label precedence
    best_order = max((_LABEL_ORDER.get(s.entity, 0) for s in candidates))
    candidates = [s for s in candidates if _LABEL_ORDER.get(s.entity, 0) == best_order]

    # Step 4: fallback leftmost
    candidates.sort(key=lambda s: (s.start_index, - (s.end_index - s.start_index)))
    return candidates[0]

def resolve_overlaps(spans: List[Span]) -> List[Span]:
    """
    Resolve overlapping spans.

    Algorithm:
    - Groups spans into overlap-connected components (transitive overlaps).
    - For each group, choose a single winner span using _choose_winner.
    - Discard other spans (MVP behavior). Documented: losers are discarded, not trimmed.
    - Return non-overlapping spans sorted by start_index.
    """
    if not spans:
        return []

    # Work on a copy sorted by start
    spans_sorted = sorted(spans, key=lambda s: (s.start_index, -s.end_index))
    result: List[Span] = []
    i = 0
    n = len(spans_sorted)

    while i < n:
        # build group starting at i
        group = [spans_sorted[i]]
        j = i + 1
        # Expand group while next overlaps any in group (transitive)
        while j < n:
            next_span = spans_sorted[j]
            # check if next_span overlaps with any in group
            if any(_spans_overlap(next_span, g) for g in group):
                group.append(next_span)
                j += 1
            else:
                break

        if len(group) == 1:
            result.append(group[0])
        else:
            winner = _choose_winner(group)
            result.append(winner)
            # losers are discarded (MVP). Documented behavior.

        i = j

    # final verification: ensure non-overlapping and sorted
    result.sort(key=lambda s: s.start_index)
    # remove any accidental overlaps conservatively by keeping first
    cleaned: List[Span] = []
    for s in result:
        if not cleaned:
            cleaned.append(s)
            continue
        last = cleaned[-1]
        if _spans_overlap(last, s):
            # shouldn't happen, but prefer the earlier span (already chosen)
            continue
        cleaned.append(s)

    return cleaned

def token_labels_to_spans(token_labels: List[TokenLabel], source_text: Optional[str] = None) -> List[Span]:
    """
    Convenience pipeline: merge token labels then resolve overlaps.

    Args:
        token_labels: list of TokenLabel
        source_text: optional original text (recommended for whitespace checks)
    Returns:
        List[Span] non-overlapping, sorted by start_index.
    """
    merged = merge_token_labels(token_labels, source_text=source_text)
    resolved = resolve_overlaps(merged)
    return resolved

# Small usage example (doctest-style comment)
#
# >>> from app.model.postprocess import TokenLabel, token_labels_to_spans
# >>> text = "партия 1 кг"
# >>> toks = [TokenLabel("партия", 0, 6, "TYPE"), TokenLabel(" ", 6,7,"O"),
# ...         TokenLabel("1",7,8,"VOLUME"), TokenLabel(" ",8,9,"O"),
# ...         TokenLabel("кг",9,11,"VOLUME")]
# >>> token_labels_to_spans(toks, source_text=text)
# [Span(start_index=0, end_index=6, entity='TYPE'), Span(start_index=7, end_index=11, entity='VOLUME')]
#
# Note: token offsets must match the source_text's character indices (Unicode-aware).
