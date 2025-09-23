"""Lightweight regex fallback detector for VOLUME and PERCENT.

Integration example (call from app/api/routes_public.py when enabled):
    from app.core.settings import get_settings
    from app.model.regex_fallback import detect_fallback, merge_with_model_spans
    settings = get_settings()
    if getattr(settings, "ENABLE_REGEX_FALLBACK", True):
        fallback = detect_fallback(input_text)
        spans = merge_with_model_spans(model_spans, fallback, source_text=input_text)
    else:
        spans = model_spans

This module is intentionally import-light (stdlib only plus small postprocess imports).
"""
from __future__ import annotations

import re
from typing import List, Optional

from app.model.postprocess import TokenLabel, token_labels_to_spans, Span, resolve_overlaps
from app.model.types import Label
from app.core.settings import get_settings

# Precompiled patterns (Unicode-aware, case-insensitive where relevant)
VOLUME_PATTERN = r'\b\d+(?:[.,]\d+)?\s*(?:л|l|ml|мл)\b'
PERCENT_PATTERN = r'\b\d+(?:[.,]\d+)?\s*%'

_VOLUME_RE = re.compile(VOLUME_PATTERN, re.IGNORECASE)
_PERCENT_RE = re.compile(PERCENT_PATTERN, re.IGNORECASE)


def detect_fallback(text: str) -> List[TokenLabel]:
    """
    Run lightweight regexes to detect VOLUME and PERCENT tokens.

    Returns:
        List[TokenLabel] with text, start, end, label. Offsets are Python string
        character indices (Unicode-aware).

    Behavior:
    - Short-circuits and returns [] when settings.ENABLE_REGEX_FALLBACK is False.
    - Ignores empty/whitespace-only input.
    """
    settings = get_settings()
    if not getattr(settings, "ENABLE_REGEX_FALLBACK", True):
        return []

    if not text or not text.strip():
        return []

    tokens: List[TokenLabel] = []
    for m in _VOLUME_RE.finditer(text):
        tokens.append(TokenLabel(m.group(0), m.start(), m.end(), Label.B_VOLUME.value))
    for m in _PERCENT_RE.finditer(text):
        tokens.append(TokenLabel(m.group(0), m.start(), m.end(), Label.B_PERCENT.value))

    # Deterministic ordering
    tokens.sort(key=lambda t: (t.start, -t.end))
    return tokens


def merge_with_model_spans(model_spans: List[Span], fallback_tokens: List[TokenLabel], source_text: Optional[str] = None) -> List[Span]:
    """
    Convert fallback tokens to spans and merge with model_spans.

    Conversion uses the same token->span pipeline as postprocess (merge then resolve).
    Final conflict resolution reuses postprocess.resolve_overlaps so the project-wide
    rules apply: numeric (VOLUME/PERCENT) > longer > tie-break VOLUME > PERCENT > BRAND > TYPE.

    Args:
        model_spans: spans produced by the model (List[Span])
        fallback_tokens: tokens produced by detect_fallback()
        source_text: optional original text (recommended for merge heuristics)

    Returns:
        List[Span] non-overlapping, resolved according to postprocess rules.
    """
    if not fallback_tokens:
        # Ensure deterministic order / non-overlapping by resolving model spans as well
        return resolve_overlaps(list(model_spans))

    # Convert fallback token labels into merged/resolved spans using the same pipeline
    fallback_spans = token_labels_to_spans(fallback_tokens, source_text=source_text)

    combined = list(model_spans) + fallback_spans
    # Use postprocess resolver which implements required priority rules
    return resolve_overlaps(combined)


__all__ = ["detect_fallback", "merge_with_model_spans"]
