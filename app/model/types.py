from dataclasses import dataclass
from enum import Enum
from typing import Any, List, Optional

class Label(Enum):
    """Named labels used by the NER model."""
    TYPE = "TYPE"
    BRAND = "BRAND"
    VOLUME = "VOLUME"
    PERCENT = "PERCENT"
    O = "O"

@dataclass(frozen=True)
class TokenLabel:
    """
    Represents a labelled token span.

    Attributes:
        text: The token text.
        start: Start character offset (inclusive).
        end: End character offset (exclusive).
        label: The token's Label.
    """
    text: str
    start: int
    end: int
    label: Label

@dataclass
class InferenceResult:
    """
    Container for a model inference output.

    Attributes:
        tokens: List of TokenLabel produced by the model.
        raw: Optional backend-specific raw output (kept opaque).
        model_id: Optional identifier of the model used.
        backend: Optional backend name (e.g. "hf", "onnx").
    """
    tokens: List[TokenLabel]
    raw: Optional[Any] = None
    model_id: Optional[str] = None
    backend: Optional[str] = None

__all__ = ["Label", "TokenLabel", "InferenceResult"]
