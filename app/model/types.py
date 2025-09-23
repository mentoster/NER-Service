from dataclasses import dataclass
from enum import Enum
from typing import Any, List, Optional

class Label(Enum):
    """Named labels used by the NER model."""
    TYPE = "TYPE"
    BRAND = "BRAND"
    VOLUME = "VOLUME"
    PERCENT = "PERCENT"
    O = "O"  # noqa: E741 - standard NER "Outside" tag

@dataclass(frozen=True, slots=True)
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

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"Invalid offsets: start={self.start}, end={self.end}")

@dataclass(slots=True)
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

__all__ = ["InferenceResult", "Label", "TokenLabel"]
