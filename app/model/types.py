from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar, Dict, List, Optional, Sequence


class Label(str, Enum):
    """Named BIO labels used by the NER model."""

    B_TYPE = "B-TYPE"
    I_TYPE = "I-TYPE"
    B_BRAND = "B-BRAND"
    I_BRAND = "I-BRAND"
    B_VOLUME = "B-VOLUME"
    I_VOLUME = "I-VOLUME"
    B_PERCENT = "B-PERCENT"
    I_PERCENT = "I-PERCENT"
    O = "O"  # Outside tag  # noqa: E741

    _LEGACY_TO_BIO: ClassVar[Dict[str, str]]

    @classmethod
    def from_value(cls, raw: Any) -> "Label":
        """Robust conversion accepting Enum, string, or legacy label values."""
        if isinstance(raw, cls):
            return raw

        if raw is None:
            raise ValueError("label value cannot be None")

        value = str(raw).strip()
        if not value:
            raise ValueError("label value cannot be empty")

        # Exact match first
        if value in cls._value2member_map_:
            return cls(value)

        # Uppercase/normalized variations (allow underscores instead of hyphen)
        normalized = value.upper().replace("_", "-")
        if normalized in cls._value2member_map_:
            return cls(normalized)

        legacy = cls._LEGACY_TO_BIO.get(normalized)
        if legacy:
            return cls(legacy)

        raise ValueError(f"Unknown label value: {value}")

    @property
    def prefix(self) -> str:
        if self is Label.O:
            return "O"
        return self.value.split("-", 1)[0]

    @property
    def base(self) -> str:
        if self is Label.O:
            return "O"
        return self.value.split("-", 1)[1]

    def is_begin(self) -> bool:
        return self.prefix == "B"

    def is_inside(self) -> bool:
        return self.prefix == "I"

    @classmethod
    def bio_values(cls) -> Sequence[str]:
        """Return the set of BIO tag values exposed to downstream consumers."""
        return [member.value for member in cls]


@dataclass(frozen=True, slots=True)
class TokenLabel:
    """
    Represents a labelled token span.

    Attributes:
        text: The token text.
        start: Start character offset (inclusive).
        end: End character offset (exclusive).
        label: The token's Label (BIO format).
    """

    text: str
    start: int
    end: int
    label: Label

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError(f"Invalid offsets: start={self.start}, end={self.end}")
        label = Label.from_value(self.label)
        object.__setattr__(self, "label", label)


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


Label._LEGACY_TO_BIO = {
    "TYPE": "B-TYPE",
    "BRAND": "B-BRAND",
    "VOLUME": "B-VOLUME",
    "PERCENT": "B-PERCENT",
    "BTYPE": "B-TYPE",
    "ITYPE": "I-TYPE",
    "BBRAND": "B-BRAND",
    "IBRAND": "I-BRAND",
    "BVOLUME": "B-VOLUME",
    "IVOLUME": "I-VOLUME",
    "BPERCENT": "B-PERCENT",
    "IPERCENT": "I-PERCENT",
}
