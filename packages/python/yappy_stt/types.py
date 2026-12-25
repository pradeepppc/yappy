from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Union

ModelKind = Literal["tiny", "base"]


@dataclass(frozen=True)
class TranscriptSegment:
    text: str
    start_ms: int
    end_ms: int
    model: str
    inference_ms: int


@dataclass(frozen=True)
class PartialEvent:
    text: str
    start_ms: int
    end_ms: int
    model: str
    type: Literal["partial"] = "partial"


@dataclass(frozen=True)
class FinalEvent:
    text: str
    start_ms: int
    end_ms: int
    model: str
    inference_ms: int
    type: Literal["final"] = "final"


StreamEvent = Union[PartialEvent, FinalEvent]


@dataclass(frozen=True)
class ModelInfo:
    name: str
    cached: bool
