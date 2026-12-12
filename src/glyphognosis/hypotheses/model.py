"""Hypothesis records.

A hypothesis is a structured, falsifiable claim plus the evidence for and
against it. Scores are recorded with their exact definition; none is called a
probability unless a calibration step has been run (``calibrated=True``).
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

EVIDENCE_KINDS = ("observation", "statistical_inference", "linguistic_hypothesis",
                  "independently_validated", "established_scholarship", "manual_assumption")


@dataclass
class Evidence:
    kind: str  # one of EVIDENCE_KINDS
    statement: str
    supports: bool  # False = contradicts
    metric: str | None = None
    value: float | None = None
    data_split: str | None = None  # dev | val | test
    source: str | None = None  # citation or experiment id

    def __post_init__(self) -> None:
        if self.kind not in EVIDENCE_KINDS:
            raise ValueError(f"evidence kind must be one of {EVIDENCE_KINDS}")


@dataclass
class Hypothesis:
    script_type: str | None = None
    direction: str | None = None
    language: str | None = None  # candidate language id, or "unknown"
    sign_values: dict[str, list[str]] = field(default_factory=dict)
    locked_values: dict[str, list[str]] = field(default_factory=dict)  # manual constraints
    segmentation: dict[str, Any] | None = None
    grammar: dict[str, Any] | None = None
    assumptions: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)  # name -> value, names defined in score_definitions
    score_definitions: dict[str, str] = field(default_factory=dict)
    complexity: dict[str, float] = field(default_factory=dict)
    sign_stability: dict[str, float] = field(default_factory=dict)  # agreement across restarts, not a probability
    calibrated: bool = False
    status: str = "candidate"  # candidate | rejected | retained | equivalent
    equivalent_to: list[str] = field(default_factory=list)
    origin: str = "automatic"  # automatic | manual
    hypothesis_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Hypothesis":
        d = dict(d)
        d["evidence"] = [Evidence(**e) for e in d.get("evidence", [])]
        return cls(**d)
