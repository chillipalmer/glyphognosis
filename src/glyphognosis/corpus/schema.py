"""Universal inscription representation.

Design rules (see docs/ARCHITECTURE.md):

* The original transcription is stored verbatim and never rewritten.
  Normalised sign sequences live beside it.
* Signs are referenced by *neutral* identifiers (``G001`` ...). Any mapping to
  conventional readings lives in a separate, optional layer.
* The structure is hierarchical (inscription -> segments -> tokens) and each
  token may carry spatial data, so the schema is not restricted to linear
  strings. ``sequence()`` gives a linearised view for statistics, using an
  explicit reading order.
* Unknown keys are preserved in ``extra`` so import/export is lossless.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any, Iterable

SCHEMA_VERSION = "0.1.0"


class TokenStatus(str, Enum):
    """Certainty of a single sign reading in the source transcription."""

    CERTAIN = "certain"
    UNCERTAIN = "uncertain"  # sign identified with doubt
    DAMAGED = "damaged"  # sign partly preserved; ``sign`` is the best guess
    MISSING = "missing"  # sign lost; ``sign`` is None
    UNREADABLE = "unreadable"  # present but unidentifiable; ``sign`` is None


class Direction(str, Enum):
    UNKNOWN = "unknown"
    LTR = "ltr"
    RTL = "rtl"
    TTB = "ttb"
    BOUSTROPHEDON = "boustrophedon"
    OTHER = "other"


def _pop_known(data: dict[str, Any], cls: type) -> tuple[dict[str, Any], dict[str, Any]]:
    names = {f.name for f in fields(cls)}
    known = {k: v for k, v in data.items() if k in names}
    extra = {k: v for k, v in data.items() if k not in names}
    return known, extra


@dataclass
class BBox:
    x: float
    y: float
    w: float
    h: float

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}


@dataclass
class SignToken:
    """One sign occurrence."""

    sign: str | None
    status: TokenStatus = TokenStatus.CERTAIN
    alternatives: list[str] = field(default_factory=list)  # other possible sign IDs
    orientation: str | None = None  # e.g. "rot90", "mirrored"
    bbox: BBox | None = None
    ligature_with_next: bool = False
    note: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"sign": self.sign, "status": self.status.value}
        if self.alternatives:
            d["alternatives"] = list(self.alternatives)
        if self.orientation is not None:
            d["orientation"] = self.orientation
        if self.bbox is not None:
            d["bbox"] = self.bbox.to_dict()
        if self.ligature_with_next:
            d["ligature_with_next"] = True
        if self.note is not None:
            d["note"] = self.note
        d.update(self.extra)
        return d

    @classmethod
    def from_value(cls, value: Any) -> "SignToken":
        if isinstance(value, str):
            return cls(sign=value)
        if value is None:
            return cls(sign=None, status=TokenStatus.MISSING)
        known, extra = _pop_known(dict(value), cls)
        if "status" in known:
            known["status"] = TokenStatus(known["status"])
        if known.get("bbox") is not None:
            known["bbox"] = BBox(**known["bbox"])
        return cls(**known, extra=extra)

    def is_compact(self) -> bool:
        """True if the token can be serialised as a bare sign-ID string."""
        return self.to_dict() == {"sign": self.sign, "status": "certain"} and self.sign is not None


@dataclass
class Segment:
    """A structural unit: line, word (if dividers are attested), glyph block, field.

    ``kind`` is descriptive only. Segments may nest (e.g. Maya glyph blocks within
    a column). ``tokens`` and ``children`` are mutually exclusive in practice
    but both are permitted for flexibility.
    """

    kind: str = "line"
    tokens: list[SignToken] = field(default_factory=list)
    children: list["Segment"] = field(default_factory=list)
    reading_order: list[int] | None = None  # explicit order over tokens/children
    divider_after: bool = False  # an attested word divider follows this segment
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind}
        if self.tokens:
            d["tokens"] = [t.sign if t.is_compact() else t.to_dict() for t in self.tokens]
        if self.children:
            d["children"] = [c.to_dict() for c in self.children]
        if self.reading_order is not None:
            d["reading_order"] = list(self.reading_order)
        if self.divider_after:
            d["divider_after"] = True
        d.update(self.extra)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Segment":
        known, extra = _pop_known(dict(data), cls)
        known["tokens"] = [SignToken.from_value(t) for t in known.get("tokens", [])]
        known["children"] = [Segment.from_dict(c) for c in known.get("children", [])]
        return cls(**known, extra=extra)

    def iter_tokens(self) -> Iterable[SignToken]:
        items: list[Any] = list(self.tokens) + list(self.children)
        order = self.reading_order if self.reading_order is not None else range(len(items))
        for i in order:
            item = items[i]
            if isinstance(item, Segment):
                yield from item.iter_tokens()
            else:
                yield item


@dataclass
class Inscription:
    inscription_id: str
    corpus_id: str
    segments: list[Segment] = field(default_factory=list)
    original_transcription: str | None = None  # verbatim source text, never altered
    reading_direction: Direction = Direction.UNKNOWN
    object_type: str | None = None
    material: str | None = None
    findspot: str | None = None
    site: str | None = None
    date_range: list[int | None] | None = None  # [start, end], negative = BCE
    source: str | None = None
    license: str | None = None
    group: str | None = None  # family / formula group / object cluster, for leakage-safe splits
    images: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)  # transcription revisions
    extra: dict[str, Any] = field(default_factory=dict)

    # ---- views -------------------------------------------------------------
    def tokens(self) -> list[SignToken]:
        out: list[SignToken] = []
        for seg in self.segments:
            out.extend(seg.iter_tokens())
        return out

    def sequence(self, include_uncertain: bool = True) -> list[str | None]:
        """Linear sign sequence. Missing/unreadable signs appear as ``None``."""
        seq: list[str | None] = []
        for t in self.tokens():
            if t.sign is None or t.status in (TokenStatus.MISSING, TokenStatus.UNREADABLE):
                seq.append(None)
            elif not include_uncertain and t.status != TokenStatus.CERTAIN:
                seq.append(None)
            else:
                seq.append(t.sign)
        return seq

    def words(self) -> list[list[str | None]]:
        """Split on attested dividers (segment.divider_after). One word if none."""
        words: list[list[str | None]] = [[]]
        for seg in self.segments:
            for t in seg.iter_tokens():
                words[-1].append(None if t.status in (TokenStatus.MISSING, TokenStatus.UNREADABLE) else t.sign)
            if seg.divider_after:
                words.append([])
        return [w for w in words if w]

    # ---- serialisation -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "inscription_id": self.inscription_id,
            "corpus_id": self.corpus_id,
            "segments": [s.to_dict() for s in self.segments],
            "reading_direction": self.reading_direction.value,
        }
        for name in ("original_transcription", "object_type", "material", "findspot", "site",
                     "date_range", "source", "license", "group"):
            d[name] = getattr(self, name)
        if self.images:
            d["images"] = list(self.images)
        if self.history:
            d["history"] = list(self.history)
        d.update(self.extra)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Inscription":
        data = dict(data)
        # Convenience form from the brief: flat ``signs`` list -> one line segment.
        if "signs" in data and "segments" not in data:
            data["segments"] = [{"kind": "line", "tokens": data.pop("signs")}]
        known, extra = _pop_known(data, cls)
        known["segments"] = [Segment.from_dict(s) for s in known.get("segments", [])]
        if "reading_direction" in known:
            known["reading_direction"] = Direction(known["reading_direction"] or "unknown")
        return cls(**known, extra=extra)


@dataclass
class SignEntry:
    """Sign catalogue entry. Values are *hypotheses*, never stored here as fact."""

    sign_id: str
    label: str | None = None  # a conventional label from a published catalogue, if any
    allograph_of: str | None = None
    variants: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    note: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"sign_id": self.sign_id}
        for name in ("label", "allograph_of", "note"):
            if getattr(self, name) is not None:
                d[name] = getattr(self, name)
        if self.variants:
            d["variants"] = list(self.variants)
        if self.images:
            d["images"] = list(self.images)
        d.update(self.extra)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SignEntry":
        known, extra = _pop_known(dict(data), cls)
        return cls(**known, extra=extra)


@dataclass
class Corpus:
    corpus_id: str
    inscriptions: list[Inscription] = field(default_factory=list)
    catalogue: dict[str, SignEntry] = field(default_factory=dict)
    name: str | None = None
    description: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)  # sources, licences, editors
    version: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def sequences(self, include_uncertain: bool = True) -> list[list[str | None]]:
        return [i.sequence(include_uncertain) for i in self.inscriptions]

    def sign_ids(self) -> set[str]:
        ids = {s for seq in self.sequences() for s in seq if s is not None}
        return ids | set(self.catalogue)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "corpus_id": self.corpus_id,
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "provenance": self.provenance,
            "catalogue": [e.to_dict() for e in self.catalogue.values()],
            "inscriptions": [i.to_dict() for i in self.inscriptions],
        }
        d.update(self.extra)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Corpus":
        data = dict(data)
        data.pop("schema_version", None)
        known, extra = _pop_known(data, cls)
        known["inscriptions"] = [Inscription.from_dict(i) for i in known.get("inscriptions", [])]
        cat = known.get("catalogue", [])
        known["catalogue"] = {e["sign_id"]: SignEntry.from_dict(e) for e in cat}
        return cls(**known, extra=extra)

    @classmethod
    def from_sequences(cls, corpus_id: str, seqs: list[list[str]], prefix: str = "INS") -> "Corpus":
        width = max(4, len(str(len(seqs))))
        ins = [
            Inscription(
                inscription_id=f"{prefix}{i + 1:0{width}d}",
                corpus_id=corpus_id,
                segments=[Segment(kind="line", tokens=[SignToken(sign=s) for s in seq])],
            )
            for i, seq in enumerate(seqs)
        ]
        return cls(corpus_id=corpus_id, inscriptions=ins)
