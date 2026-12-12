"""Import, export, validation, hashing and de-duplication of corpora."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schema import Corpus, Inscription, Segment, SignToken, TokenStatus

# ---------------------------------------------------------------------------
# JSON (canonical, lossless)
# ---------------------------------------------------------------------------


def corpus_to_json(corpus: Corpus) -> str:
    return json.dumps(corpus.to_dict(), ensure_ascii=False, indent=2, sort_keys=False)


def save_corpus(corpus: Corpus, path: str | Path) -> None:
    Path(path).write_text(corpus_to_json(corpus) + "\n", encoding="utf-8")


def load_corpus(path: str | Path) -> Corpus:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return load_jsonl(text, corpus_id=path.stem)
    return Corpus.from_dict(json.loads(text))


def load_jsonl(text: str, corpus_id: str) -> Corpus:
    """One inscription object per line (the brief's example-record form)."""
    ins = [Inscription.from_dict(json.loads(line)) for line in text.splitlines() if line.strip()]
    return Corpus(corpus_id=corpus_id, inscriptions=ins)


def corpus_hash(corpus: Corpus) -> str:
    """Content hash of the canonical serialisation (for experiment provenance)."""
    canon = json.dumps(corpus.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Plain-text sign-sequence import
# ---------------------------------------------------------------------------
# Format: one inscription per line, optional "ID<TAB>" prefix, signs separated by
# whitespace. "|" is an attested word divider. "G012?" marks an uncertain sign,
# "G012#" a damaged sign, "[?]" a missing sign, "X" an unreadable sign.


def parse_sequence_line(line: str) -> list[Segment]:
    segments: list[Segment] = [Segment(kind="word")]
    for raw in line.split():
        if raw == "|":
            segments[-1].divider_after = True
            segments.append(Segment(kind="word"))
            continue
        if raw == "[?]":
            tok = SignToken(sign=None, status=TokenStatus.MISSING)
        elif raw == "X":
            tok = SignToken(sign=None, status=TokenStatus.UNREADABLE)
        elif raw.endswith("?"):
            tok = SignToken(sign=raw[:-1], status=TokenStatus.UNCERTAIN)
        elif raw.endswith("#"):
            tok = SignToken(sign=raw[:-1], status=TokenStatus.DAMAGED)
        else:
            tok = SignToken(sign=raw)
        segments[-1].tokens.append(tok)
    segments = [s for s in segments if s.tokens]
    if len(segments) == 1 and not segments[0].divider_after:
        segments[0].kind = "line"
    return segments


def load_text(text: str, corpus_id: str) -> Corpus:
    ins: list[Inscription] = []
    for n, line in enumerate(l for l in text.splitlines() if l.strip() and not l.startswith("#")):
        if "\t" in line:
            iid, body = line.split("\t", 1)
        else:
            iid, body = f"INS{n + 1:04d}", line
        ins.append(Inscription(inscription_id=iid.strip(), corpus_id=corpus_id,
                               segments=parse_sequence_line(body), original_transcription=body))
    return Corpus(corpus_id=corpus_id, inscriptions=ins)


def sequence_to_text(ins: Inscription) -> str:
    parts: list[str] = []
    for seg in ins.segments:
        for t in seg.iter_tokens():
            if t.status == TokenStatus.MISSING:
                parts.append("[?]")
            elif t.status == TokenStatus.UNREADABLE:
                parts.append("X")
            elif t.status == TokenStatus.UNCERTAIN:
                parts.append(f"{t.sign}?")
            elif t.status == TokenStatus.DAMAGED:
                parts.append(f"{t.sign}#")
            else:
                parts.append(str(t.sign))
        if seg.divider_after:
            parts.append("|")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings}


def validate(corpus: Corpus) -> ValidationReport:
    rep = ValidationReport()
    seen: set[str] = set()
    for ins in corpus.inscriptions:
        iid = ins.inscription_id
        if not iid:
            rep.errors.append("inscription with empty inscription_id")
        if iid in seen:
            rep.errors.append(f"duplicate inscription_id {iid}")
        seen.add(iid)
        if ins.corpus_id != corpus.corpus_id:
            rep.warnings.append(f"{iid}: corpus_id {ins.corpus_id!r} differs from corpus {corpus.corpus_id!r}")
        toks = ins.tokens()
        if not toks:
            rep.warnings.append(f"{iid}: no sign tokens")
        for k, t in enumerate(toks):
            if t.status in (TokenStatus.CERTAIN, TokenStatus.UNCERTAIN) and not t.sign:
                rep.errors.append(f"{iid}[{k}]: status {t.status.value} requires a sign id")
            if t.status in (TokenStatus.MISSING, TokenStatus.UNREADABLE) and t.sign:
                rep.warnings.append(f"{iid}[{k}]: {t.status.value} token carries a sign id")
            if corpus.catalogue:
                for s in [t.sign, *t.alternatives]:
                    if s and s not in corpus.catalogue:
                        rep.errors.append(f"{iid}[{k}]: sign {s} not in catalogue")
        _check_reading_orders(ins, rep)
        if ins.date_range is not None:
            if len(ins.date_range) != 2:
                rep.errors.append(f"{iid}: date_range must be [start, end]")
            elif None not in ins.date_range and ins.date_range[0] > ins.date_range[1]:
                rep.errors.append(f"{iid}: date_range start after end")
    for e in corpus.catalogue.values():
        if e.allograph_of and e.allograph_of not in corpus.catalogue:
            rep.errors.append(f"catalogue {e.sign_id}: allograph_of {e.allograph_of} unknown")
    if not corpus.provenance:
        rep.warnings.append("corpus has no provenance/licensing record")
    return rep


def _check_reading_orders(ins: Inscription, rep: ValidationReport) -> None:
    def walk(seg: Segment, path: str) -> None:
        n = len(seg.tokens) + len(seg.children)
        if seg.reading_order is not None and sorted(seg.reading_order) != list(range(n)):
            rep.errors.append(f"{ins.inscription_id}{path}: reading_order is not a permutation of 0..{n - 1}")
        for i, c in enumerate(seg.children):
            walk(c, f"{path}/{i}")

    for i, s in enumerate(ins.segments):
        walk(s, f"/{i}")


# ---------------------------------------------------------------------------
# De-duplication and near-duplicate grouping (leakage control)
# ---------------------------------------------------------------------------


def exact_duplicates(corpus: Corpus) -> list[list[str]]:
    by_seq: dict[tuple, list[str]] = {}
    for ins in corpus.inscriptions:
        by_seq.setdefault(tuple(ins.sequence()), []).append(ins.inscription_id)
    return [ids for ids in by_seq.values() if len(ids) > 1]


def _shingles(seq: list[str | None], k: int) -> set[tuple]:
    clean = [s for s in seq if s is not None]
    if len(clean) < k:
        return {tuple(clean)} if clean else set()
    return {tuple(clean[i:i + k]) for i in range(len(clean) - k + 1)}


def near_duplicate_groups(corpus: Corpus, k: int = 5, threshold: float = 0.5) -> list[list[str]]:
    """Union-find over inscriptions whose k-shingle overlap (intersection over union) >= threshold.

    This is quadratic and intended for corpora up to ~10^4 inscriptions. Groups
    are used as atomic units when splitting data, to stop formula families
    leaking across development/validation/test.
    """
    ids = [i.inscription_id for i in corpus.inscriptions]
    sh = [_shingles(i.sequence(), k) for i in corpus.inscriptions]
    parent = list(range(len(ids)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # inverted index to avoid comparing disjoint pairs
    index: dict[tuple, list[int]] = {}
    for n, s in enumerate(sh):
        for g in s:
            index.setdefault(g, []).append(n)
    for n, s in enumerate(sh):
        cands = {m for g in s for m in index[g] if m > n}
        for m in cands:
            inter = len(s & sh[m])
            union = len(s | sh[m])
            if union and inter / union >= threshold:
                ra, rb = find(n), find(m)
                if ra != rb:
                    parent[rb] = ra
    groups: dict[int, list[str]] = {}
    for n, iid in enumerate(ids):
        groups.setdefault(find(n), []).append(iid)
    return list(groups.values())
