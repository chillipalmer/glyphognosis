"""Neutral relabelling, metadata stripping and leakage-safe data splits."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any

from .io import near_duplicate_groups
from .schema import Corpus, SignEntry


def neutral_relabel(corpus: Corpus, seed: int, prefix: str = "G") -> tuple[Corpus, dict[str, str]]:
    """Replace every sign ID by a randomly assigned neutral ID.

    Returns the relabelled corpus and the mapping ``old -> new``. The mapping is
    ground-truth-adjacent and must be stored by the caller *outside* anything a
    solver can read.
    """
    rng = random.Random(seed)
    old = sorted(corpus.sign_ids())
    perm = list(range(1, len(old) + 1))
    rng.shuffle(perm)
    width = max(3, len(str(len(old))))
    mapping = {o: f"{prefix}{p:0{width}d}" for o, p in zip(old, perm)}
    out = copy.deepcopy(corpus)
    for ins in out.inscriptions:
        for tok in ins.tokens():
            if tok.sign is not None:
                tok.sign = mapping[tok.sign]
            tok.alternatives = [mapping[a] for a in tok.alternatives]
    out.catalogue = {
        mapping[k]: SignEntry(sign_id=mapping[k], allograph_of=mapping.get(e.allograph_of) if e.allograph_of else None)
        for k, e in corpus.catalogue.items()
    }
    return out, mapping


BLIND_KEEP = {"inscription_id", "corpus_id", "segments", "reading_direction", "group"}


def blind(corpus: Corpus, seed: int, keep_metadata: set[str] | None = None) -> tuple[Corpus, dict[str, Any]]:
    """Produce a blinded copy: neutral sign IDs, neutral inscription IDs, metadata removed.

    ``keep_metadata`` names extra Inscription fields allowed through (e.g. ``site``
    for experiments that test contextual inference). The returned key holds every
    mapping needed to un-blind; it belongs to the evaluator only.
    """
    keep = BLIND_KEEP | (keep_metadata or set())
    relabelled, sign_map = neutral_relabel(corpus, seed)
    rng = random.Random(seed + 1)
    order = list(range(len(relabelled.inscriptions)))
    rng.shuffle(order)
    width = max(4, len(str(len(order))))
    ins_map: dict[str, str] = {}
    new_ins = []
    for new_idx, old_idx in enumerate(order):
        ins = relabelled.inscriptions[old_idx]
        new_id = f"INS{new_idx + 1:0{width}d}"
        ins_map[ins.inscription_id] = new_id
        ins.inscription_id = new_id
        ins.corpus_id = "blind"
        for name in ("original_transcription", "object_type", "material", "findspot", "site",
                     "date_range", "source", "license"):
            if name not in keep:
                setattr(ins, name, None)
        if "images" not in keep:
            ins.images = []
        ins.history = []
        ins.extra = {k: v for k, v in ins.extra.items() if k in keep}
        for seg in ins.segments:
            _strip_segment(seg)
        new_ins.append(ins)
    out = Corpus(corpus_id="blind", inscriptions=new_ins,
                 catalogue={k: SignEntry(sign_id=k) for k in relabelled.catalogue})
    key = {"sign_map": sign_map, "inscription_map": ins_map, "source_corpus_id": corpus.corpus_id}
    return out, key


def _strip_segment(seg) -> None:
    seg.extra = {}
    for t in seg.tokens:
        t.note = None
        t.extra = {}
    for c in seg.children:
        _strip_segment(c)


@dataclass
class Split:
    dev: list[str]
    val: list[str]
    test: list[str]
    method: str

    def to_dict(self) -> dict[str, Any]:
        return {"dev": self.dev, "val": self.val, "test": self.test, "method": self.method}


def grouped_split(corpus: Corpus, seed: int, fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
                  near_dup_k: int = 5, near_dup_threshold: float = 0.5) -> Split:
    """Split by groups so related inscriptions never straddle partitions.

    Groups are the union of (a) explicit ``Inscription.group`` labels (formula
    family, site, object cluster) and (b) near-duplicate clusters.
    """
    ids = [i.inscription_id for i in corpus.inscriptions]
    parent = {i: i for i in ids}

    def find(a: str) -> str:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_label: dict[str, str] = {}
    for ins in corpus.inscriptions:
        if ins.group:
            if ins.group in by_label:
                union(by_label[ins.group], ins.inscription_id)
            else:
                by_label[ins.group] = ins.inscription_id
    for grp in near_duplicate_groups(corpus, k=near_dup_k, threshold=near_dup_threshold):
        for other in grp[1:]:
            union(grp[0], other)
    groups: dict[str, list[str]] = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)
    glist = sorted(groups.values(), key=lambda g: g[0])
    random.Random(seed).shuffle(glist)
    glist.sort(key=len, reverse=True)  # stable: equal-size groups keep shuffled order
    total = len(ids)
    parts: list[list[str]] = [[], [], []]
    for g in glist:
        # place each group where the remaining deficit relative to target is largest
        deficits = [fractions[k] * total - len(parts[k]) for k in range(3)]
        parts[max(range(3), key=lambda k: deficits[k])].extend(g)
    dev, val, test = parts
    return Split(dev=dev, val=val, test=test,
                 method=f"grouped(label+near_dup k={near_dup_k} j>={near_dup_threshold}) seed={seed}")


def subset(corpus: Corpus, ids: list[str]) -> Corpus:
    want = set(ids)
    return Corpus(corpus_id=corpus.corpus_id,
                  inscriptions=[copy.deepcopy(i) for i in corpus.inscriptions if i.inscription_id in want],
                  catalogue=copy.deepcopy(corpus.catalogue), provenance=dict(corpus.provenance))
