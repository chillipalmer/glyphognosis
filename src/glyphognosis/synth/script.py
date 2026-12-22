"""Synthetic script generator: writes synthetic-language texts in a synthetic script.

Every degradation is configurable and seeded. The output keeps ground truth in a
separate object (``SyntheticTruth``) that the experiment runner stores where
only the evaluator reads it.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from ..corpus.schema import Corpus, Inscription, Segment, SignToken, TokenStatus
from .language import LanguageConfig, SyntheticLanguage, Word
from ..spelling import Spelling
from .orthography import to_units


@dataclass
class ScriptConfig:
    seed: int = 0
    orthography: str = "alphabetic"  # alphabetic | abjad | syllabic_cv | logographic
    coda: str = "drop"  # syllabic only
    # General spelling (glyphognosis.spelling.Spelling.to_dict()); when set it overrides
    # orthography/coda, and its sound_map changes the written stage of the language.
    spelling: dict[str, Any] | None = None
    word_dividers: bool = True
    p_homophone: float = 0.0  # share of units that get extra, interchangeable signs
    max_homophones: int = 2  # extra signs per homophonous unit
    p_polyvalent: float = 0.0  # share of signs merged with another unit (one sign, two values)
    n_logograms: int = 0  # most frequent lemmas written with a single word-sign
    p_logogram_use: float = 0.8  # chance a logographic lemma is written logographically
    p_numeral_tail: float = 0.0  # administrative style: append a count in unit/ten numeral signs
    p_damage: float = 0.0  # per-token chance of becoming damaged (identity kept, flagged)
    p_missing: float = 0.0  # per-token chance of being lost
    p_transcription_error: float = 0.0  # per-token chance of being replaced by another sign
    direction: str = "ltr"  # rtl reverses the stored order and marks direction unknown

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SyntheticTruth:
    sign_values: dict[str, list[str]]  # sign id -> unit value(s); logograms -> "LOGO:<lemma>"
    sign_kind: dict[str, str]  # phonetic | logogram | numeral
    texts: dict[str, list[dict[str, Any]]]  # inscription id -> words (stem/suffix/units)
    language: dict[str, Any]
    orthography: str
    direction: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SyntheticTruth":
        return cls(**d)


@dataclass
class SyntheticBundle:
    corpus: Corpus
    truth: SyntheticTruth
    language: SyntheticLanguage
    config: dict[str, Any] = field(default_factory=dict)


def units_of(lang: SyntheticLanguage, w: Word, scfg: ScriptConfig) -> list[str]:
    if scfg.orthography == "logographic":
        # One sign per word stem plus one per ending (morpheme writing). Values are
        # meanings, not sounds, so they are labelled by lemma and ending ids.
        return [f"LEMMA:{w.lemma_id}"] + ([f"END:{w.suffix_id}"] if w.suffix_id is not None else [])
    if scfg.spelling is not None:
        return Spelling.from_dict(scfg.spelling).spell(w.phonemes, lang.is_vowel)
    return to_units(w.phonemes, scfg.orthography, lang.is_vowel, coda=scfg.coda)


def true_spelling(scfg: "ScriptConfig") -> Spelling | None:
    """The spelling that wrote the corpus, as a point of the general family (None for word signs)."""
    if scfg.spelling is not None:
        return Spelling.from_dict(scfg.spelling)
    if scfg.orthography == "logographic":
        return None
    return Spelling.preset(f"{scfg.orthography}/{scfg.coda}" if scfg.orthography == "syllabic_cv" else scfg.orthography)


def generate(lcfg: LanguageConfig, scfg: ScriptConfig, n_inscriptions: int, stream: str = "corpus",
             lang: SyntheticLanguage | None = None) -> SyntheticBundle:
    """Write texts of a language in a script. ``lang`` replaces the language that ``lcfg`` would give."""
    if scfg.spelling is not None:
        scfg.orthography = scfg.spelling["kind"]
    lang = lang or SyntheticLanguage(lcfg)
    rng = random.Random(f"script-{scfg.seed}-{lcfg.seed}")
    texts = lang.sample_corpus(n_inscriptions, stream)

    # Inventory of units actually needed, ordered by frequency for determinism.
    unit_freq: Counter = Counter(u for t in texts for w in t for u in units_of(lang, w, scfg))
    units = [u for u, _ in sorted(unit_freq.items(), key=lambda kv: (-kv[1], kv[0]))]

    # Logograms for the most frequent lemmas.
    lemma_freq = Counter(w.lemma_id for t in texts for w in t)
    logo_lemmas = [l for l, _ in lemma_freq.most_common(scfg.n_logograms)]

    # Build sign inventory: unit -> list of signs (homophony); sign -> values (polyvalence).
    sign_values: dict[str, list[str]] = {}
    sign_kind: dict[str, str] = {}
    unit_signs: dict[str, list[str]] = {}
    counter = 0

    def new_sign() -> str:
        nonlocal counter
        counter += 1
        return f"S{counter:03d}"

    for u in units:
        k = 1 + (rng.randint(1, scfg.max_homophones) if rng.random() < scfg.p_homophone else 0)
        unit_signs[u] = []
        for _ in range(k):
            s = new_sign()
            unit_signs[u].append(s)
            sign_values[s] = [u]
            sign_kind[s] = "phonetic"
    # Polyvalence: some units reuse another unit's (first) sign instead of their own.
    if scfg.p_polyvalent > 0:
        for u in units:
            if rng.random() < scfg.p_polyvalent:
                donor = rng.choice([v for v in units if v != u])
                ds = unit_signs[donor][0]
                if ds in unit_signs[u]:
                    continue
                for s in unit_signs[u]:
                    if sign_values.get(s) == [u]:
                        sign_values.pop(s)
                        sign_kind.pop(s)
                    elif s in sign_values and u in sign_values[s]:
                        sign_values[s].remove(u)
                unit_signs[u] = [ds]
                if u not in sign_values[ds]:
                    sign_values[ds].append(u)
    logo_sign: dict[int, str] = {}
    for l in logo_lemmas:
        s = new_sign()
        logo_sign[l] = s
        sign_values[s] = [f"LOGO:{l}"]
        sign_kind[s] = "logogram"
    num_signs = {}
    if scfg.p_numeral_tail > 0:
        for v in ("1", "10"):
            s = new_sign()
            num_signs[v] = s
            sign_values[s] = [f"NUM:{v}"]
            sign_kind[s] = "numeral"

    # Shuffle sign labels so ID order carries no frequency information.
    labels = sorted(sign_values)
    shuffled = labels[:]
    rng.shuffle(shuffled)
    relabel = dict(zip(labels, shuffled))
    sign_values = {relabel[s]: v for s, v in sign_values.items()}
    sign_kind = {relabel[s]: v for s, v in sign_kind.items()}
    unit_signs = {u: [relabel[s] for s in ss] for u, ss in unit_signs.items()}
    logo_sign = {l: relabel[s] for l, s in logo_sign.items()}
    num_signs = {v: relabel[s] for v, s in num_signs.items()}
    all_signs = sorted(sign_values)

    inscriptions = []
    truth_texts: dict[str, list[dict[str, Any]]] = {}
    width = max(4, len(str(n_inscriptions)))
    for k, words in enumerate(texts):
        iid = f"SYN{k + 1:0{width}d}"
        segs: list[Segment] = []
        wt = []
        for w in words:
            us = units_of(lang, w, scfg)
            if w.lemma_id in logo_sign and rng.random() < scfg.p_logogram_use:
                signs = [logo_sign[w.lemma_id]]
                written = "logogram"
            else:
                signs = [rng.choice(unit_signs[u]) for u in us]
                written = "phonetic"
            if not signs:
                continue
            segs.append(Segment(kind="word", tokens=[SignToken(sign=s) for s in signs],
                                divider_after=scfg.word_dividers))
            wt.append({"stem": "".join(w.stem), "suffix": "".join(w.suffix), "lemma": w.lemma_id,
                       "suffix_id": w.suffix_id, "units": us, "written": written, "signs": signs})
        if num_signs and rng.random() < scfg.p_numeral_tail:
            n = rng.randint(1, 49)
            toks = [num_signs["10"]] * (n // 10) + [num_signs["1"]] * (n % 10)
            segs.append(Segment(kind="numeral", tokens=[SignToken(sign=s) for s in toks], divider_after=False))
            wt.append({"numeral": n, "signs": toks})
        if segs:
            segs[-1].divider_after = False
        if not scfg.word_dividers:
            flat = [t for s in segs for t in s.tokens]
            segs = [Segment(kind="line", tokens=flat)]
        # degradations
        for seg in segs:
            for t in seg.tokens:
                r = rng.random()
                if r < scfg.p_missing:
                    t.status, t.sign = TokenStatus.MISSING, None
                elif r < scfg.p_missing + scfg.p_damage:
                    t.status = TokenStatus.DAMAGED
                elif r < scfg.p_missing + scfg.p_damage + scfg.p_transcription_error:
                    t.sign = rng.choice(all_signs)
        if scfg.direction == "rtl":
            for seg in segs:
                seg.tokens.reverse()
            segs.reverse()
            for i in range(len(segs) - 1):
                segs[i].divider_after = scfg.word_dividers and segs[i].kind != "numeral"
            if segs:
                segs[-1].divider_after = False
        inscriptions.append(Inscription(inscription_id=iid, corpus_id="synthetic", segments=segs,
                                        source="synthetic generator", license="CC0-1.0"))
        truth_texts[iid] = wt

    corpus = Corpus(
        corpus_id="synthetic",
        inscriptions=inscriptions,
        name="synthetic corpus",
        provenance={"generator": "glyphognosis.synth", "language_config": lcfg.to_dict(),
                    "script_config": scfg.to_dict(), "stream": stream},
    )
    truth = SyntheticTruth(sign_values=sign_values, sign_kind=sign_kind, texts=truth_texts,
                           language=lang.description(), orthography=scfg.orthography, direction=scfg.direction)
    return SyntheticBundle(corpus=corpus, truth=truth, language=lang,
                           config={"language": lcfg.to_dict(), "script": scfg.to_dict(),
                                   "n_inscriptions": n_inscriptions, "stream": stream})


def reference_text(lang: SyntheticLanguage, n_texts: int, orthography: str, coda: str = "drop",
                   stream: str = "reference") -> list[list[list[str]]]:
    """Independent text sample from the language, written in units (not signs).

    Models 'known language' evidence: a solver may train a language model on it.
    Returned as texts -> words -> units.
    """
    texts = lang.sample_corpus(n_texts, stream)
    return [[to_units(w.phonemes, orthography, lang.is_vowel, coda=coda) for w in t] for t in texts]


# ---------------------------------------------------------------------------
# Non-linguistic negative controls
# ---------------------------------------------------------------------------


def control_corpus(kind: str, n_inscriptions: int, n_signs: int, seed: int,
                   length: tuple[int, int] = (4, 20)) -> Corpus:
    """Sign sequences with no underlying language.

    * ``iid_powerlaw``: independent draws with a power-law sign distribution.
    * ``chain_random``: a random sparse first-order chain. Has low conditional
      entropy (looks 'structured') but encodes nothing.
    * ``slots``: heraldic/emblem-like fixed positional slots, each with its own
      small sign set (strong positional regularity, no syntax).
    """
    rng = random.Random(f"control-{kind}-{seed}")
    signs = [f"S{i + 1:03d}" for i in range(n_signs)]
    w = [1 / (r ** 1.0) for r in range(1, n_signs + 1)]
    seqs: list[list[str]] = []
    if kind == "iid_powerlaw":
        for _ in range(n_inscriptions):
            seqs.append(rng.choices(signs, w, k=rng.randint(*length)))
    elif kind == "chain_random":
        trans = {s: (rng.sample(signs, min(4, n_signs)), [rng.random() for _ in range(min(4, n_signs))]) for s in signs}
        for _ in range(n_inscriptions):
            cur = rng.choices(signs, w)[0]
            seq = [cur]
            for _ in range(rng.randint(*length) - 1):
                cur = rng.choices(*trans[cur])[0]
                seq.append(cur)
            seqs.append(seq)
    elif kind == "slots":
        n_slots = 5
        per = max(1, n_signs // n_slots)
        slot_sets = [signs[i * per:(i + 1) * per] for i in range(n_slots)]
        for _ in range(n_inscriptions):
            seqs.append([rng.choice(ss) for ss in slot_sets if ss and rng.random() < 0.8])
    else:
        raise ValueError(f"unknown control {kind!r}")
    c = Corpus.from_sequences("control", [s for s in seqs if s], prefix="CTL")
    c.provenance = {"generator": "glyphognosis.synth.control", "kind": kind, "seed": seed}
    return c
