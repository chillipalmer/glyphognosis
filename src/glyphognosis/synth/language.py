"""Synthetic language generator.

Generates an artificial language with a phoneme inventory, phonotactics, a
power-law (rank-frequency) distributed lexicon, suffixing morphology and simple word-order structure,
then samples texts from it. Because the language is freshly generated from a
seed, no pretrained model can have seen it: this is the contamination-free
benchmark the brief calls for.

The model is deliberately simple and transparent. It is *not* meant to imitate
any real language; it provides controllable structure so that a method's
success can be attributed to that structure.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any

CONSONANTS = list("ptkbdgmnszrlwjhfvqcx")
VOWELS = list("aeiouy")


@dataclass
class LanguageConfig:
    seed: int = 0
    n_consonants: int = 12
    n_vowels: int = 5
    syllable_shapes: dict[str, float] = field(default_factory=lambda: {"CV": 0.7, "CVC": 0.2, "V": 0.1})
    stem_syllables: tuple[int, int] = (1, 3)
    n_stems: int = 400
    n_suffixes: int = 6  # inflectional endings; 0 disables morphology
    p_inflected: float = 0.5  # share of stems that belong to the inflecting class
    rank_exponent: float = 1.05
    n_word_classes: int = 3  # crude syntax: class bigram chain
    words_per_text: tuple[int, int] = (2, 7)
    n_formulas: int = 0  # recurring multi-word formulas (administrative/votive style)
    p_formula: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["stem_syllables"] = list(self.stem_syllables)
        d["words_per_text"] = list(self.words_per_text)
        return d


@dataclass
class Word:
    stem: tuple[str, ...]  # phonemes
    suffix: tuple[str, ...]  # phonemes (possibly empty)
    lemma_id: int
    suffix_id: int | None

    @property
    def phonemes(self) -> tuple[str, ...]:
        return self.stem + self.suffix


class SyntheticLanguage:
    def __init__(self, cfg: LanguageConfig):
        self.cfg = cfg
        rng = random.Random(f"lang-{cfg.seed}")
        if cfg.n_consonants > len(CONSONANTS) or cfg.n_vowels > len(VOWELS):
            raise ValueError("inventory larger than available symbols")
        self.consonants = rng.sample(CONSONANTS, cfg.n_consonants)
        self.vowels = rng.sample(VOWELS, cfg.n_vowels)
        # Non-uniform phoneme preferences make the distribution language-like.
        self.c_weights = [rng.paretovariate(1.5) for _ in self.consonants]
        self.v_weights = [rng.paretovariate(1.5) for _ in self.vowels]
        shapes = list(cfg.syllable_shapes)
        sw = [cfg.syllable_shapes[s] for s in shapes]

        def syllable(allow_v: bool = True) -> tuple[str, ...]:
            while True:
                shape = rng.choices(shapes, sw)[0]
                if shape == "V" and not allow_v:
                    continue
                out = []
                for ch in shape:
                    if ch == "C":
                        out.append(rng.choices(self.consonants, self.c_weights)[0])
                    else:
                        out.append(rng.choices(self.vowels, self.v_weights)[0])
                return tuple(out)

        stems: list[tuple[str, ...]] = []
        seen: set[tuple[str, ...]] = set()
        attempts = 0
        while len(stems) < cfg.n_stems:
            attempts += 1
            if attempts > cfg.n_stems * 200:
                raise ValueError("could not generate enough distinct stems; enlarge inventory")
            k = rng.randint(*cfg.stem_syllables)
            st: tuple[str, ...] = ()
            for i in range(k):
                st += syllable(allow_v=(i == 0))
            if st not in seen:
                seen.add(st)
                stems.append(st)
        self.stems = stems
        self.stem_class = [rng.randrange(cfg.n_word_classes) for _ in stems]
        self.inflecting = [rng.random() < cfg.p_inflected for _ in stems]
        self.suffixes: list[tuple[str, ...]] = []
        while len(self.suffixes) < cfg.n_suffixes:
            sfx = tuple(rng.choices(self.vowels, self.v_weights)) if rng.random() < 0.4 else syllable(allow_v=False)
            if sfx not in self.suffixes:
                self.suffixes.append(sfx)
        self.suffix_weights = [rng.paretovariate(1.2) for _ in self.suffixes]
        ranks = list(range(1, len(stems) + 1))
        rng.shuffle(ranks)
        self.stem_weights = [1.0 / (r ** cfg.rank_exponent) for r in ranks]
        # word-class transition chain (start state = n_classes)
        n = cfg.n_word_classes
        self.class_trans = [[rng.paretovariate(1.0) for _ in range(n)] for _ in range(n + 1)]
        self.by_class = {c: [i for i, k in enumerate(self.stem_class) if k == c] for c in range(n)}
        self.formulas: list[list[Word]] = []
        for _ in range(cfg.n_formulas):
            self.formulas.append([self._word(rng, rng.randrange(n)) for _ in range(rng.randint(2, 3))])

    # -----------------------------------------------------------------------
    def _word(self, rng: random.Random, cls: int) -> Word:
        pool = self.by_class[cls] or list(range(len(self.stems)))
        lemma = rng.choices(pool, [self.stem_weights[i] for i in pool])[0]
        sid = None
        sfx: tuple[str, ...] = ()
        if self.inflecting[lemma] and self.suffixes:
            sid = rng.choices(range(len(self.suffixes)), self.suffix_weights)[0]
            sfx = self.suffixes[sid]
        return Word(stem=self.stems[lemma], suffix=sfx, lemma_id=lemma, suffix_id=sid)

    def sample_text(self, rng: random.Random) -> list[Word]:
        if self.formulas and rng.random() < self.cfg.p_formula:
            f = rng.choice(self.formulas)
            tail = [self._word(rng, rng.randrange(self.cfg.n_word_classes)) for _ in range(rng.randint(0, 2))]
            return list(f) + tail
        n_words = rng.randint(*self.cfg.words_per_text)
        state = self.cfg.n_word_classes
        words = []
        for _ in range(n_words):
            state = rng.choices(range(self.cfg.n_word_classes), self.class_trans[state])[0]
            words.append(self._word(rng, state))
        return words

    def sample_corpus(self, n_texts: int, stream: str) -> list[list[Word]]:
        """Independent sample. Different ``stream`` names give independent texts."""
        rng = random.Random(f"text-{self.cfg.seed}-{stream}")
        return [self.sample_text(rng) for _ in range(n_texts)]

    def description(self) -> dict[str, Any]:
        return {
            "consonants": self.consonants,
            "vowels": self.vowels,
            "suffixes": ["".join(s) for s in self.suffixes],
            "n_stems": len(self.stems),
        }

    def is_vowel(self, p: str) -> bool:
        return p in self.vowels


def derive_language(parent: SyntheticLanguage, divergence: float, seed: int) -> tuple[SyntheticLanguage, dict[str, str]]:
    """A related language descended from ``parent``.

    ``divergence`` in [0, 1] controls, together:

    * regular sound changes: each phoneme shifts to another (possibly a new
      phoneme or a merger with an existing one) with probability ``0.4 * d``;
    * lexical replacement: a share ``0.5 * d`` of stems is replaced by new words;
    * suffix replacement: a share ``0.5 * d`` of endings is replaced;
    * frequency drift: word frequencies are re-weighted by noise of size ``d``.

    Returns the daughter language and the regular sound correspondence
    (parent phoneme -> daughter phoneme). The correspondence is ground truth
    and must stay on the evaluator side.
    """
    rng = random.Random(f"derive-{parent.cfg.seed}-{seed}-{divergence}")
    d = max(0.0, min(1.0, divergence))
    child = copy.deepcopy(parent)
    corr: dict[str, str] = {}
    free_c = [c for c in CONSONANTS if c not in parent.consonants]
    free_v = [v for v in VOWELS if v not in parent.vowels]
    for group, free in ((parent.consonants, free_c), (parent.vowels, free_v)):
        for ph in group:
            if rng.random() < 0.4 * d:
                pool = [x for x in group if x != ph] + free
                new = rng.choice(pool)
                if new in free:
                    free.remove(new)
                corr[ph] = new
            else:
                corr[ph] = ph
    sh = lambda t: tuple(corr[p] for p in t)
    child.consonants = sorted({corr[c] for c in parent.consonants})
    child.vowels = sorted({corr[v] for v in parent.vowels})
    child.c_weights = [1.0] * len(child.consonants)
    child.v_weights = [1.0] * len(child.vowels)
    child.stems = [sh(st) for st in parent.stems]
    child.suffixes = [sh(sf) for sf in parent.suffixes]
    # New words and endings are built from the daughter's own phonemes.
    def new_stem() -> tuple[str, ...]:
        donor = rng.choice(parent.stems)
        out = []
        for p in donor:
            pool = child.vowels if p in parent.vowels else child.consonants
            out.append(rng.choice(pool))
        return tuple(out)
    for i in range(len(child.stems)):
        if rng.random() < 0.5 * d:
            child.stems[i] = new_stem()
    for i in range(len(child.suffixes)):
        if rng.random() < 0.5 * d:
            child.suffixes[i] = tuple(rng.choice(child.vowels if p in parent.vowels else child.consonants)
                                      for p in parent.suffixes[i])
    child.stem_weights = [w * math.exp(rng.gauss(0, 2 * d)) for w in parent.stem_weights]
    child.formulas = [[Word(stem=sh(w.stem), suffix=sh(w.suffix), lemma_id=w.lemma_id, suffix_id=w.suffix_id)
                       for w in f] for f in parent.formulas]
    child.cfg = copy.deepcopy(parent.cfg)
    child.cfg.seed = f"{parent.cfg.seed}-d{divergence}-{seed}"
    return child, corr
