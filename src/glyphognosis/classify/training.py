"""Synthetic training and test sets for the script-type classifier.

Each sample is a freshly generated corpus. Language parameters, script
parameters, degradations and corpus size are all randomised, so the
classifier cannot key on one generator setting. Training and test sets use
disjoint seed ranges, i.e. disjoint languages.
"""

from __future__ import annotations

import dataclasses
import math
import random

from ..synth.language import LanguageConfig
from ..synth.script import ScriptConfig, control_corpus, generate
from .features import features

LABEL_OF = {"alphabetic": "alphabetic", "abjad": "abjad", "syllabic_cv": "syllabic",
            "logosyllabic": "logosyllabic", "logographic": "logographic"}

# Parameter ranges. "wide" is the training range since 0.6.0; it covers the 0.5.0
# training ("narrow") and test ("shifted") ranges. "novel" is for testing only: it
# varies things never varied in training (formulaic texts, transcription errors,
# heavy damage, steeper word-frequency curves, very short texts).
RANGES = {
    "narrow": {"n_consonants": (8, 18), "n_vowels": (3, 6), "cvc": (0.0, 0.5), "stem_syl_max": (2, 4),
               "n_stems": (150, 900), "words_max": (3, 10)},
    "shifted": {"n_consonants": (17, 20), "n_vowels": (5, 6), "cvc": (0.5, 0.9), "stem_syl_max": (4, 5),
                "n_stems": (900, 1500), "words_max": (10, 16)},
    "wide": {"n_consonants": (6, 20), "n_vowels": (2, 6), "cvc": (0.0, 0.9), "stem_syl_max": (1, 5),
             "n_stems": (100, 1500), "words_max": (2, 16), "rank_exponent": (0.7, 1.35)},
    "novel": {"n_consonants": (6, 20), "n_vowels": (2, 6), "cvc": (0.0, 0.9), "stem_syl_max": (1, 5),
              "n_stems": (100, 1500), "words_max": (1, 3), "rank_exponent": (1.35, 1.7),
              "n_formulas": (5, 30), "p_formula": (0.3, 0.7), "p_missing": (0.1, 0.25),
              "p_transcription_error": (0.02, 0.08)},
}
# 0.7.0 training: the wide ranges plus the damage and text styles of the "novel" set,
# drawn independently (so any mix can occur, including none).
RANGES["robust"] = dict(RANGES["wide"], words_max=(1, 16), rank_exponent=(0.7, 1.7),
                        mix={"n_formulas": (5, 30), "p_formula": (0.0, 0.7), "p_missing": (0.0, 0.25),
                             "p_transcription_error": (0.0, 0.08), "p_damage": (0.0, 0.2)})
# Frozen before any 0.7.0 tuning and used once, for the final report: conditions never
# varied in any training set (heavy homophony, polyvalence, numeral tails, reversed
# reading order), on top of the robust ranges.
RANGES["unseen"] = dict(RANGES["robust"], extra={"p_homophone": (0.4, 0.8), "max_homophones": (2, 4),
                                                 "p_polyvalent": (0.1, 0.3), "p_numeral_tail": (0.3, 0.7),
                                                 "p_rtl": 0.5})
# 0.7.0 final training: robust plus the "unseen" conditions, each present half the time.
# (The first 0.7.0 model, trained on "robust", failed on "unseen": 55% right and badly
# overconfident. "unseen" therefore stopped being a clean test; "unseen2" replaces it.)
RANGES["robust2"] = dict(RANGES["robust"], extra={"p_homophone": (0.0, 0.8), "max_homophones": (1, 4),
                                                  "p_polyvalent": (0.0, 0.3), "p_numeral_tail": (0.0, 0.7),
                                                  "p_rtl": 0.5}, extra_mix=True)
# Frozen before the robust2 model was trained; evaluated once. Conditions never varied in
# training: vowel-initial-heavy syllable structure, many word classes, rich inflection,
# 5 to 6 interchangeable signs per sound, near-total word-sign use in mixed scripts.
RANGES["unseen2"] = dict(RANGES["robust2"], v=(0.3, 0.7), n_word_classes=(6, 10), n_suffixes=(10, 25),
                         p_inflected=(0.8, 1.0), extra=dict(RANGES["robust2"]["extra"], max_homophones=(5, 6)),
                         n_logograms=(200, 400), p_logogram_use=(0.95, 1.0))
RANGES["train"] = RANGES["narrow"]  # name used by 0.5.0


def random_sample(seed: int, sizes: tuple[int, int] = (20, 600), ranges: str = "wide"
                  ) -> tuple[dict[str, float], str, dict]:
    R = RANGES[ranges]
    rng = random.Random(f"clf-{seed}")
    n = int(round(10 ** rng.uniform(*[math.log10(s) for s in sizes])))
    kind = rng.choice(["alphabetic", "abjad", "syllabic_cv", "logosyllabic", "logographic", "control"])
    if kind == "control":
        ctl = rng.choice(["iid_powerlaw", "chain_random", "slots"])
        n_signs = int(10 ** rng.uniform(1.2, 2.6))
        lo = rng.randint(2, 8)
        c = control_corpus(ctl, n, n_signs, seed=seed, length=(lo, lo + rng.randint(2, 25)))
        return features(c), "non_linguistic", {"kind": ctl, "n": n, "n_signs": n_signs}
    shapes = {"CV": rng.uniform(0.3, 1.0), "CVC": rng.uniform(*R["cvc"]), "V": rng.uniform(0.0, 0.3)}
    lcfg = LanguageConfig(seed=seed, n_consonants=rng.randint(*R["n_consonants"]), n_vowels=rng.randint(*R["n_vowels"]),
                          syllable_shapes=shapes, stem_syllables=(1, rng.randint(*R["stem_syl_max"])),
                          n_stems=rng.randint(*R["n_stems"]), n_suffixes=rng.randint(0, 8),
                          p_inflected=rng.uniform(0, 0.8), rank_exponent=rng.uniform(*R.get("rank_exponent", (0.8, 1.3))),
                          words_per_text=(1, rng.randint(*R["words_max"])),
                          n_formulas=rng.randint(*R["n_formulas"]) if "n_formulas" in R else 0,
                          p_formula=rng.uniform(*R["p_formula"]) if "p_formula" in R else 0.0)
    if kind == "logosyllabic":  # CV syllabary plus many word-signs, as in several historical systems
        ortho, n_logo, p_logo = "syllabic_cv", rng.randint(30, 200), rng.uniform(0.5, 0.95)
    else:
        ortho, n_logo, p_logo = kind, (rng.choice([0, 0, rng.randint(1, 15)]) if kind != "logographic" else 0), 0.8
    scfg = ScriptConfig(seed=seed, orthography=ortho, coda=rng.choice(["drop", "echo"]),
                        word_dividers=rng.random() < 0.6,
                        p_homophone=rng.choice([0.0, 0.0, rng.uniform(0, 0.4)]),
                        n_logograms=n_logo, p_logogram_use=p_logo,
                        p_missing=(rng.uniform(*R["p_missing"]) if "p_missing" in R
                                   else rng.choice([0.0, rng.uniform(0, 0.1)])),
                        p_transcription_error=rng.uniform(*R.get("p_transcription_error", (0.0, 0.0))))
    rng2 = random.Random(f"clf-extra-{seed}")  # separate stream: older ranges keep their samples
    if "mix" in R:
        M = R["mix"]
        if rng2.random() < 0.5:
            lcfg = dataclasses.replace(lcfg, n_formulas=rng2.randint(*M["n_formulas"]), p_formula=rng2.uniform(*M["p_formula"]))
        scfg = dataclasses.replace(
            scfg,
            p_missing=rng2.choice([0.0, rng2.uniform(*M["p_missing"])]),
            p_transcription_error=rng2.choice([0.0, rng2.uniform(*M["p_transcription_error"])]),
            p_damage=rng2.choice([0.0, rng2.uniform(*M["p_damage"])]))
    if "extra" in R:
        E = R["extra"]
        on = (lambda: rng2.random() < 0.5) if R.get("extra_mix") else (lambda: True)
        scfg = dataclasses.replace(scfg, p_homophone=rng2.uniform(*E["p_homophone"]) if on() else scfg.p_homophone,
                                   max_homophones=rng2.randint(*E["max_homophones"]),
                                   p_polyvalent=rng2.uniform(*E["p_polyvalent"]) if on() else 0.0,
                                   p_numeral_tail=rng2.uniform(*E["p_numeral_tail"]) if on() else 0.0,
                                   direction="rtl" if rng2.random() < E["p_rtl"] else "ltr")
    if "v" in R:  # language-structure overrides (unseen2)
        lcfg = dataclasses.replace(
            lcfg, syllable_shapes=dict(lcfg.syllable_shapes, V=rng2.uniform(*R["v"])),
            n_word_classes=rng2.randint(*R["n_word_classes"]), n_suffixes=rng2.randint(*R["n_suffixes"]),
            p_inflected=rng2.uniform(*R["p_inflected"]))
        if kind == "logosyllabic":
            scfg = dataclasses.replace(scfg, n_logograms=rng2.randint(*R["n_logograms"]),
                                       p_logogram_use=rng2.uniform(*R["p_logogram_use"]))
    for _ in range(6):  # small inventories with short stems cannot supply many distinct stems
        try:
            b = generate(lcfg, scfg, n)
            break
        except ValueError:
            lcfg = dataclasses.replace(lcfg, n_stems=max(20, lcfg.n_stems // 2))
    else:
        raise ValueError("could not generate a language for this sample")
    return features(b.corpus), LABEL_OF[kind], {"kind": kind, "n": n, "dividers": scfg.word_dividers}


def build(seeds: range, sizes: tuple[int, int] = (20, 600), ranges: str = "wide"):
    X, y, meta = [], [], []
    for s in seeds:
        f, lab, m = random_sample(s, sizes, ranges)
        X.append(f)
        y.append(lab)
        meta.append(m)
    return X, y, meta
