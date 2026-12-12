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
