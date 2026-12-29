"""How much text does each kind of script need? A frozen, held-out measurement.

    python benchmarks/requirements.py draw text-requirements-v1          # write the frozen set (never overwrites)
    python benchmarks/requirements.py draw short-undivided-v1            # short texts without dividers (0.12)
    python benchmarks/requirements.py draw spelling-choice-v1            # choosing the kind of spelling (0.13)
    python benchmarks/requirements.py draw small-corpora-v1              # complete readings from small corpora (0.14)
    python benchmarks/requirements.py draw rare-signs-v1                 # signs seen once or twice (0.15)
    python benchmarks/requirements.py draw related-languages-v1          # only a related language is known (0.16)
    python benchmarks/requirements.py draw related-languages-v2          # the same, a new set (0.17)
    python benchmarks/requirements.py draw related-languages-v3          # which of those readings to trust (0.18)
    python benchmarks/requirements.py draw related-languages-v4          # the same, a new set (0.19)
    python benchmarks/requirements.py draw mistaken-spelling-v1          # readings in the wrong kind of spelling (0.20)
    python benchmarks/requirements.py draw second-look-v1               # reading again after such a refusal (0.21)
    python benchmarks/frozen.py register text-requirements-v1            # record its SHA-256, then commit
    python benchmarks/requirements.py run text-requirements-v1 OUT [--workers 4] [--stages type read related refused withheld controls]
    python benchmarks/requirements.py report text-requirements-v1 OUT    # tables from OUT/rows.jsonl

The decoder is not changed or tuned here. The set measures, for broad script
families defined only by general parameters (how many sounds a sign writes,
how many word-signs there are, how long the texts are), the amount of text at
which each step of a decipherment starts to succeed:

1. *type*: from the signs alone, is the corpus recognised as language and is
   its script family named correctly (no candidate language needed)?
2. *read*: with a sample of the right language but the spelling withheld,
   does the solver read the sound signs (pass rule "read" of frozen.py)?
3. *related*: the same with only a close relative of the language (regular
   sound changes, part of the vocabulary replaced).
4. *controls*: sign systems that encode no language, and a wrong language,
   must not yield sign claims at any size.

Corpus size is the total number of sign tokens (all splits), the figure one
can count for any real corpus. Each case draws its own language from broad
ranges, so a threshold is not a property of one language.

Sizes are run in ascending order per (stage, family). The stopping rule is part
of the frozen file: once every seed passes at two consecutive sizes, larger
sizes of that family are recorded as "not run (passed below)".

Every case is written to OUT/rows.jsonl as it finishes (failures and crashes
included); a run that stops can be resumed with the same command.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frozen import HELD_OUT_SEED_BASE, HERE, judge, load_registry, sha256  # noqa: E402

# ---------------------------------------------------------------------------
# script families: general parameters only, nothing modelled on a particular script
# ---------------------------------------------------------------------------

FAMILIES = {
    "alphabetic": {"label": "alphabetic", "script": {"orthography": "alphabetic"}, "iters": 30000,
                   "doc": "one sign per sound, vowels written"},
    "consonantal": {"label": "abjad", "script": {"orthography": "abjad"}, "iters": 30000,
                    "doc": "one sign per consonant, vowels not written"},
    "syllabic": {"label": "syllabic", "script": {"orthography": "syllabic_cv"}, "iters": 150000,
                 "doc": "one sign per consonant-vowel syllable"},
    "logosyllabic": {"label": "logosyllabic", "script": {"orthography": "syllabic_cv"}, "iters": 150000,
                     "logograms": (50, 100), "logogram_use": (0.6, 0.9),
                     "doc": "syllabary plus 50 to 100 word-signs for the most frequent words"},
    "logosyllabic_large": {"label": "logosyllabic", "script": {"orthography": "syllabic_cv"}, "iters": 150000,
                           "logograms": (200, 300), "logogram_use": (0.8, 0.95), "n_stems": (700, 1000),
                           "doc": "syllabary plus 200 to 300 word-signs (a few hundred distinct signs)"},
    "logosyllabic_large_short": {"label": "logosyllabic", "script": {"orthography": "syllabic_cv",
                                                                     "word_dividers": False},
                                 "iters": 150000, "logograms": (200, 300), "logogram_use": (0.8, 0.95),
                                 "n_stems": (700, 1000), "words": (1, 3),
                                 "doc": "as above, but texts of one to three words and no word dividers"},
    "word_signs": {"label": "logographic", "script": {"orthography": "logographic"}, "iters": 0,
                   "doc": "one sign per word stem and one per ending; no sound values (type stage only)"},
}
CONTROLS = {"control_iid_powerlaw": "iid_powerlaw", "control_chain_random": "chain_random",
            "control_slots": "slots"}
READ_FAMILIES = [f for f in FAMILIES if f != "word_signs"]

TYPE_SIZES = [125, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000]
READ_SIZES = [250, 500, 1000, 2000, 4000, 8000, 16000]
RELATED_DIVERGENCE = 0.3


def _language(rng: random.Random, fam: dict) -> dict:
    """A language drawn from broad ranges (every case its own)."""
    lo_w, hi_w = fam.get("words", (2, rng.randint(4, 10)))
    return {"n_consonants": rng.randint(8, 18), "n_vowels": rng.randint(3, 6),
            "syllable_shapes": {"CV": round(rng.uniform(0.4, 0.8), 3), "CVC": round(rng.uniform(0.0, 0.4), 3),
                                "V": round(rng.uniform(0.05, 0.2), 3)},
            "stem_syllables": [1, rng.randint(2, 4)], "n_stems": rng.randint(*fam.get("n_stems", (400, 900))),
            "n_suffixes": rng.randint(2, 8), "rank_exponent": round(rng.uniform(0.9, 1.2), 3),
            "words_per_text": [lo_w, hi_w]}


def _script(rng: random.Random, fam: dict) -> dict:
    s = dict(fam["script"])
    if s["orthography"] == "syllabic_cv":
        s["coda"] = rng.choice(["drop", "echo"])
    if "logograms" in fam:
        s["n_logograms"] = rng.randint(*fam["logograms"])
        s["p_logogram_use"] = round(rng.uniform(*fam["logogram_use"]), 3)
    return s


def draw_text_requirements_v1() -> dict:
    rng = random.Random("frozen-text-requirements-v1")
    seeds = iter(range(HELD_OUT_SEED_BASE + 3000, HELD_OUT_SEED_BASE + 9000))
    cases = []
    for fname, fam in {**FAMILIES, **{c: {} for c in CONTROLS}}.items():
        for size in TYPE_SIZES:
            for k in range(10):
                s = next(seeds)
                c = {"id": f"type-{fname}-t{size}-{k}", "stage": "type", "family": fname, "tokens": size,
                     "seed": s, "expect": "type"}
                if fname in CONTROLS:
                    c.update(control=CONTROLS[fname], n_signs=int(round(10 ** rng.uniform(1.3, 2.6))),
                             length=[rng.randint(2, 6), rng.randint(8, 24)])
                else:
                    c.update(language=_language(rng, fam), script=_script(rng, fam))
                cases.append(c)
    for stage, n_seeds in (("read", 3), ("related", 2)):
        for fname in READ_FAMILIES:
            fam = FAMILIES[fname]
            for size in READ_SIZES:
                for k in range(n_seeds):
                    c = {"id": f"{stage}-{fname}-t{size}-{k}", "stage": stage, "family": fname, "tokens": size,
                         "seed": next(seeds), "expect": "read", "language": _language(rng, fam),
                         "script": _script(rng, fam), "iters": fam["iters"]}
                    if stage == "related":
                        c["reference"] = {"divergence": RELATED_DIVERGENCE}
                    cases.append(c)
    big = FAMILIES["logosyllabic_large"]
    for size in (2000, 16000):
        for ctl in CONTROLS.values():
            cases.append({"id": f"controls-{ctl}-t{size}", "stage": "controls", "family": f"control_{ctl}",
                          "tokens": size, "seed": next(seeds), "expect": "no_claims", "control": ctl,
                          "language": _language(rng, big), "script": _script(rng, big), "iters": 150000})
        cases.append({"id": f"controls-unrelated-t{size}", "stage": "controls", "family": "wrong_language",
                      "tokens": size, "seed": next(seeds), "expect": "no_claims",
                      "reference": {"unrelated": True}, "language": _language(rng, big),
                      "script": _script(rng, big), "iters": 150000})
    return {
        "name": "text-requirements-v1",
        "frozen_on": "2026-12-20",
        "purpose": "How much text (sign tokens) does each broad script family need before the script type is "
                   "recognised and before its sound signs are read, with the right language and with a close "
                   "relative, and do controls stay unread at every size?",
        "families": {k: v["doc"] for k, v in FAMILIES.items()},
        "defaults": {"n_reference_texts": 3000, "restarts": 6, "null_runs": 19, "decoy_runs": 19,
                     "infer_orthography": True},
        "stop_rule": "sizes run in ascending order per stage and family; after two consecutive sizes at which "
                     "every seed passes, larger sizes are not run and are counted as passed",
        "pass_rules": {
            "type": "linguistic families: the classifier's decision is the true family; controls: the decision "
                    "is not a linguistic family (non-language or undetermined)",
            "read": "verdict is not inconclusive, at least 80% of sound signs are read right (readings expanded "
                    "through each side's sound changes; over-merging counts as wrong), and claimed signs are at "
                    "least 95% right",
            "no_claims": "no sign value is claimed and the verdict is not consistent",
        },
        "cases": cases,
    }


# Short texts without word dividers (short-undivided-v1, frozen 2026-12-20, before 0.12).
# Every text is one to three words and no script writes word dividers. The reference sample
# is sized in words, not texts: with one to three words per text, 3,000 texts (the default
# above) give the candidate language only about 6,000 words, a third of what the other
# families get, which would confound "short texts" with "little reference text".
SHORT_FAMILIES = {
    f"{k}_short": {**v, "script": {**v["script"], "word_dividers": False}, "words": (1, 3),
                   "doc": v["doc"] + "; texts of one to three words, no word dividers"}
    for k, v in FAMILIES.items() if k in ("alphabetic", "consonantal", "syllabic", "logosyllabic",
                                          "logosyllabic_large")
}
SHORT_SIZES = [500, 1000, 2000, 4000, 8000, 16000]


def draw_short_undivided_v1() -> dict:
    rng = random.Random("frozen-short-undivided-v1")
    seeds = iter(range(HELD_OUT_SEED_BASE + 9000, HELD_OUT_SEED_BASE + 10000))
    cases = []
    for fname, fam in SHORT_FAMILIES.items():
        for size in SHORT_SIZES:
            for k in range(3):
                cases.append({"id": f"read-{fname}-t{size}-{k}", "stage": "read", "family": fname, "tokens": size,
                              "seed": next(seeds), "expect": "read", "language": _language(rng, fam),
                              "script": _script(rng, fam), "iters": fam["iters"]})
    big = SHORT_FAMILIES["logosyllabic_large_short"]
    for size in (2000, 8000):
        for ctl in CONTROLS.values():
            cases.append({"id": f"controls-{ctl}-t{size}", "stage": "controls", "family": f"control_{ctl}",
                          "tokens": size, "seed": next(seeds), "expect": "no_claims", "control": ctl,
                          "language": _language(rng, big), "script": _script(rng, big), "iters": 150000})
        cases.append({"id": f"controls-unrelated-t{size}", "stage": "controls", "family": "wrong_language",
                      "tokens": size, "seed": next(seeds), "expect": "no_claims",
                      "reference": {"unrelated": True}, "language": _language(rng, big),
                      "script": _script(rng, big), "iters": 150000})
    return {
        "name": "short-undivided-v1",
        "frozen_on": "2026-12-20",
        "purpose": "Are short texts (one to three words) without word dividers read, for each broad script "
                   "family, with the right language and the spelling withheld; and do controls of the same "
                   "shape stay unread?",
        "families": {k: v["doc"] for k, v in SHORT_FAMILIES.items()},
        "defaults": {"n_reference_texts": 6750, "restarts": 6, "null_runs": 19, "decoy_runs": 19,
                     "infer_orthography": True},
        "reference_note": "6,750 reference texts of one to three words: about 13,500 words, about what 3,000 "
                          "texts of the families with longer texts give",
        "stop_rule": "sizes run in ascending order per stage and family; after two consecutive sizes at which "
                     "every seed passes, larger sizes are not run and are counted as passed",
        "pass_rules": {
            "read": "verdict is not inconclusive, at least 80% of sound signs are read right (readings expanded "
                    "through each side's sound changes; over-merging counts as wrong), and claimed signs are at "
                    "least 95% right",
            "no_claims": "no sign value is claimed and the verdict is not consistent",
        },
        "cases": cases,
    }


# Choosing the kind of spelling (spelling-choice-v1, frozen 2026-12-21, before 0.13).
# Every reading case withholds the spelling: the solver must choose between one sign per
# sound, consonants only, and consonant-vowel syllables. The families mix the conditions
# under which that choice went wrong before: large sign inventories (a language with many
# consonants and vowels gives a syllabary of 75 to 120 signs), small corpora, and short
# texts without dividers. Consonant-only and one-per-sound scripts are included so that a
# change cannot win by always choosing syllables. Inventory ranges are general parameters
# of the generator; nothing is modelled on a particular script.
CHOICE_FAMILIES = {
    "syllabic": {**FAMILIES["syllabic"]},
    "syllabic_short": {**SHORT_FAMILIES["syllabic_short"]},
    "syllabic_rich": {**FAMILIES["syllabic"], "inventory": ((15, 20), (5, 6)),
                      "doc": "one sign per consonant-vowel syllable, 15 to 20 consonants and 5 or 6 vowels"},
    "syllabic_rich_short": {**SHORT_FAMILIES["syllabic_short"], "inventory": ((15, 20), (5, 6)),
                            "doc": "as syllabic_rich; texts of one to three words, no word dividers"},
    "logosyllabic_short": {**SHORT_FAMILIES["logosyllabic_short"]},
    "consonantal": {**FAMILIES["consonantal"]},
    "consonantal_rich_short": {**SHORT_FAMILIES["consonantal_short"], "inventory": ((15, 20), (5, 6)),
                               "doc": "one sign per consonant, vowels not written, 15 to 20 consonants; texts of "
                                      "one to three words, no word dividers"},
    "alphabetic_short": {**SHORT_FAMILIES["alphabetic_short"]},
}
CHOICE_SIZES = [500, 1000, 2000, 4000, 8000]
KIND_OF = {"alphabetic": "alphabetic", "abjad": "abjad", "syllabic_cv": "syllabic"}


def draw_spelling_choice_v1() -> dict:
    rng = random.Random("frozen-spelling-choice-v1")
    seeds = iter(range(HELD_OUT_SEED_BASE + 10000, HELD_OUT_SEED_BASE + 11000))
    cases = []
    for fname, fam in CHOICE_FAMILIES.items():
        for size in CHOICE_SIZES:
            for k in range(3):
                lang = _language(rng, fam)
                if "inventory" in fam:
                    (c_lo, c_hi), (v_lo, v_hi) = fam["inventory"]
                    lang.update(n_consonants=rng.randint(c_lo, c_hi), n_vowels=rng.randint(v_lo, v_hi))
                c = {"id": f"read-{fname}-t{size}-{k}", "stage": "read", "family": fname, "tokens": size,
                     "seed": next(seeds), "expect": "read", "language": lang, "script": _script(rng, fam),
                     "iters": fam["iters"]}
                if fam.get("words") == (1, 3):
                    c["settings"] = {"n_reference_texts": 6750}
                cases.append(c)
    big = CHOICE_FAMILIES["syllabic_rich_short"]
    for size in (2000, 8000):
        for ctl in CONTROLS.values():
            cases.append({"id": f"controls-{ctl}-t{size}", "stage": "controls", "family": f"control_{ctl}",
                          "tokens": size, "seed": next(seeds), "expect": "no_claims", "control": ctl,
                          "language": _language(rng, big), "script": _script(rng, big), "iters": 150000,
                          "settings": {"n_reference_texts": 6750}})
        cases.append({"id": f"controls-unrelated-t{size}", "stage": "controls", "family": "wrong_language",
                      "tokens": size, "seed": next(seeds), "expect": "no_claims",
                      "reference": {"unrelated": True}, "language": _language(rng, big),
                      "script": _script(rng, big), "iters": 150000, "settings": {"n_reference_texts": 6750}})
    return {
        "name": "spelling-choice-v1",
        "frozen_on": "2026-12-21",
        "purpose": "With the spelling withheld, does the solver choose the right kind of spelling (one sign per "
                   "sound, consonants only, or consonant-vowel syllables) and read the sound signs, in particular "
                   "for syllabaries with large sign inventories or small corpora; and do controls stay unread?",
        "families": {k: v["doc"] for k, v in CHOICE_FAMILIES.items()},
        "defaults": {"n_reference_texts": 3000, "restarts": 6, "null_runs": 19, "decoy_runs": 19,
                     "infer_orthography": True},
        "reference_note": "families with texts of one to three words get 6,750 reference texts (about 13,500 "
                          "words, as in short-undivided-v1); the others 3,000 texts (case field settings)",
        "stop_rule": "sizes run in ascending order per stage and family; after two consecutive sizes at which "
                     "every seed passes, larger sizes are not run and are counted as passed",
        "pass_rules": {
            "read": "verdict is not inconclusive, at least 80% of sound signs are read right (readings expanded "
                    "through each side's sound changes; over-merging counts as wrong), and claimed signs are at "
                    "least 95% right",
            "no_claims": "no sign value is claimed and the verdict is not consistent",
        },
        "reported": {
            "kind": "for every reading case run: the kind of spelling chosen (alphabetic, abjad, syllabic, or "
                    "none of these) against the true kind; a wrong kind is reported separately from 'none'",
        },
        "cases": cases,
    }


# Complete readings from small corpora (small-corpora-v1, frozen 2026-12-21, before 0.14).
# The earlier rule "read" also passes a *partial* verdict that claims nothing. Here a case
# passes only when the reading is complete: the verdict is consistent (independent searches
# agree) and signs are claimed and right. The old rule is reported beside it. Sizes stop at
# 4,000 tokens; large syllabaries get more seeds. Consonant-only and one-per-sound scripts
# and syllabaries with word-signs are included to show regressions, and there are more
# controls than before, at small sizes, because a change that makes searches agree more
# easily could also make them agree on nothing. Each language is checked at drawing time to
# have enough distinct stems (one case of spelling-choice-v1 crashed in the generator).
SMALL_FAMILIES = {
    "syllabic": (CHOICE_FAMILIES["syllabic"], 3),
    "syllabic_short": (CHOICE_FAMILIES["syllabic_short"], 3),
    "syllabic_rich": (CHOICE_FAMILIES["syllabic_rich"], 4),
    "syllabic_rich_short": (CHOICE_FAMILIES["syllabic_rich_short"], 4),
    "logosyllabic_short": (CHOICE_FAMILIES["logosyllabic_short"], 2),
    "consonantal_rich_short": (CHOICE_FAMILIES["consonantal_rich_short"], 3),
    "alphabetic_short": (CHOICE_FAMILIES["alphabetic_short"], 3),
}
SMALL_SIZES = [500, 1000, 2000, 4000]


def _checked_language(rng: random.Random, fam: dict, seed: int) -> dict:
    """A language for ``fam`` that the generator can build with this seed (redrawn until it can)."""
    from glyphognosis.synth.language import LanguageConfig, SyntheticLanguage

    while True:
        lang = _language(rng, fam)
        if "inventory" in fam:
            (c_lo, c_hi), (v_lo, v_hi) = fam["inventory"]
            lang.update(n_consonants=rng.randint(c_lo, c_hi), n_vowels=rng.randint(v_lo, v_hi))
        try:
            for s in (seed, seed + 5000):  # the second seed is the unrelated reference of the controls
                SyntheticLanguage(LanguageConfig(seed=s, **{k: tuple(v) if isinstance(v, list) else v
                                                            for k, v in lang.items()}))
            return lang
        except ValueError:
            continue


def draw_small_corpora_v1() -> dict:
    rng = random.Random("frozen-small-corpora-v1")
    seeds = iter(range(HELD_OUT_SEED_BASE + 11000, HELD_OUT_SEED_BASE + 12000))
    cases = []
    for fname, (fam, n_seeds) in SMALL_FAMILIES.items():
        for size in SMALL_SIZES:
            for k in range(n_seeds):
                s = next(seeds)
                c = {"id": f"read-{fname}-t{size}-{k}", "stage": "read", "family": fname, "tokens": size,
                     "seed": s, "expect": "complete", "language": _checked_language(rng, fam, s),
                     "script": _script(rng, fam), "iters": fam["iters"]}
                if fam.get("words") == (1, 3):
                    c["settings"] = {"n_reference_texts": 6750}
                cases.append(c)
    for size, shape in ((500, "syllabic_rich_short"), (1000, "syllabic_rich"), (2000, "syllabic_rich_short"),
                        (4000, "syllabic_rich")):
        fam = SMALL_FAMILIES[shape][0]
        extra = {"settings": {"n_reference_texts": 6750}} if fam.get("words") == (1, 3) else {}
        for name, field in [(c, {"control": c}) for c in CONTROLS.values()] + [
                ("unrelated", {"reference": {"unrelated": True}})]:
            s = next(seeds)
            cases.append({"id": f"controls-{name}-t{size}", "stage": "controls",
                          "family": "wrong_language" if name == "unrelated" else f"control_{name}",
                          "tokens": size, "seed": s, "expect": "no_claims", **field,
                          "language": _checked_language(rng, fam, s), "script": _script(rng, fam),
                          "iters": 150000, **extra})
    return {
        "name": "small-corpora-v1",
        "frozen_on": "2026-12-21",
        "purpose": "From corpora of 500 to 4,000 sign tokens, with the spelling withheld, does the solver give a "
                   "complete reading (independent searches agree, and signs are claimed and right), in particular "
                   "for syllabaries of 15 to 20 consonants; and do controls of the same sizes stay unread?",
        "families": {k: v[0]["doc"] for k, v in SMALL_FAMILIES.items()},
        "defaults": {"n_reference_texts": 3000, "restarts": 6, "null_runs": 19, "decoy_runs": 19,
                     "infer_orthography": True},
        "reference_note": "families with texts of one to three words get 6,750 reference texts (about 13,500 "
                          "words), the others 3,000 texts (case field settings)",
        "stop_rule": "sizes run in ascending order per stage and family; after two consecutive sizes at which "
                     "every seed passes, larger sizes are not run and are counted as passed",
        "pass_rules": {
            "complete": "verdict is consistent, at least one sign is claimed, at least 80% of sound signs are read "
                        "right (readings expanded through each side's sound changes; over-merging counts as "
                        "wrong), and claimed signs are at least 95% right",
            "no_claims": "no sign value is claimed and the verdict is not consistent",
        },
        "reported": {
            "kind": "for every reading case run: the kind of spelling chosen against the true kind",
            "read": "for every reading case run: whether it passes the rule 'read' of the earlier sets, which "
                    "also accepts a partial verdict",
        },
        "cases": cases,
    }


# Signs seen once or twice (rare-signs-v1, frozen 2026-12-22, before 0.15).
# In small-corpora-v1 most remaining failures were readings with nearly every token right and
# too many rare signs wrong. The measure here is the share of sound signs with one or two
# tokens in the solver's text (dev and val) that are read right, over every reading case, with
# the claims made for such signs beside it; the rule "complete" is kept as the pass rule.
# There is no stopping rule, so before and after are measured on the same signs. Two groups
# guard against assumptions that only suit the generator: syllabaries in which 30% of the
# syllables have two or three interchangeable signs (a model that takes for granted that two
# signs never share a value fails there), and a close relative as reference (a model that
# leans on the reference's exact words may fail there).
RARE_FAMILIES = {
    "syllabic": (CHOICE_FAMILIES["syllabic"], (3, 3, 2)),
    "syllabic_short": (CHOICE_FAMILIES["syllabic_short"], (3, 3, 2)),
    "syllabic_rich": (CHOICE_FAMILIES["syllabic_rich"], (4, 4, 2)),
    "syllabic_rich_short": (CHOICE_FAMILIES["syllabic_rich_short"], (4, 4, 2)),
    "syllabic_homophones": ({**CHOICE_FAMILIES["syllabic"],
                             "script": {**CHOICE_FAMILIES["syllabic"]["script"], "p_homophone": 0.3},
                             "doc": "one sign per consonant-vowel syllable, but 30% of the syllables have two or "
                                    "three interchangeable signs"}, (3, 3, 2)),
    "logosyllabic_short": (CHOICE_FAMILIES["logosyllabic_short"], (2, 2, 2)),
    "consonantal_rich_short": (CHOICE_FAMILIES["consonantal_rich_short"], (3, 2, 1)),
    "alphabetic_short": (CHOICE_FAMILIES["alphabetic_short"], (2, 2, 1)),
}
RARE_SIZES = [500, 1000, 2000]


def draw_rare_signs_v1() -> dict:
    rng = random.Random("frozen-rare-signs-v1")
    seeds = iter(range(HELD_OUT_SEED_BASE + 12000, HELD_OUT_SEED_BASE + 13000))
    cases = []

    def add(stage: str, family: str, fam: dict, size: int, name: str, expect: str, **extra) -> None:
        s = next(seeds)
        c = {"id": f"{stage}-{name}-t{size}", "stage": stage, "family": family, "tokens": size, "seed": s,
             "expect": expect, "language": _checked_language(rng, fam, s), "script": _script(rng, fam),
             "iters": fam["iters"], **extra}
        c["id"] += f"-{sum(x['id'].startswith(c['id']) for x in cases)}"
        if fam.get("words") == (1, 3):
            c["settings"] = {"n_reference_texts": 6750}
        cases.append(c)

    for fname, (fam, n_seeds) in RARE_FAMILIES.items():
        for size, n in zip(RARE_SIZES, n_seeds):
            for _ in range(n):
                add("read", fname, fam, size, fname, "complete")
    for shape in ("syllabic", "syllabic_rich_short"):
        for size in (1000, 2000):
            for _ in range(2):
                add("related", shape, RARE_FAMILIES[shape][0], size, shape, "complete",
                    reference={"divergence": RELATED_DIVERGENCE})
    for size, shape in ((500, "syllabic_rich"), (1000, "syllabic_rich_short"), (2000, "syllabic_homophones")):
        fam = RARE_FAMILIES[shape][0]
        for name, field in [(c, {"control": c}) for c in CONTROLS.values()] + [
                ("unrelated", {"reference": {"unrelated": True}})]:
            add("controls", "wrong_language" if name == "unrelated" else f"control_{name}", fam, size, name,
                "no_claims", **field)
    return {
        "name": "rare-signs-v1",
        "frozen_on": "2026-12-22",
        "purpose": "From corpora of 500 to 2,000 sign tokens, with the spelling withheld, how many of the sound "
                   "signs seen only once or twice are read right, and are the claims made for them right; and do "
                   "controls of the same sizes stay unread?",
        "families": {k: v[0]["doc"] for k, v in RARE_FAMILIES.items()},
        "defaults": {"n_reference_texts": 3000, "restarts": 6, "null_runs": 19, "decoy_runs": 19,
                     "infer_orthography": True},
        "reference_note": "families with texts of one to three words get 6,750 reference texts (about 13,500 "
                          "words), the others 3,000 texts (case field settings); stage 'related' gives the solver "
                          "a close relative of the language instead of the language itself",
        "stop_rule": None,
        "main_measure": "share of sound signs with one or two tokens in dev and val that are read right, pooled "
                        "over all cases of stage 'read' (signs of a run that chose no spelling count as wrong); "
                        "signs are counted only if they occur in dev, since only those get a value",
        "success": "the main measure rises, claimed signs stay at least 95% right overall and among those rare "
                   "signs, no family passes fewer cases, and no control claims a sign that it did not claim before",
        "pass_rules": {
            "complete": "verdict is consistent, at least one sign is claimed, at least 80% of sound signs are read "
                        "right (readings expanded through each side's sound changes; over-merging counts as "
                        "wrong), and claimed signs are at least 95% right",
            "no_claims": "no sign value is claimed and the verdict is not consistent",
        },
        "reported": {
            "kind": "for every reading case run: the kind of spelling chosen against the true kind",
            "by_count": "sound signs read right and claimed, by their number of tokens in dev and val",
            "read": "for every reading case run: whether it passes the rule 'read' of the earlier sets, which "
                    "also accepts a partial verdict",
        },
        "cases": cases,
    }


# Only a related language is known (related-languages-v1, frozen 2026-12-22, before 0.16).
# In rare-signs-v1 a reference one step away from the cipher's language gave 4 complete
# readings in 8, and the claims made through it were the least reliable ones. Three kinds of
# relative are drawn here: a descendant as in the earlier sets (divergence 0.3: about one word
# in seven replaced), a more distant descendant (0.5: one in four), and a sister language
# (synth.relatives): both languages have changed since they parted, so the cipher's language
# can have merged or lost sounds that the reference keeps, and sounds can have changed only in
# some surroundings. A small group with the right language shows what a change costs there.
RELATIVES = {"descendant": lambda rng: {"divergence": 0.3},
             "distant": lambda rng: {"divergence": 0.5},
             "sister": lambda rng: {"sister": {"changes": [rng.randint(1, 4), rng.randint(1, 4)],
                                               "replaced": 0.15, "drift": 0.6}}}
RELATED_FAMILIES = ("syllabic", "syllabic_short", "syllabic_rich_short", "consonantal_rich_short", "alphabetic_short")


def draw_related_languages_v1() -> dict:
    rng = random.Random("frozen-related-languages-v1")
    seeds = iter(range(HELD_OUT_SEED_BASE + 13000, HELD_OUT_SEED_BASE + 14000))
    cases = []

    def add(stage: str, family: str, shape: str, size: int, name: str, expect: str, **extra) -> None:
        s, fam = next(seeds), RARE_FAMILIES[shape][0]
        c = {"id": f"{stage}-{name}-t{size}", "stage": stage, "family": family, "tokens": size, "seed": s,
             "expect": expect, "language": _checked_language(rng, fam, s), "script": _script(rng, fam),
             "iters": fam["iters"], **extra}
        c["id"] += f"-{sum(x['id'].startswith(c['id']) for x in cases)}"
        if fam.get("words") == (1, 3):
            c["settings"] = {"n_reference_texts": 6750}
        cases.append(c)

    for kind, reference in RELATIVES.items():
        for shape in RELATED_FAMILIES:
            for size, n in ((1000, 2), (2000, 2)):
                for _ in range(n):
                    add("related", f"{kind}, {shape}", shape, size, f"{kind}-{shape}", "complete",
                        reference=reference(rng))
    for shape in RELATED_FAMILIES:
        add("read", shape, shape, 1000, shape, "complete")
        add("read", shape, shape, 2000, shape, "complete")
    for size, shape in ((1000, "syllabic"), (2000, "syllabic_rich_short")):
        for name, field in [(c, {"control": c}) for c in CONTROLS.values()] + [
                ("unrelated", {"reference": {"unrelated": True}})]:
            add("controls", "wrong_language" if name == "unrelated" else f"control_{name}", shape, size, name,
                "no_claims", **field)
    add("controls", "wrong_language", "consonantal_rich_short", 2000, "unrelated-consonantal", "no_claims",
        reference={"unrelated": True})
    add("controls", "wrong_language", "alphabetic_short", 2000, "unrelated-alphabetic", "no_claims",
        reference={"unrelated": True})
    return {
        "name": "related-languages-v1",
        "frozen_on": "2026-12-22",
        "purpose": "From corpora of 1,000 and 2,000 sign tokens, with the spelling withheld and only a related "
                   "language known, how many readings are complete, how many sound signs are read right, and are "
                   "the claims right; and do controls and unrelated languages stay unread?",
        "families": {"descendant": "the reference descends from the cipher's language, divergence 0.3",
                     "distant": "the same, divergence 0.5",
                     "sister": "both descend from one ancestor, each by one to four regular sound changes (mergers, "
                               "new sounds, losses; everywhere or only in some surroundings); 15% of the stems "
                               "replaced, word frequencies drifted",
                     **{k: RARE_FAMILIES[k][0]["doc"] for k in RELATED_FAMILIES}},
        "defaults": {"n_reference_texts": 3000, "restarts": 6, "null_runs": 19, "decoy_runs": 19,
                     "infer_orthography": True},
        "reference_note": "families with texts of one to three words get 6,750 reference texts (about 13,500 "
                          "words), the others 3,000 texts (case field settings)",
        "stop_rule": None,
        "main_measure": "cases of stage 'related' that pass the rule 'complete'; beside it, over the same cases, "
                        "the share of sound signs read right and the share of claims that are right",
        "success": "more related cases pass, at least 97% of the claims made through a relative are right, no "
                   "fewer cases with the right language pass, and no control claims a sign",
        "pass_rules": {
            "complete": "verdict is consistent, at least one sign is claimed, at least 80% of sound signs are read "
                        "right (a value is right if it is a regular counterpart of the sign's true value in the "
                        "reference language), and claimed signs are at least 95% right",
            "no_claims": "no sign value is claimed and the verdict is not consistent",
        },
        "reported": {
            "kind": "for every reading case run: the kind of spelling chosen against the true kind",
            "read": "for every reading case run: whether it passes the rule 'read' of the earlier sets, which "
                    "also accepts a partial verdict",
            "by_count": "for every reading case: sound signs, signs read right, claims and right claims, by the "
                        "sign's number of tokens in dev and val (1-2, 3-5, 6 and more)",
        },
        "cases": cases,
    }


# Only a related language is known, second set (related-languages-v2, frozen 2026-12-22, before 0.17).
# On related-languages-v1 most wrong claims came from syllabaries taken for consonant-only scripts
# (4 of 36), and some from sound changes that merged several sounds into one. The relatives are
# drawn as there. Since the choice of the spelling comes before everything else, the group with
# the right language also has syllabaries with interchangeable signs and scripts with word-signs,
# and there is an unrelated language for every shape.
def draw_related_languages_v2() -> dict:
    rng = random.Random("frozen-related-languages-v2")
    seeds = iter(range(HELD_OUT_SEED_BASE + 14000, HELD_OUT_SEED_BASE + 15000))
    cases = []

    def add(stage: str, family: str, shape: str, size: int, name: str, expect: str, **extra) -> None:
        s, fam = next(seeds), RARE_FAMILIES[shape][0]
        c = {"id": f"{stage}-{name}-t{size}", "stage": stage, "family": family, "tokens": size, "seed": s,
             "expect": expect, "language": _checked_language(rng, fam, s), "script": _script(rng, fam),
             "iters": fam["iters"], **extra}
        c["id"] += f"-{sum(x['id'].startswith(c['id']) for x in cases)}"
        if fam.get("words") == (1, 3):
            c["settings"] = {"n_reference_texts": 6750}
        cases.append(c)

    for kind, reference in RELATIVES.items():
        for shape in RELATED_FAMILIES:
            for size in (1000, 2000):
                for _ in range(2):
                    add("related", f"{kind}, {shape}", shape, size, f"{kind}-{shape}", "complete",
                        reference=reference(rng))
    for shape in (*RELATED_FAMILIES, "syllabic_homophones", "logosyllabic_short"):
        for size in (1000, 2000):
            add("read", shape, shape, size, shape, "complete")
    for size, shape in ((1000, "syllabic_rich_short"), (2000, "syllabic")):
        for c in CONTROLS.values():
            add("controls", f"control_{c}", shape, size, c, "no_claims", control=c)
    for k, shape in enumerate(RELATED_FAMILIES):
        add("controls", "wrong_language", shape, (1000, 2000)[k % 2], f"unrelated-{shape}", "no_claims",
            reference={"unrelated": True})
    v1 = draw_related_languages_v1()
    return {
        "name": "related-languages-v2",
        "frozen_on": "2026-12-22",
        "purpose": v1["purpose"],
        "families": {**v1["families"], **{k: RARE_FAMILIES[k][0]["doc"] for k in
                                          ("syllabic_homophones", "logosyllabic_short")}},
        "defaults": v1["defaults"],
        "reference_note": v1["reference_note"],
        "stop_rule": None,
        "main_measure": "over the cases of stage 'related': wrong claims (claims that are not right, those of cases "
                        "with the wrong kind of spelling included) and cases that pass the rule 'complete'",
        "success": "fewer related cases get the wrong kind of spelling, at least 97% of the claims made through a "
                   "relative are right, more related cases pass, no fewer cases with the right language pass, and "
                   "no control claims a sign",
        "pass_rules": v1["pass_rules"],
        "reported": v1["reported"],
        "cases": cases,
    }


# Which readings through a relative can be trusted (related-languages-v3, frozen 2026-12-23, before 0.18).
# On related-languages-v2 five readings that were 90% to 100% right were refused by the reading test,
# which takes the reference for the cipher's own language. Such cases are rare (5 of 60), so there are
# more cases with a relative here. A test that accepts more must also be shown to refuse what it
# should: every shape has an unrelated language at both sizes, and there are more signs without language.
def draw_related_languages_v3(name: str = "related-languages-v3", first_seed: int = HELD_OUT_SEED_BASE + 15000) -> dict:
    rng = random.Random(f"frozen-{name}")
    seeds = iter(range(first_seed, first_seed + 1000))
    cases = []

    def add(stage: str, family: str, shape: str, size: int, name: str, expect: str, **extra) -> None:
        s, fam = next(seeds), RARE_FAMILIES[shape][0]
        c = {"id": f"{stage}-{name}-t{size}", "stage": stage, "family": family, "tokens": size, "seed": s,
             "expect": expect, "language": _checked_language(rng, fam, s), "script": _script(rng, fam),
             "iters": fam["iters"], **extra}
        c["id"] += f"-{sum(x['id'].startswith(c['id']) for x in cases)}"
        if fam.get("words") == (1, 3):
            c["settings"] = {"n_reference_texts": 6750}
        cases.append(c)

    for kind, reference in RELATIVES.items():
        for shape in RELATED_FAMILIES:
            for size in (1000, 2000):
                for _ in range(3):
                    add("related", f"{kind}, {shape}", shape, size, f"{kind}-{shape}", "complete",
                        reference=reference(rng))
    for shape in (*RELATED_FAMILIES, "syllabic_homophones", "logosyllabic_short"):
        for size in (1000, 2000):
            add("read", shape, shape, size, shape, "complete")
    for size, shape in ((1000, "syllabic_short"), (1000, "syllabic"), (2000, "syllabic_rich_short")):
        for c in CONTROLS.values():
            add("controls", f"control_{c}", shape, size, c, "no_claims", control=c)
    for shape in RELATED_FAMILIES:
        for size in (1000, 2000):
            add("controls", "wrong_language", shape, size, f"unrelated-{shape}", "no_claims",
                reference={"unrelated": True})
    v2 = draw_related_languages_v2()
    return {
        "name": name,
        "frozen_on": "2026-12-23",
        "purpose": "With the spelling withheld and only a related language known, does the verdict accept the "
                   "readings that are right and refuse those that are not; and do controls and unrelated "
                   "languages stay unread?",
        "families": v2["families"],
        "defaults": v2["defaults"],
        "reference_note": v2["reference_note"],
        "stop_rule": None,
        "main_measure": "over the cases of stage 'related': cases that pass the rule 'complete', and cases with at "
                        "least 80% of sound signs read right in which nothing is claimed",
        "success": "more related cases pass, fewer readings that are at least 80% right end without a claim, at "
                   "least 97% of the claims made through a relative are right, no fewer cases with the right "
                   "language pass, and no control claims a sign",
        "pass_rules": v2["pass_rules"],
        "reported": v2["reported"],
        "cases": cases,
    }


# Accepting a reading when either of the two reading tests does (related-languages-v4, frozen 2026-12-24,
# before 0.19). On related-languages-v3 the test of 0.18 made half as many wrong claims as the older one,
# but refused about as many right readings as it newly accepted. The cases are drawn as there.
def draw_related_languages_v4() -> dict:
    d = draw_related_languages_v3("related-languages-v4", HELD_OUT_SEED_BASE + 16000)
    d["frozen_on"] = "2026-12-24"
    d["success"] = ("compared with 0.18, more related cases pass, fewer readings that are at least 80% right end "
                    "without a claim, at least 97% of the claims made through a relative are right, no fewer cases "
                    "with the right language pass, and no control claims a sign")
    return d


# Readings in the wrong kind of spelling (mistaken-spelling-v1, frozen 2026-12-27, before 0.20). Half of the
# wrong claims on related-languages-v4 came from one syllabary that was read as a consonant-only script and
# passed every test. That happens in about one case in ninety, too rarely to measure, so in the stage
# 'withheld' the true kind of spelling is not among those the solver may choose from: every reading there is
# in the wrong kind, and none may be trusted. A test that refuses such readings might also refuse scripts that
# really have several signs for one sound, so there is a group of those, with a relative and with the right
# language. The other cases are drawn as in related-languages-v4.
ALL_SPELLINGS = ("alphabetic", "abjad", "syllabic_cv/drop", "syllabic_cv/echo")


def draw_mistaken_spelling_v1() -> dict:
    rng = random.Random("frozen-mistaken-spelling-v1")
    seeds = iter(range(HELD_OUT_SEED_BASE + 17000, HELD_OUT_SEED_BASE + 18000))
    cases = []

    def add(stage: str, family: str, shape: str, size: int, name: str, expect: str, homophones: bool = False,
            **extra) -> None:
        s, fam = next(seeds), RARE_FAMILIES[shape][0]
        c = {"id": f"{stage}-{name}-t{size}", "stage": stage, "family": family, "tokens": size, "seed": s,
             "expect": expect, "language": _checked_language(rng, fam, s), "script": _script(rng, fam),
             "iters": fam["iters"], **extra}
        c["id"] += f"-{sum(x['id'].startswith(c['id']) for x in cases)}"
        if homophones:
            c["script"]["p_homophone"] = round(rng.uniform(0.3, 0.6), 2)
        if fam.get("words") == (1, 3):
            c["settings"] = {"n_reference_texts": 6750}
        if stage == "withheld":
            kind = c["script"]["orthography"]
            c.setdefault("settings", {})["orthography_hypotheses"] = [h for h in ALL_SPELLINGS
                                                                      if h.partition("/")[0] != kind]
        cases.append(c)

    for kind, reference in RELATIVES.items():
        for shape in RELATED_FAMILIES:
            for size in (1000, 2000):
                for _ in range(2):
                    add("related", f"{kind}, {shape}", shape, size, f"{kind}-{shape}", "complete",
                        reference=reference(rng))
                for _ in range(2 if shape.startswith("syllabic") else 1):
                    add("withheld", f"{kind}, {shape}", shape, size, f"{kind}-{shape}", "no_claims",
                        reference=reference(rng))
    for shape in (*RELATED_FAMILIES, "syllabic_homophones", "logosyllabic_short"):
        for size in (1000, 2000):
            add("read", shape, shape, size, shape, "complete")
    for shape in RELATED_FAMILIES:
        for size in (1000, 2000):
            add("read", f"{shape}, interchangeable signs", shape, size, f"{shape}-interchangeable", "complete",
                homophones=True)
            add("related", f"distant, {shape}, interchangeable signs", shape, size,
                f"distant-{shape}-interchangeable", "complete", homophones=True, reference={"divergence": 0.5})
            if shape.startswith("syllabic"):
                add("withheld", f"right language, {shape}", shape, size, f"same-{shape}", "no_claims")
    for size, shape in ((1000, "syllabic_short"), (2000, "syllabic")):
        for c in CONTROLS.values():
            add("controls", f"control_{c}", shape, size, c, "no_claims", control=c)
    for k, shape in enumerate(RELATED_FAMILIES):
        add("controls", "wrong_language", shape, (1000, 2000)[k % 2], f"unrelated-{shape}", "no_claims",
            reference={"unrelated": True})
    v4 = draw_related_languages_v4()
    return {
        "name": "mistaken-spelling-v1",
        "frozen_on": "2026-12-27",
        "purpose": "Is a reading in the wrong kind of spelling refused, also when it passes every test of 0.19; and "
                   "are right readings still accepted, those of scripts with interchangeable signs included?",
        "families": {**v4["families"], "interchangeable signs": "30% to 60% of the units have two or three signs, "
                                                                "used without distinction"},
        "defaults": v4["defaults"],
        "reference_note": v4["reference_note"],
        "withheld_note": "stage 'withheld': the solver chooses among the kinds of spelling other than the true one "
                         "(case field settings.orthography_hypotheses); for a syllabary both syllabic ones are left out",
        "stop_rule": None,
        "main_measure": "signs claimed and cases with a claim in stage 'withheld'; beside it, cases of the stages "
                        "'read' and 'related' that pass the rule 'complete'",
        "success": "compared with 0.19, at most a quarter as many signs are claimed in stage 'withheld', at least 97% "
                   "of the claims made in stage 'related' are right, no more than one complete reading of the stages "
                   "'read' and 'related' is lost, and no control claims a sign",
        "pass_rules": v4["pass_rules"],
        "reported": v4["reported"],
        "cases": cases,
    }


# Reading again after a refusal (second-look-v1, frozen 2026-12-29, before 0.21). Since 0.20 a reading whose signs
# keep apart what its kind of spelling leaves out is refused, but the right kind was not looked for again. The
# solver takes a syllabary for a consonant-only script by itself in a few cases in a hundred, too rarely to
# measure, so in the stage 'refused' only the kinds that write single sounds are open to the first reading
# (first_look_hypotheses), as in the stage 'withheld' of mistaken-spelling-v1. The second one, if there is one,
# may use every kind. In the stage 'related' every kind is open from the start, as in ordinary use. The wrong
# languages are given the most opportunity to do harm: a first reading in the wrong kind and then a second one.
def draw_second_look_v1() -> dict:
    rng = random.Random("frozen-second-look-v1")
    seeds = iter(range(HELD_OUT_SEED_BASE + 18000, HELD_OUT_SEED_BASE + 19000))
    cases = []
    shapes = ("syllabic", "syllabic_short", "syllabic_rich_short")

    def add(stage: str, family: str, shape: str, size: int, name: str, expect: str, first: bool = False,
            **extra) -> None:
        s, fam = next(seeds), RARE_FAMILIES[shape][0]
        c = {"id": f"{stage}-{name}-t{size}", "stage": stage, "family": family, "tokens": size, "seed": s,
             "expect": expect, "language": _checked_language(rng, fam, s), "script": _script(rng, fam),
             "iters": fam["iters"], **extra}
        c["id"] += f"-{sum(x['id'].startswith(c['id']) for x in cases)}"
        if fam.get("words") == (1, 3):
            c["settings"] = {"n_reference_texts": 6750}
        if first:
            c.setdefault("settings", {})["first_look_hypotheses"] = ["alphabetic", "abjad"]
        cases.append(c)

    kinds = {**RELATIVES, "same": lambda rng: {}}
    for kind, reference in kinds.items():
        for shape in shapes:
            for size in (1000, 2000):
                for _ in range(2):
                    add("refused", f"{kind}, {shape}", shape, size, f"{kind}-{shape}", "complete", first=True,
                        reference=reference(rng))
                if kind != "same":
                    add("related", f"{kind}, {shape}", shape, size, f"{kind}-{shape}", "complete",
                        reference=reference(rng))
    for c in CONTROLS.values():
        add("controls", f"control_{c}", "syllabic_short", 1000, c, "no_claims", first=True, control=c)
    for shape in shapes:
        for size in (1000, 2000):
            add("controls", "wrong_language", shape, size, f"unrelated-{shape}", "no_claims", first=True,
                reference={"unrelated": True})
    v4 = draw_related_languages_v4()
    return {
        "name": "second-look-v1",
        "frozen_on": "2026-12-29",
        "purpose": "When a syllabary has been read as a script of single sounds and that reading is refused, does "
                   "reading it again in the other kinds of spelling lead to a complete and right reading; and do "
                   "wrong languages and signs without language stay unread?",
        "families": {**{k: v4["families"][k] for k in (*RELATIVES, *shapes)}, "same": "the right language"},
        "defaults": v4["defaults"],
        "reference_note": v4["reference_note"],
        "refused_note": "stage 'refused' and controls: only the alphabetic and the consonant-only spelling are open "
                        "to the first reading (case field settings.first_look_hypotheses). Before 0.21 there is no "
                        "second reading, so no case of the stage 'refused' can be complete. For the other stages the "
                        "result before 0.21 is the first reading's, which the output keeps",
        "stop_rule": None,
        "main_measure": "of the cases of stage 'refused' in which a second reading is made, those that pass the rule "
                        "'complete'",
        "success": "at least a third of the second readings in stage 'refused' are complete, at least 97% of the claims "
                   "made in the stages 'refused' and 'related' are right, and no control claims a sign",
        "pass_rules": v4["pass_rules"],
        "reported": v4["reported"],
        "cases": cases,
    }


DRAWERS = {"text-requirements-v1": draw_text_requirements_v1, "short-undivided-v1": draw_short_undivided_v1,
           "spelling-choice-v1": draw_spelling_choice_v1, "small-corpora-v1": draw_small_corpora_v1,
           "rare-signs-v1": draw_rare_signs_v1, "related-languages-v1": draw_related_languages_v1,
           "related-languages-v2": draw_related_languages_v2, "related-languages-v3": draw_related_languages_v3,
           "related-languages-v4": draw_related_languages_v4, "mistaken-spelling-v1": draw_mistaken_spelling_v1,
           "second-look-v1": draw_second_look_v1}

# ---------------------------------------------------------------------------
# running cases
# ---------------------------------------------------------------------------

LINGUISTIC = {"alphabetic", "abjad", "syllabic", "logosyllabic", "logographic"}


def _n_inscriptions(case: dict) -> int:
    """Inscriptions needed for about ``case['tokens']`` sign tokens, from a pilot sample."""
    from glyphognosis.synth.language import LanguageConfig
    from glyphognosis.synth.script import ScriptConfig, generate

    lang = dict(case["language"])
    lcfg = LanguageConfig(seed=case["seed"], **{k: (tuple(v) if isinstance(v, list) else v) for k, v in lang.items()})
    b = generate(lcfg, ScriptConfig(seed=case["seed"], **case["script"]), 300, stream="pilot")
    per = sum(len(i.sequence()) for i in b.corpus.inscriptions) / len(b.corpus.inscriptions)
    return max(8, int(round(case["tokens"] / per)))


def _tokens(corpus) -> int:
    return sum(sum(1 for t in i.sequence() if t is not None) for i in corpus.inscriptions)


def run_type_case(case: dict) -> dict:
    from glyphognosis.classify.features import features
    from glyphognosis.classify.model import ScriptTypeModel
    from glyphognosis.synth.language import LanguageConfig
    from glyphognosis.synth.script import ScriptConfig, control_corpus, generate

    row = {k: case[k] for k in ("id", "stage", "family", "tokens", "seed", "expect")}
    try:
        if case.get("control"):
            pilot = control_corpus(case["control"], 200, case["n_signs"], seed=case["seed"] + 1,
                                   length=tuple(case["length"]))
            per = sum(len(i.sequence()) for i in pilot.inscriptions) / len(pilot.inscriptions)
            corpus = control_corpus(case["control"], max(4, int(round(case["tokens"] / per))), case["n_signs"],
                                    seed=case["seed"], length=tuple(case["length"]))
            truth = "non_linguistic"
        else:
            n = _n_inscriptions(case)
            lang = case["language"]
            lcfg = LanguageConfig(seed=case["seed"], **{k: (tuple(v) if isinstance(v, list) else v)
                                                         for k, v in lang.items()})
            corpus = generate(lcfg, ScriptConfig(seed=case["seed"], **case["script"]), n).corpus
            truth = FAMILIES[case["family"]]["label"]
        out = ScriptTypeModel.load().classify(features(corpus))
        dec = out["decision"]
        row.update(actual_tokens=_tokens(corpus), n_signs=len(corpus.sign_ids()), truth=truth, decision=dec,
                   best=out["best"], p_true=out["probabilities"].get(truth),
                   language_detected=dec in LINGUISTIC)
        row["passed"] = (dec == truth) if truth != "non_linguistic" else dec not in LINGUISTIC
    except Exception as e:
        row.update(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-2000:], passed=False)
    return row


def run_read_case(args: tuple[dict, dict, str]) -> dict:
    case, defaults, out = args
    from glyphognosis.experiments.runner import ExperimentConfig, run_experiment

    row = {k: case[k] for k in ("id", "stage", "family", "tokens", "seed", "expect")}
    try:
        n = _n_inscriptions(case)
        d = dict(defaults, **case.get("settings", {}))
        cfg = ExperimentConfig(name=case["id"], seed=case["seed"], n_inscriptions=n, iters=case["iters"],
                               language=dict(case["language"]), script=dict(case["script"]),
                               reference=dict(case.get("reference", {})), control=case.get("control"), **d)
        run_dir = Path(out) / "runs" / case["id"]
        r = run_experiment(cfg, run_dir)
        m, s = r["metrics"], r["solver"]
        rd = m.get("readings", {})
        sol = json.loads((run_dir / "results" / "solver_output.json").read_text())
        n_claimed = len(sol["hypotheses"][0]["sign_values"]) - len(sol["underdetermined_signs"])
        inf = s.get("orthography_inference") or {}
        tokens = sum(sol["dev_sign_counts"].values()) + sum(sol["val_sign_counts"].values())
        from glyphognosis.corpus.io import load_corpus  # benchmark side: counts the untouched test split too
        total = _tokens(load_corpus(run_dir / "evaluator" / "test.json")) + tokens
        row.update(
            n_inscriptions=n, dev_val_tokens=tokens, actual_tokens=total,
            n_signs=r["data"]["n_signs"], n_sound_signs=r["data"]["n_phonetic_signs"],
            verdict=s["verdict"], reason=s["verdict_reason"], chosen=inf.get("chosen_hypothesis"),
            true_spelling=rd.get("true_spelling"), solver_spelling=rd.get("solver_spelling"),
            reading_accuracy=rd.get("all_signs", {}).get("type_accuracy") if rd.get("applicable") else None,
            reading_token_accuracy=rd.get("all_signs", {}).get("token_accuracy") if rd.get("applicable") else None,
            claimed=n_claimed,
            claimed_accuracy=rd.get("claimed_signs", {}).get("type_accuracy") if rd.get("applicable") else None,
            p_null=s["null"].get("p_value"), p_decoy=s["decoys"].get("p_value"),
            minutes=r["elapsed_seconds"] / 60)
        ws = m.get("word_signs")  # since 0.11 (reported only; the frozen pass rule is unchanged)
        if m.get("by_count"):  # since 0.15 (reported; the main measure of rare-signs-v1)
            row["by_count"] = m["by_count"]
        if sol.get("second_look"):  # since 0.21
            row["second_look"] = {k: v for k, v in sol["second_look"].items() if k != "sign_values"}
        if ws is not None:
            row.update(word_signs=ws, word_signs_claimed_with_sound=ws["word_signs_claimed_with_sound"],
                       sound_signs_claimed_as_word_sign=ws["sound_signs_claimed_as_word_sign"])
    except Exception as e:  # a crash is a failure and is reported like one
        row.update(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-2000:],
                   verdict="error", claimed=0)
    row["passed"] = judge(case["expect"], row)
    if case["expect"] == "complete":
        row["passed_read"] = judge("read", row)  # the rule of the earlier sets, reported only
    return row


def _load_rows(out: Path) -> dict[str, dict]:
    p = out / "rows.jsonl"
    rows = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    return rows


def run(spec: dict, out: Path, workers: int, stages: list[str]) -> None:
    done = _load_rows(out)
    log = (out / "rows.jsonl").open("a")

    def record(row: dict) -> None:
        done[row["id"]] = row
        log.write(json.dumps(row, default=float) + "\n")
        log.flush()

    cases = [c for c in spec["cases"] if c["stage"] in stages]
    with ProcessPoolExecutor(workers) as ex:
        # type stage: no stopping rule, every case is cheap
        type_cases = [c for c in cases if c["stage"] == "type" and c["id"] not in done]
        for row in ex.map(run_type_case, type_cases, chunksize=4):
            record(row)
        # reading stages: ascending sizes per (stage, family) with the frozen stopping rule
        groups: dict[tuple[str, str], dict[int, list[dict]]] = {}
        for c in cases:
            if c["stage"] in ("read", "related", "refused", "withheld", "controls"):
                key = (c["stage"], c["family"])
                groups.setdefault(key, {}).setdefault(c["tokens"], []).append(c)
        sizes = {k: sorted(v) for k, v in groups.items()}
        streak = {k: 0 for k in groups}
        pos = {k: 0 for k in groups}
        pending: dict = {}

        def advance(k) -> None:
            """Submit the next size of group k, skipping sizes already done; apply the stop rule."""
            while pos[k] < len(sizes[k]):
                if spec.get("stop_rule") and k[0] != "controls" and streak[k] >= 2:
                    for size in sizes[k][pos[k]:]:
                        for c in groups[k][size]:
                            if c["id"] not in done:
                                record({k2: c[k2] for k2 in ("id", "stage", "family", "tokens", "seed", "expect")}
                                       | {"not_run": "passed below", "passed": True})
                    pos[k] = len(sizes[k])
                    return
                size = sizes[k][pos[k]]
                todo = [c for c in groups[k][size] if c["id"] not in done]
                if todo:
                    for c in todo:
                        pending[ex.submit(run_read_case, (c, spec["defaults"], str(out)))] = (k, size)
                    return
                ok = all(done[c["id"]]["passed"] for c in groups[k][size])
                streak[k] = streak[k] + 1 if ok else 0
                pos[k] += 1

        # longest families first for better packing
        for k in sorted(groups, key=lambda k: (k[0] == "controls",
                                                -{**FAMILIES, **SHORT_FAMILIES}.get(k[1], {"iters": 150000})["iters"])):
            advance(k)
        while pending:
            fin, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            touched = set()
            for f in fin:
                k, size = pending.pop(f)
                record(f.result())
                touched.add(k)
            for k in touched:
                size = sizes[k][pos[k]] if pos[k] < len(sizes[k]) else None
                if size is not None and all(c["id"] in done for c in groups[k][size]):
                    advance(k)
    log.close()


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def _f(x, nd=2):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def threshold(rows: list[dict]) -> int | None:
    """Smallest size from which every seed passes at that size and every larger size."""
    sizes = sorted({r["tokens"] for r in rows})
    best = None
    for size in reversed(sizes):
        if all(r["passed"] for r in rows if r["tokens"] == size):
            best = size
        else:
            break
    return best


def report(spec: dict, out: Path) -> str:
    rows = list(_load_rows(out).values())
    by = lambda st: [r for r in rows if r["stage"] == st]
    lines: list[str] = []
    reg = load_registry().get(spec["name"], {})
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        commit = "unknown"
    n_run = sum(1 for r in rows if not r.get("not_run"))
    lines += [f"Set `{spec['name']}` ({reg.get('sha256', '')[:12]}), code {commit}: {n_run} cases run, "
              f"{sum(1 for r in rows if r.get('not_run'))} not run under the stopping rule, "
              f"{sum(1 for r in rows if r.get('error'))} crashed.", ""]
    # stage 1
    t = by("type")
    if t:
        fams = list(dict.fromkeys(r["family"] for r in t))
        sizes = sorted({r["tokens"] for r in t})
        lines += ["### Script type from the signs alone (10 corpora per cell)", "",
                  "Cell: corpora whose family was named correctly (for controls: not taken for language). "
                  "In brackets: corpora taken for some language.", "",
                  "| family | signs (median) | " + " | ".join(f"{s:,} tokens" for s in sizes) + " | needs |",
                  "|---|---|" + "---|" * len(sizes) + "---|"]
        for fam in fams:
            fr = [r for r in t if r["family"] == fam]
            cells = []
            for s in sizes:
                g = [r for r in fr if r["tokens"] == s]
                cells.append(f"{sum(r['passed'] for r in g)}/{len(g)} ({sum(bool(r.get('language_detected')) for r in g)})")
            ns = statistics.median(r.get("n_signs", 0) for r in fr if r["tokens"] == sizes[-1])
            th = _threshold_frac(fr, 0.9)
            lines.append(f"| {fam} | {int(ns)} | " + " | ".join(cells) + f" | {th} |")
        lines += ["", "*needs*: smallest size from which at least 9 of 10 corpora are named correctly at that "
                      "size and every larger one.", ""]
    for st, title in (("read", "Reading with the right language, spelling withheld"),
                      ("related", "Reading with a related language, spelling withheld" if spec["name"].startswith(("related-languages", "mistaken-spelling", "second-look"))
                       else f"Reading with a close relative (divergence {RELATED_DIVERGENCE}), spelling withheld"),
                      ("refused", "Reading again after a first reading in the wrong kind of spelling")):
        rr = by(st)
        if not rr:
            continue
        sizes = sorted({r["tokens"] for r in rr})
        lines += [f"### {title}", "",
                  f"Cell: seeds passing the *{rr[0]['expect']}* rule; then median share of sound signs read right, and "
                  "claimed signs (share right). '-' = not run, every seed passed at two smaller sizes.", "",
                  "| family | " + " | ".join(f"{s:,}" for s in sizes) + " | needs |",
                  "|---|" + "---|" * len(sizes) + "---|"]
        for fam in dict.fromkeys(r["family"] for r in rr):
            fr = [r for r in rr if r["family"] == fam]
            cells = []
            for s in sizes:
                g = [r for r in fr if r["tokens"] == s]
                if g and all(r.get("not_run") for r in g):
                    cells.append("-")
                    continue
                acc = [r["reading_accuracy"] for r in g if r.get("reading_accuracy") is not None]
                cl = sum(r.get("claimed", 0) for r in g)
                ca = [(r["claimed_accuracy"], r["claimed"]) for r in g if r.get("claimed") and r.get("claimed_accuracy") is not None]
                car = sum(a * n for a, n in ca) / sum(n for _, n in ca) if ca else None
                cells.append(f"{sum(r['passed'] for r in g)}/{len(g)}; {_f(statistics.median(acc)) if acc else 'n/a'}; "
                             f"{cl} ({_f(car)})")
            th = threshold(fr)
            lines.append(f"| {fam} | " + " | ".join(cells) + f" | {f'{th:,}' if th else 'not reached'} |")
        lines += ["", "*needs*: smallest size from which every seed passes at that size and every larger one.", ""]
    cr = [r for r in rows if r["expect"] == "complete" and not r.get("not_run")]
    if cr:
        lines += ["### Verdicts (reading cases run)", "",
                  "*complete*: the pass rule of this set; *read*: the rule of the earlier sets, which also accepts a "
                  "partial verdict without claims.", "",
                  "| family | runs | complete | read | consistent | partial | inconclusive | claimed signs (right) |",
                  "|---|---|---|---|---|---|---|---|"]
        for fam in dict.fromkeys(r["family"] for r in cr):
            g = [r for r in cr if r["family"] == fam]
            n = lambda v: sum(r["verdict"] == v for r in g)
            right = sum(round(r["claimed_accuracy"] * r["claimed"]) for r in g
                        if r.get("claimed") and r.get("claimed_accuracy") is not None)
            lines.append(f"| {fam} | {len(g)} | {sum(r['passed'] for r in g)} | {sum(r['passed_read'] for r in g)} | "
                         f"{n('consistent')} | {n('partial')} | {n('inconclusive')} | "
                         f"{sum(r.get('claimed', 0) for r in g)} ({right}) |")
        lines.append("")
    bc = [r for r in rows if r.get("by_count")]
    if bc:
        lines += ["### Sound signs by how often they are seen", "",
                  "Tokens in dev and val; signs of all runs together. Cell: signs read right / signs; in brackets, "
                  "claimed signs that are right / claimed signs.", ""]
        bins = list(bc[0]["by_count"])
        lines += ["| stage | family | " + " | ".join(f"{b} tokens" for b in bins) + " |", "|---|---|" + "---|" * len(bins)]
        for st in ("read", "related"):
            sr = [r for r in bc if r["stage"] == st]
            for fam in [*dict.fromkeys(r["family"] for r in sr), *(["**all**"] if sr else [])]:
                g = [r["by_count"] for r in sr if fam in (r["family"], "**all**")]
                cells = []
                for b in bins:
                    n, ok, cl, cok = (sum(x[b][k] for x in g) for k in ("signs", "right", "claimed", "claimed_right"))
                    cells.append(f"{ok}/{n}" + (f" = {ok / n:.0%}" if n else "") + f" ({cok}/{cl})")
                lines.append(f"| {st} | {fam} | " + " | ".join(cells) + " |")
        lines.append("")
    kr = [r for r in rows if r["stage"] in ("read", "related") and not r.get("not_run") and r.get("true_spelling")]
    if kr and spec.get("reported", {}).get("kind"):
        kind = lambda h: "none" if h in (None, "none") else KIND_OF.get(h.partition("/")[0], h)
        lines += ["### Kind of spelling chosen (reported; not part of the pass rule)", "",
                  "Reading cases run, by true kind of spelling and kind chosen.", "",
                  "| family | runs | right kind | wrong kind | none of these | wrong kinds chosen |",
                  "|---|---|---|---|---|---|"]
        for fam in dict.fromkeys(r["family"] for r in kr):
            g = [(kind(r["true_spelling"]), kind(r.get("chosen"))) for r in kr if r["family"] == fam]
            wrong = [c for t, c in g if c not in ("none", t)]
            lines.append(f"| {fam} | {len(g)} | {sum(c == t for t, c in g)} | {len(wrong)} | "
                         f"{sum(c == 'none' for _, c in g)} | {', '.join(sorted(set(wrong))) or '-'} |")
        lines.append("")
    ws_rows = [r for r in rows if r["stage"] in ("read", "related") and r.get("word_signs")]
    if ws_rows:
        lines += ["### Word-signs (reported since 0.11; not part of the frozen pass rule)", "",
                  "Summed over the runs of each family. *read as word-sign*: true word-signs given the "
                  "value word-sign; *false sound claims*: true word-signs given a sound value and claimed "
                  "(a wrong claim that the reading accuracy, over sound signs only, does not count); "
                  "*sound signs taken for word-signs*: true sound signs given the value word-sign (claimed).", "",
                  "| stage | family | runs | true word-signs | read as word-sign | claimed as word-sign | "
                  "false sound claims | sound signs taken for word-signs (claimed) |",
                  "|---|---|---|---|---|---|---|---|"]
        for st in ("read", "related"):
            for fam in dict.fromkeys(r["family"] for r in ws_rows if r["stage"] == st):
                g = [r["word_signs"] for r in ws_rows if r["stage"] == st and r["family"] == fam]
                t = lambda k: sum(x[k] for x in g)
                lines.append(f"| {st} | {fam} | {len(g)} | {t('true_word_signs')} | {t('word_signs_read_as_word_sign')} | "
                             f"{t('word_signs_claimed_as_word_sign')} | {t('word_signs_claimed_with_sound')} | "
                             f"{t('sound_signs_read_as_word_sign')} ({t('sound_signs_claimed_as_word_sign')}) |")
        lines.append("")
    w = by("withheld")
    if w:
        lines += ["### True kind of spelling withheld (every reading is wrong: must claim nothing)", "",
                  "| family | runs | passed | consistent | partial | inconclusive | cases with a claim | signs claimed |",
                  "|---|---|---|---|---|---|---|---|"]
        for fam in dict.fromkeys(r["family"] for r in w):
            g = [r for r in w if r["family"] == fam]
            n = lambda v: sum(r["verdict"] == v for r in g)
            lines.append(f"| {fam} | {len(g)} | {sum(r['passed'] for r in g)} | {n('consistent')} | {n('partial')} | "
                         f"{n('inconclusive')} | {sum(r['claimed'] > 0 for r in g)} | {sum(r['claimed'] for r in g)} |")
        lines.append("")
    looks = [r for r in rows if r.get("second_look")]
    if looks:
        lines += ["### Second readings", "", "| case | first reading | second reading | verdict | signs read right | "
                  "claimed (right) | complete |", "|---|---|---|---|---|---|---|"]
        for r in looks:
            k = r["second_look"]
            lines.append(f"| {r['id']} | {k['refused']} | {k['read_as']} | {k['verdict']} | "
                         f"{_f(r.get('reading_accuracy')) if k['trusted'] else 'not trusted'} | {r['claimed']} "
                         f"({_f(r.get('claimed_accuracy'))}) | {'yes' if r['expect'] == 'complete' and r['passed'] else 'no'} |")
        lines.append("")
    c = by("controls")
    if c:
        lines += ["### Controls (must claim nothing)", "", "| case | tokens | signs | verdict | signs claimed | passed |",
                  "|---|---|---|---|---|---|"]
        for r in sorted(c, key=lambda r: (r["family"], r["tokens"])):
            lines.append(f"| {r['family']} | {r['tokens']:,} | {r.get('n_signs', 'n/a')} | {r.get('verdict')} | "
                         f"{r.get('claimed')} | {'yes' if r['passed'] else '**no**'} |")
        lines.append("")
    errs = [r for r in rows if r.get("error")]
    if errs:
        lines += ["### Crashes (counted as failures)", ""] + [f"- {r['id']}: {r['error']}" for r in errs] + [""]
    return "\n".join(lines)


def _threshold_frac(rows: list[dict], frac: float) -> str:
    sizes = sorted({r["tokens"] for r in rows})
    best = None
    for size in reversed(sizes):
        g = [r for r in rows if r["tokens"] == size]
        if sum(r["passed"] for r in g) >= frac * len(g):
            best = size
        else:
            break
    return f"{best:,}" if best else "not reached"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("draw")
    a1.add_argument("name")
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("name")
        p.add_argument("out")
        if name == "run":
            p.add_argument("--workers", type=int, default=4)
            p.add_argument("--stages", nargs="*", default=["type", "read", "related", "refused", "withheld", "controls"])
    a = ap.parse_args()
    path = HERE / f"{a.name}.json"
    if a.cmd == "draw":
        if path.exists():
            raise SystemExit(f"{path} exists: frozen sets are never redrawn; draw a new name")
        path.write_text(json.dumps(DRAWERS[a.name](), indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {path} ({len(DRAWERS[a.name]()['cases'])} cases)")
        return
    reg = load_registry()
    if a.name not in reg:
        raise SystemExit(f"{a.name} is not registered: register (and commit) it before running")
    if sha256(path) != reg[a.name]["sha256"]:
        raise SystemExit(f"{path} does not match its registered hash: frozen sets cannot be edited")
    spec = json.loads(path.read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        run(spec, out, a.workers, a.stages)
    md = report(spec, out)
    (out / "result.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
