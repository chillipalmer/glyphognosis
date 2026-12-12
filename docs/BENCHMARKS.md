# Benchmark log

All cases are fully blind synthetic experiments: a fresh artificial language,
random neutral sign IDs, metadata stripped, grouped dev/val/test splits, the
test split untouched, and ground truth read only by the evaluator.

Settings (version 0.4.0): reference text of 3000 independently sampled
texts, trigram unit model, 6 annealing restarts, 19 null runs on edge-aware
first-order surrogates, 19 decoy languages (so the smallest attainable p for
either test is 0.05), alpha 0.05, margin threshold 3 nats on held-out data.
Script type and spelling convention are given (blind level 1), except in the
0.5.0 sections at the end.

**Read every accuracy below as an upper bound for real corpora.** Unless a
section says otherwise the solver is given a large sample of exactly the right
language and the right script type.

## How a verdict is reached

1. **Structure test (null):** does the reading fit held-out text better than
   the same solver does on scrambled copies of the cipher that keep its
   pair-level and edge patterns? Rejects non-linguistic sign systems.
2. **Language test (decoys):** does the candidate language fit better than 19
   decoy languages that share its sounds, three-sound patterns, word
   frequencies and word order, but whose words are all invented? Rejects
   unrelated languages.
3. **Reading test:** does the reading predict held-out text at least as well
   as a model of the signs alone? If it is clearly worse, the language may be
   related but no sign value is claimed (verdict *partial*).
4. **Search and margins:** at least two restarts must agree on the best
   reading; each sign is claimed only if its value beats every alternative by
   3 nats on held-out text.

## Summary

| Situation | Runs | Verdicts | Sign claims |
|---|---|---|---|
| Right language, sizes 10 to 320, four script types | 72 | 55 consistent, all at least 91% right | |
| Same or close relative (d 0 to 0.3) | 18 | 16 consistent (all 100% right), 2 partial | |
| Distant relatives (d 0.5 to 1.0) | 18 | 1 consistent (94% right), 14 partial, 3 inconclusive | 25 signs claimed in 2 runs, all right |
| Unrelated language | 6 | 0 positive | none |
| Non-linguistic controls | 27 | 0 positive | none |
| **All 141 sweep runs** | | no "consistent" verdict below 91% | 99.7% of claimed signs correct in the distance sweep |

Version 0.5.0 adds script-type detection (sections at the end): from signs
alone, 94% right on new synthetic languages in the training ranges (98% when
it answers; it declines 13% of the time) and 86% on deliberately shifted
settings; with a candidate language, the spelling convention was chosen
correctly in 19 of 20 blind runs and never wrongly with confidence.

## Corpus-size sweep

```bash
python benchmarks/sweep.py out/size --grid size
```

Verdict counts are consistent/partial/inconclusive. "Determined-sign acc"
pools the signs each run itself claimed. "Advantage" is how much better the
reading predicts held-out text than a model of the signs alone (nats per
event), reported but used only for the reading test.

#### alphabetic

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 10 | 175 | 1.00 (0.94-1.00) | 1.00 | 0.29 | 3/0/0 | 1.00 (34 signs) | 0.68 |
| 20 | 320 | 1.00 (1.00-1.00) | 1.00 | 0.35 | 3/0/0 | 1.00 (35 signs) | 0.40 |
| 40 | 593 | 1.00 (1.00-1.00) | 1.00 | 0.41 | 3/0/0 | 1.00 (48 signs) | 0.41 |
| 80 | 1207 | 1.00 (1.00-1.00) | 1.00 | 0.53 | 3/0/0 | 1.00 (51 signs) | 0.25 |
| 160 | 2395 | 1.00 (1.00-1.00) | 1.00 | 0.65 | 3/0/0 | 1.00 (51 signs) | 0.19 |
| 320 | 4946 | 1.00 (1.00-1.00) | 1.00 | 0.76 | 3/0/0 | 1.00 (51 signs) | 0.10 |

Smallest size where every seed passed the evidence tests: 10. Smallest size where every seed reached at least 95% sign accuracy: 20.

#### alphabetic_no_dividers

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 10 | 175 | 1.00 (0.94-1.00) | 1.00 | 0.29 | 2/0/1 | 1.00 (19 signs) | 0.72 |
| 20 | 320 | 1.00 (1.00-1.00) | 1.00 | 0.35 | 3/0/0 | 1.00 (35 signs) | 0.35 |
| 40 | 593 | 1.00 (1.00-1.00) | 1.00 | 0.41 | 3/0/0 | 1.00 (48 signs) | 0.44 |
| 80 | 1207 | 1.00 (1.00-1.00) | 1.00 | 0.53 | 3/0/0 | 1.00 (50 signs) | 0.27 |
| 160 | 2395 | 1.00 (1.00-1.00) | 1.00 | 0.65 | 3/0/0 | 1.00 (51 signs) | 0.20 |
| 320 | 4946 | 1.00 (1.00-1.00) | 1.00 | 0.76 | 3/0/0 | 1.00 (51 signs) | 0.14 |

Smallest size where every seed passed the evidence tests: 20. Smallest size where every seed reached at least 95% sign accuracy: 20.

#### abjad

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 10 | 91 | 1.00 (0.91-1.00) | 1.00 | 0.25 | 3/0/0 | 1.00 (21 signs) | 0.60 |
| 20 | 158 | 1.00 (1.00-1.00) | 1.00 | 0.33 | 3/0/0 | 1.00 (26 signs) | 0.37 |
| 40 | 300 | 1.00 (1.00-1.00) | 1.00 | 0.33 | 3/0/0 | 1.00 (35 signs) | 0.37 |
| 80 | 597 | 1.00 (1.00-1.00) | 1.00 | 0.67 | 3/0/0 | 1.00 (36 signs) | 0.47 |
| 160 | 1224 | 1.00 (1.00-1.00) | 1.00 | 0.69 | 3/0/0 | 1.00 (36 signs) | 0.19 |
| 320 | 2385 | 1.00 (1.00-1.00) | 1.00 | 0.69 | 3/0/0 | 1.00 (37 signs) | 0.18 |

Smallest size where every seed passed the evidence tests: 10. Smallest size where every seed reached at least 95% sign accuracy: 20.

#### syllabic_cv

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 10 | 84 | 0.18 (0.14-0.60) | 0.39 | 0.11 | 0/0/3 | n/a (0 signs) | -0.46 |
| 20 | 162 | 0.81 (0.41-0.85) | 0.90 | 0.06 | 0/2/1 | 1.00 (6 signs) | -0.42 |
| 40 | 303 | 0.91 (0.71-1.00) | 0.99 | 0.08 | 0/3/0 | 0.95 (62 signs) | 0.38 |
| 80 | 607 | 0.88 (0.83-0.96) | 0.92 | 0.13 | 0/3/0 | 0.93 (101 signs) | 0.47 |
| 160 | 1182 | 0.94 (0.91-0.98) | 0.99 | 0.15 | 1/2/0 | 0.98 (140 signs) | 0.43 |
| 320 | 2426 | 1.00 (0.97-1.00) | 1.00 | 0.17 | 1/2/0 | 0.99 (161 signs) | 0.33 |

Smallest size where every seed passed the evidence tests: 40. Smallest size where every seed reached at least 95% sign accuracy: 320.

#### Margin calibration (all sizes and seeds pooled, all verdicts)

Sign accuracy per margin bin. *held-out* margins are measured on val (the default); *fitted* margins on the dev data the key was fitted to.

| condition | margins on | [0, 1) nats | [1, 3) nats | [3, 10) nats | [10, 30) nats | [30, inf) nats |
|---|---|---|---|---|---|---|
| alphabetic | held-out | 1.00 (n=13) | 1.00 (n=7) | 1.00 (n=22) | 1.00 (n=50) | 1.00 (n=198) |
| alphabetic | fitted | 0.00 (n=1) | 1.00 (n=2) | 1.00 (n=9) | 1.00 (n=22) | 1.00 (n=271) |
| alphabetic_no_dividers | held-out | 1.00 (n=14) | 1.00 (n=8) | 1.00 (n=31) | 1.00 (n=52) | 1.00 (n=181) |
| alphabetic_no_dividers | fitted | 1.00 (n=1) | 0.75 (n=4) | 1.00 (n=9) | 1.00 (n=32) | 1.00 (n=259) |
| abjad | held-out | 1.00 (n=15) | 1.00 (n=4) | 1.00 (n=28) | 1.00 (n=42) | 1.00 (n=121) |
| abjad | fitted | 0.50 (n=2) | 1.00 (n=3) | 1.00 (n=7) | 1.00 (n=26) | 1.00 (n=183) |
| syllabic_cv | held-out | 0.77 (n=124) | 0.96 (n=28) | 0.96 (n=94) | 0.94 (n=157) | 0.98 (n=243) |
| syllabic_cv | fitted | 0.32 (n=41) | 0.42 (n=60) | 0.65 (n=138) | 0.84 (n=208) | 0.97 (n=475) |

- **Alphabetic and consonant-only scripts** reach 95% sign accuracy for every
  seed from 20 short inscriptions (160 to 320 sign tokens) and pass all tests
  from 10 to 20 inscriptions.
- **The CV syllabary needs about ten times more**: 95% for every seed from 320
  inscriptions (about 2,400 tokens). Several syllabic runs stay *partial*
  because only one restart reached the best reading.
- **Held-out margins are calibrated**: signs with a held-out margin of at
  least 1 nat were right 94% to 100% of the time in every script type.

## Non-linguistic controls

```bash
python benchmarks/sweep.py out/controls --grid controls
```

#### control_iid_powerlaw

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 20 | 151 | n/a | n/a | n/a | 0/0/3 | n/a (0 signs) | -1.43 |
| 80 | 530 | n/a | n/a | n/a | 0/0/3 | n/a (0 signs) | -1.37 |
| 320 | 2313 | n/a | n/a | n/a | 0/0/3 | n/a (0 signs) | -1.53 |

Positive verdicts: 0 of 9 runs.

#### control_chain_random

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 20 | 142 | n/a | n/a | n/a | 0/0/3 | n/a (0 signs) | -1.53 |
| 80 | 545 | n/a | n/a | n/a | 0/0/3 | n/a (0 signs) | -1.66 |
| 320 | 2284 | n/a | n/a | n/a | 0/0/3 | n/a (0 signs) | -1.79 |

Positive verdicts: 0 of 9 runs.

#### control_slots

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 20 | 47 | n/a | n/a | n/a | 0/0/3 | n/a (0 signs) | -1.24 |
| 80 | 193 | n/a | n/a | n/a | 0/0/3 | n/a (0 signs) | -1.33 |
| 320 | 776 | n/a | n/a | n/a | 0/0/3 | n/a (0 signs) | -1.17 |

Positive verdicts: 0 of 9 runs.


## Distance to the reference language

```bash
python benchmarks/sweep.py out/distance --grid distance
```

The cipher is written in one synthetic language; the solver gets text in a
*descendant*. Distance d sets regular sound changes (each phoneme shifts with
probability 0.4 d), word replacement (share 0.5 d), ending replacement (0.5 d)
and frequency drift. "Unrelated" is an independently generated language. A
sign counts as right if its value is the regular counterpart of the true sound
in the reference language.

#### alphabetic_d0.0

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 1.00 (1.00-1.00) | 1.00 | 0.47 | 3/0/0 | 1.00 (48 signs) | 0.40 |
| 160 | 2395 | 1.00 (1.00-1.00) | 1.00 | 0.53 | 3/0/0 | 1.00 (51 signs) | 0.19 |

Smallest size where every seed passed the evidence tests: 40. Smallest size where every seed reached at least 95% sign accuracy: 40.

#### alphabetic_d0.15

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 1.00 (1.00-1.00) | 1.00 | 0.35 | 3/0/0 | 1.00 (47 signs) | 0.21 |
| 160 | 2395 | 1.00 (1.00-1.00) | 1.00 | 0.29 | 3/0/0 | 1.00 (51 signs) | 0.06 |

Smallest size where every seed passed the evidence tests: 40. Smallest size where every seed reached at least 95% sign accuracy: 40.

#### alphabetic_d0.3

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 1.00 (0.94-1.00) | 1.00 | 0.29 | 2/1/0 | 0.98 (47 signs) | 0.21 |
| 160 | 2395 | 1.00 (0.94-1.00) | 1.00 | 0.47 | 2/1/0 | 1.00 (34 signs) | -0.05 |

Smallest size where every seed passed the evidence tests: 40. Smallest size where every seed reached at least 95% sign accuracy: not reached.

#### alphabetic_d0.5

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 0.82 (0.76-0.94) | 0.95 | 0.24 | 1/2/0 | 1.00 (25 signs) | -0.33 |
| 160 | 2395 | 0.94 (0.76-1.00) | 0.97 | 0.12 | 0/3/0 | n/a (0 signs) | -0.47 |

Smallest size where every seed passed the evidence tests: 40. Smallest size where every seed reached at least 95% sign accuracy: not reached.

#### alphabetic_d0.75

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 0.94 (0.71-0.94) | 0.98 | 0.24 | 0/2/1 | n/a (0 signs) | -0.39 |
| 160 | 2395 | 0.88 (0.82-0.94) | 0.96 | 0.29 | 0/3/0 | n/a (0 signs) | -0.60 |

Smallest size where every seed passed the evidence tests: 160. Smallest size where every seed reached at least 95% sign accuracy: not reached.

#### alphabetic_d1.0

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 0.24 (0.18-0.29) | 0.24 | 0.18 | 0/2/1 | n/a (0 signs) | -0.73 |
| 160 | 2395 | 0.24 (0.24-0.65) | 0.36 | 0.18 | 0/2/1 | n/a (0 signs) | -0.86 |

Smallest size where every seed passed the evidence tests: not reached. Smallest size where every seed reached at least 95% sign accuracy: not reached.

#### alphabetic_unrelated

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 0.12 (0.00-0.18) | 0.21 | 0.06 | 0/0/3 | n/a (0 signs) | -0.74 |
| 160 | 2395 | 0.18 (0.00-0.29) | 0.21 | 0.00 | 0/0/3 | n/a (0 signs) | -0.97 |

Smallest size where every seed passed the evidence tests: not reached. Smallest size where every seed reached at least 95% sign accuracy: not reached.

#### Margin calibration (all sizes and seeds pooled, all verdicts)

Sign accuracy per margin bin. *held-out* margins are measured on val (the default); *fitted* margins on the dev data the key was fitted to.

| condition | margins on | [0, 1) nats | [1, 3) nats | [3, 10) nats | [10, 30) nats | [30, inf) nats |
|---|---|---|---|---|---|---|
| alphabetic_d0.0 | held-out | 1.00 (n=1) | n/a | 1.00 (n=3) | 1.00 (n=14) | 1.00 (n=82) |
| alphabetic_d0.0 | fitted | n/a | n/a | n/a | 1.00 (n=3) | 1.00 (n=99) |
| alphabetic_d0.15 | held-out | 1.00 (n=3) | n/a | 1.00 (n=4) | 1.00 (n=19) | 0.95 (n=75) |
| alphabetic_d0.15 | fitted | n/a | n/a | n/a | 1.00 (n=6) | 0.96 (n=96) |
| alphabetic_d0.3 | held-out | 0.50 (n=2) | n/a | 0.57 (n=7) | 0.75 (n=20) | 0.87 (n=71) |
| alphabetic_d0.3 | fitted | n/a | 1.00 (n=1) | 1.00 (n=1) | 0.33 (n=3) | 0.84 (n=97) |
| alphabetic_d0.5 | held-out | 1.00 (n=1) | 0.43 (n=7) | 0.78 (n=9) | 0.60 (n=20) | 0.70 (n=54) |
| alphabetic_d0.5 | fitted | 0.00 (n=1) | 0.00 (n=2) | 0.20 (n=5) | 0.50 (n=12) | 0.68 (n=82) |
| alphabetic_d0.75 | held-out | 0.00 (n=1) | 0.50 (n=2) | 0.50 (n=10) | 0.69 (n=16) | 0.74 (n=53) |
| alphabetic_d0.75 | fitted | n/a | 0.25 (n=4) | 0.33 (n=6) | 0.33 (n=6) | 0.72 (n=86) |
| alphabetic_d1.0 | held-out | 0.50 (n=2) | 0.00 (n=1) | 0.33 (n=9) | 0.08 (n=24) | 0.23 (n=31) |
| alphabetic_d1.0 | fitted | n/a | 0.00 (n=2) | 0.11 (n=9) | 0.12 (n=25) | 0.21 (n=66) |
| alphabetic_unrelated | held-out | 0.33 (n=3) | 0.00 (n=5) | 0.10 (n=10) | 0.00 (n=15) | 0.33 (n=27) |
| alphabetic_unrelated | fitted | 0.00 (n=2) | 0.00 (n=2) | 0.09 (n=11) | 0.05 (n=22) | 0.17 (n=64) |

- **Close relatives are now accepted**: d up to 0.3 gives 16 of 18 consistent
  verdicts, all at 100% sign accuracy. In 0.3.0 the same cases were mostly
  inconclusive.
- **Distant relatives are recognised as related but not read**: at d 0.5 to
  1.0 the decoy test passes (the vocabulary overlap is real), but the reading
  predicts held-out text worse than the signs alone, so the verdict is
  *partial* and no sign value is claimed. One d = 0.5 run was consistent at
  94% accuracy with all 14 claimed signs right, and one partial run claimed 11
  signs, all right.
- **Unrelated languages are rejected** in all 6 runs.

## Fixed-case benchmark

```bash
python benchmarks/run_benchmarks.py out/bench --workers 4
```

Seed 3, 600 inscriptions unless stated (800 for syllabic).

| case | verdict | sign acc | token acc | freq baseline | random | signs | determined (acc) | val ll/event | null mean | p null | p decoys | converged restarts | true-key gap (nats) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| alphabetic | consistent | 1.00 | 1.00 | 0.65 | 0.06 | 17 | 17 (1.00) | -1.29 | -2.41 | 0.050 | 0.050 | 5/6 | 0.0 |
| alphabetic_homophony | consistent | 1.00 | 1.00 | 0.03 | 0.06 | 33 | 33 (1.00) | -1.63 | -2.73 | 0.050 | 0.050 | 5/6 | 0.0 |
| alphabetic_no_dividers | consistent | 1.00 | 1.00 | 0.65 | 0.06 | 17 | 17 (1.00) | -1.47 | -2.24 | 0.050 | 0.050 | 5/6 | 0.0 |
| alphabetic_damaged | consistent | 1.00 | 1.00 | 0.59 | 0.06 | 17 | 17 (1.00) | -1.48 | -2.77 | 0.050 | 0.050 | 5/6 | 0.0 |
| alphabetic_small_25 | consistent | 1.00 | 1.00 | 0.53 | 0.06 | 17 | 14 (1.00) | -1.10 | -2.40 | 0.050 | 0.050 | 5/6 | 0.0 |
| alphabetic_tiny_8 | consistent | 1.00 | 1.00 | 0.38 | 0.00 | 17 | 5 (1.00) | -1.19 | -1.99 | 0.050 | 0.050 | 5/6 | 0.0 |
| abjad | consistent | 1.00 | 1.00 | 0.62 | 0.08 | 13 | 12 (1.00) | -1.42 | -2.84 | 0.050 | 0.050 | 6/6 | 0.0 |
| syllabic_cv | consistent | 0.98 | 1.00 | 0.27 | 0.02 | 63 | 54 (1.00) | -1.35 | -2.88 | 0.050 | 0.050 | 6/6 | -0.9 |
| syllabic_cv_polyvalent | consistent | 0.96 | 0.99 | 0.24 | 0.02 | 55 | 45 (0.98) | -1.53 | -3.00 | 0.050 | 0.050 | 5/6 | n/a |
| control_iid_powerlaw | inconclusive | n/a | n/a | n/a | n/a | 17 | 0 (n/a) | -4.63 | -4.63 | 0.550 | 1.000 | 6/6 | n/a |
| control_chain_random | inconclusive | n/a | n/a | n/a | n/a | 17 | 0 (n/a) | -3.70 | -3.80 | 0.150 | 0.750 | 3/6 | n/a |
| control_slots | inconclusive | n/a | n/a | n/a | n/a | 15 | 0 (n/a) | -3.08 | -3.18 | 0.400 | 0.350 | 5/6 | n/a |

The large damaged and polyvalent cases that 0.3.0 left inconclusive are now
consistent. In the polyvalent case one claimed sign is wrong (a sign with two
true values, which the model cannot represent).

## Script type from signs alone (0.5.0)

`python benchmarks/train_script_classifier.py OUT --train 4000 --test 2000 --install`

No candidate language. Six classes: alphabetic, consonant-only (abjad),
syllabic, mixed logo-syllabic, logographic, non-linguistic control. Every
corpus is freshly generated with random language parameters, script
parameters, damage and size (about 20 to 600 inscriptions). Training,
calibration and test sets use disjoint seed ranges, so every test corpus is
in a language the classifier has never seen. Temperature fitted on 1000
separate calibration corpora: 0.77. The classifier answers *undetermined*
when its top probability is below 0.8.

| Test set | Corpora | Accuracy, always answering | Declines | Accuracy when it answers |
|---|---|---|---|---|
| New languages, training parameter ranges | 2000 | 0.943 | 13.0% | 0.980 |
| New languages, shifted parameters | 1000 | 0.861 | 18.0% | 0.933 |

"Shifted" means larger sound inventories, many more closed syllables, longer
words and texts, partly outside anything seen in training. It is there to
show how much the result depends on generator settings.

Confusion, training ranges (rows true, columns predicted, always answering):

| true \ predicted | alphabetic | abjad | syllabic | logosyllabic | logographic | non-linguistic |
|---|---|---|---|---|---|---|
| alphabetic | 0.97 | 0.02 | 0.01 | 0.00 | 0.00 | 0.01 |
| abjad | 0.02 | 0.97 | 0.01 | 0.00 | 0.00 | 0.00 |
| syllabic | 0.01 | 0.02 | 0.93 | 0.03 | 0.00 | 0.01 |
| logosyllabic | 0.00 | 0.00 | 0.05 | 0.91 | 0.04 | 0.00 |
| logographic | 0.00 | 0.00 | 0.00 | 0.05 | 0.95 | 0.00 |
| non-linguistic | 0.00 | 0.02 | 0.02 | 0.02 | 0.01 | 0.94 |

Confusion, shifted parameters:

| true \ predicted | alphabetic | abjad | syllabic | logosyllabic | logographic | non-linguistic |
|---|---|---|---|---|---|---|
| alphabetic | 0.98 | 0.00 | 0.01 | 0.00 | 0.00 | 0.02 |
| abjad | 0.31 | 0.57 | 0.04 | 0.00 | 0.00 | 0.08 |
| syllabic | 0.00 | 0.00 | 0.80 | 0.13 | 0.00 | 0.07 |
| logosyllabic | 0.00 | 0.00 | 0.04 | 0.94 | 0.00 | 0.02 |
| logographic | 0.00 | 0.00 | 0.00 | 0.07 | 0.93 | 0.00 |
| non-linguistic | 0.00 | 0.03 | 0.01 | 0.01 | 0.02 | 0.94 |

Calibration of the top probability:

| stated | training ranges: n, observed | shifted: n, observed |
|---|---|---|
| below 0.50 | 22, 0.50 | 20, 0.50 |
| 0.50 to 0.80 | 238, 0.71 | 160, 0.54 |
| 0.80 to 0.90 | 171, 0.89 | 64, 0.72 |
| 0.90 to 0.97 | 316, 0.97 | 144, 0.81 |
| 0.97 to 1.00 | 1253, 1.00 | 612, 0.98 |

Reading: within the training ranges the stated probabilities are honest.
Outside them the classifier is overconfident in the middle bins, and a
consonant-only script whose language has many closed syllables is taken for
an alphabet about a third of the time. Non-linguistic controls are recognised
94% of the time in both settings, but a control mistaken for a script is
possible (6%), so the downstream null and decoy tests remain the safeguard.
All of this is synthetic; no real corpus has been used to check calibration.

## Spelling convention with a candidate language (0.5.0)

`python benchmarks/orthography_inference.py OUT --seeds 5`

The convention is withheld. The solver receives the candidate language as
phonemes, tries four conventions (alphabetic, consonant-only, CV syllabary
with closing consonants dropped, or written with an echo vowel), and picks by
held-out likelihood of the signs, with a paired bootstrap deciding whether
the choice is determined. 600 inscriptions, 4 restarts, 19 null runs, 19
decoys, right language.

| true convention | runs | chosen correctly | determined | determined and wrong | final verdict consistent |
|---|---|---|---|---|---|
| alphabetic | 5 | 5 | 5 | 0 | 5 (all 100% right) |
| abjad | 5 | 5 | 5 | 0 | 5 (all 100% right) |
| syllabary, codas dropped | 5 | 4 | 4 | 0 | 0 (5 partial) |
| syllabary, echo vowels | 5 | 5 | 4 | 0 | 3 (97% to 100% right) |

The one wrong choice (codas dropped, taken for echo vowels) was reported as
undetermined. The two syllabic conventions differ only in words with closing
consonants, so they are the hardest pair. The partial verdicts on
codas-dropped syllabaries are the existing syllabic weakness (search
convergence and the reading test at this size, 82% to 95% right), not the
convention choice. A "none of these conventions" outcome is not implemented.

## Changes and why

- **0.4.0: decoy-language test.** The 0.3.0 language test compared the
  candidate with a model of the signs fitted on the cipher; that model
  improves with more text, so correct readings of large corpora and close
  relatives came out inconclusive. Decoys built from the candidate's own text
  fix this. A first version of the decoys copied only two-sound patterns and
  let unrelated languages through in 2 of 6 runs; decoys now copy
  three-sound patterns, matching the language model's order.
- **0.4.0: reading test.** With decoys alone, a very distant relative passed
  while only 18% to 65% of signs were right: the language was related, the
  reading was not. Sign claims are now withdrawn when the reading predicts
  held-out text clearly worse than the signs alone.
- **0.3.0: edge-aware null and unknown-language comparison.** An unrelated
  language had been accepted at 12% accuracy; a positional control had
  reached *partial*.
- **0.2.0: cipher-side key scoring and held-out margins.** A key had mapped
  all signs onto two letters and outscored the true key.
- **0.1.0: bigram-preserving null.** An order-destroying null let two of three
  controls pass.

## Known limitations (open work)

1. **Distant relatives are not read.** The reading test is deliberately
   strict; readings that are 76% to 88% right are withheld at d 0.5 to 0.75. A
   model of regular sound correspondences (letting the key absorb systematic
   shifts) is the natural next step.
2. **Syllabic search convergence.** Many syllabic runs stay *partial* because
   only one restart reaches the best reading.
3. **Polyvalence is not modelled.**
4. **Script type: synthetic only.** Detection works on synthetic scripts
   (sections above) but is overconfident outside its training ranges and has
   not been checked on any real corpus. Spelling-convention choice has no
   "none of these" answer.
5. **Cost.** Each run now fits the reading 1 + 19 + 19 times; a syllabic run
   takes about 10 minutes on one core.
