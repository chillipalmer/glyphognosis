# Benchmark log

All cases are fully blind synthetic experiments: a fresh artificial language,
random neutral sign IDs, metadata stripped, grouped dev/val/test splits, the
test split untouched, and ground truth read only by the evaluator.

Settings (version 0.4.0): reference text of 3000 independently sampled
texts, trigram unit model, 6 annealing restarts, 19 null runs on edge-aware
first-order surrogates, 19 decoy languages (so the smallest attainable p for
either test is 0.05), alpha 0.05, margin threshold 3 nats on held-out data.
Script type and spelling convention are given (blind level 1), except in the
script-type sections at the end.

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

Script-type detection (sections at the end, 0.6.0): from signs alone, 91% to
94% right on new synthetic languages across wide settings (96% to 99% when it
answers) and 79% under conditions never seen in training (89% when it
answers). With a candidate language, the spelling convention was answered
correctly in 29 of 31 blind runs, including "none of these" for every
word-sign script and non-linguistic control, and never wrongly with
confidence.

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

## Script type from signs alone (0.6.0)

`python benchmarks/train_script_classifier.py OUT --train 8000 --test 1000 --install`

No candidate language. Six classes: alphabetic, consonant-only (abjad),
syllabic, mixed logo-syllabic, logographic, non-linguistic control. Every
corpus is freshly generated with random language parameters, script
parameters, damage and size (about 20 to 600 inscriptions). Training,
calibration and test sets use disjoint seed ranges, so every test corpus is
in a language the classifier has never seen. The classifier answers
*undetermined* when its top probability is below 0.8.

Changes since 0.5.0: an alternation-split feature (do the signs fall into two
classes that alternate, as vowels and consonants do), and training over
"wide" ranges (6 to 20 consonants, 2 to 6 vowels, 0 to 90% closed
syllables, 1 to 5 syllable stems, 100 to 1500 stems, flatter and steeper word
frequencies) covering both the 0.5.0 training and shifted test ranges.
Temperature fitted on 2000 separate calibration corpora: 0.73.

The *novel* set varies things that training never varies: formulaic texts,
transcription errors (2 to 8%), heavy loss (10 to 25% of signs), steeper
word-frequency curves, and texts of one to three words. It measures how the
classifier copes with the unexpected, not how well it fits.

| Test set (1000 corpora each) | Model | Accuracy, always answering | Declines | Accuracy when it answers |
|---|---|---|---|---|
| wide (training ranges) | 0.6.0 | 0.911 | 20.6% | 0.960 |
| narrow (0.5.0 training ranges) | 0.6.0 | 0.942 | 14.6% | 0.986 |
| shifted (0.5.0 shifted test) | 0.6.0 | 0.935 | 15.9% | 0.981 |
| novel | 0.6.0 | 0.786 | 28.1% | 0.889 |
| shifted | new features, narrow training | 0.923 | 12.3% | 0.966 |
| novel | new features, narrow training | 0.792 | 20.9% | 0.869 |

For reference, 0.5.0 scored 0.861 on the shifted set (0.933 when answering).
Most of the gain there comes from the alternation feature: consonant-only
scripts taken for alphabets fell from 31% to 2% on the shifted set. Wider
training adds a little on top and makes the classifier decline more often
when unsure.

Confusion, shifted set (rows true, columns predicted, always answering):

| true \ predicted | alphabetic | abjad | syllabic | logosyllabic | logographic | non-linguistic |
|---|---|---|---|---|---|---|
| alphabetic | 0.99 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 |
| abjad | 0.02 | 0.86 | 0.11 | 0.00 | 0.00 | 0.01 |
| syllabic | 0.00 | 0.00 | 0.77 | 0.19 | 0.01 | 0.03 |
| logosyllabic | 0.00 | 0.00 | 0.01 | 0.99 | 0.01 | 0.00 |
| logographic | 0.00 | 0.00 | 0.00 | 0.02 | 0.98 | 0.00 |
| non-linguistic | 0.00 | 0.01 | 0.01 | 0.00 | 0.00 | 0.98 |

Confusion, novel set:

| true \ predicted | alphabetic | abjad | syllabic | logosyllabic | logographic | non-linguistic |
|---|---|---|---|---|---|---|
| alphabetic | 0.90 | 0.06 | 0.04 | 0.00 | 0.00 | 0.00 |
| abjad | 0.04 | 0.90 | 0.06 | 0.00 | 0.00 | 0.00 |
| syllabic | 0.03 | 0.13 | 0.74 | 0.09 | 0.01 | 0.01 |
| logosyllabic | 0.00 | 0.01 | 0.09 | 0.82 | 0.08 | 0.01 |
| logographic | 0.05 | 0.03 | 0.40 | 0.12 | 0.39 | 0.00 |
| non-linguistic | 0.00 | 0.03 | 0.01 | 0.01 | 0.02 | 0.93 |

Calibration of the top probability:

| stated | shifted: n, observed | novel: n, observed |
|---|---|---|
| below 0.50 | 9, 0.67 | 42, 0.36 |
| 0.50 to 0.80 | 150, 0.69 | 239, 0.55 |
| 0.80 to 0.90 | 100, 0.90 | 127, 0.65 |
| 0.90 to 0.97 | 158, 0.98 | 172, 0.87 |
| 0.97 to 1.00 | 583, 1.00 | 420, 0.97 |

Novel set by corpus size: 65% right below 300 sign tokens (76% when it
answers), 80% at 300 to 1000, 88% at 1000 to 3000, 92% above.

Reading: within and near the training ranges the stated probabilities are
honest. Under conditions never seen in training, the classifier declines
more, but it is still overconfident between 0.8 and 0.97. Logographic corpora
of very short texts are the main failure: 40% are taken for syllabaries,
because a few hundred word signs in one- to three-word texts look like a
large syllabary. Non-linguistic controls are recognised 93% to 98% of the
time; a control taken for a script is still possible, so the null and decoy
tests remain the safeguard downstream. All of this is synthetic; no real
corpus has been used to check calibration.

## Spelling convention with a candidate language (0.6.0)

`python benchmarks/orthography_inference.py OUT --seeds 5`

The convention is withheld. The solver receives the candidate language as
phonemes, tries four conventions (alphabetic, consonant-only, CV syllabary
with closing consonants dropped, or written with an echo vowel), ranks them
by held-out likelihood of the signs, and accepts the first that passes both
the decoy-language test and the surrogate null. If none passes, the answer is
*none of these*. 600 inscriptions, 4 restarts, 19 null runs, 19 decoys, right
language. Word-sign scripts and non-linguistic controls are included; for
them the right answer is "none".

| True script | Runs | Answered correctly | Convention determined | Determined and wrong | Answers | Final verdict consistent |
|---|---|---|---|---|---|---|
| alphabetic | 5 | 5 | 5 | 0 | alphabetic 5 | 5 (all 100% right) |
| consonant-only | 5 | 5 | 5 | 0 | consonant-only 5 | 5 (all 100% right) |
| syllabary, codas dropped | 5 | 4 | 4 | 0 | codas dropped 4, echo vowels 1 | 0 (5 partial) |
| syllabary, echo vowels | 5 | 4 | 4 | 0 | echo vowels 4, consonant-only 1 | 3 (97% to 100% right) |
| word signs (logographic) | 5 | 5 | n/a | n/a | none 5 | 0 |
| control: slot patterns | 3 | 3 | n/a | n/a | none 3 | 0 |
| control: independent signs | 3 | 3 | n/a | n/a | none 3 | 0 |

29 of 31 answers right; both misses were flagged as undetermined and ended
with no sign claimed. One is the hardest pair (the two syllabic conventions
differ only in words with closing consonants). In the other, the right
convention fitted best but one decoy matched it, so it failed the screen; the
next convention (consonant-only) passed the screen, was reported as
undetermined with a note saying the best fit had failed, and the reading test
then withdrew every sign value (verdict partial, 0 of 65 signs claimed).

Before the screen (0.5.0) word-sign scripts and controls still received a
confident convention (for example "syllabary, determined") even though the
final verdict was inconclusive. In the word-sign runs the language itself is
often recognised: under at least one convention the candidate language beats
its decoys in 4 of 5 runs (its signs still follow the language's words), but the
fit never beats the surrogate null, which is why both tests are required.

The partial verdicts on codas-dropped syllabaries are the existing syllabic
weakness (search convergence and the reading test at this size, 82% to 95%
right), not the convention choice.

## Changes and why

- **0.6.0: "none of these" spellings.** In 0.5.0 a word-sign script or a
  non-linguistic control still got a confident spelling convention. A
  convention now has to pass the decoy test and the null as well as fit best.
- **0.6.0: alternation feature and wider training.** Consonant-only scripts
  with many closed syllables were taken for alphabets 31% of the time on the
  shifted set; now 2%.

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
   (sections above) but is overconfident under unseen conditions, weak on
   word-sign corpora of very short texts, and has not been checked on any real
   corpus. Only four spelling conventions are tried.
5. **Cost.** Each run now fits the reading 1 + 19 + 19 times; a syllabic run
   takes about 10 minutes on one core.
