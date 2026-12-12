# Benchmark log

All cases are fully blind synthetic experiments: a fresh artificial language,
random neutral sign IDs, metadata stripped, grouped dev/val/test splits, the
test split untouched, and ground truth read only by the evaluator.

Common settings (version 0.3.0): reference text of 3000 independently sampled
texts, trigram unit model, 6 annealing restarts, 19 null runs on edge-aware
first-order surrogates (smallest attainable p = 0.05), comparison with an
unknown-language model (paired bootstrap, 1000 resamples), margin threshold 3
nats on held-out data, alpha 0.05. Script type and spelling convention are
given (blind level 1).

**Read every accuracy below as an upper bound for real corpora.** Unless a
section says otherwise the solver is given a large sample of exactly the right
language and the right script type.

## Summary of what the evidence tests do

| Situation | Verdicts |
|---|---|
| Non-linguistic controls, 3 kinds x 3 sizes x 3 seeds | 0 of 27 positive |
| Unrelated reference language, 2 sizes x 3 seeds | 0 of 6 positive (sign accuracy 0 to 29%) |
| Right language, 72-run size sweep | every "consistent" run had at least 91% sign accuracy; no run below 80% accuracy got a positive verdict |
| Close relative (light sound change, 15% to 30% words replaced) | correct decipherment (94% to 100%), but often inconclusive |

The tests never accepted a wrong answer in these runs. Their weakness is the
other way round: they are too cautious with close relatives and with large
corpora (see "Known failures").

## Corpus-size sweep

```bash
python benchmarks/sweep.py out/size --grid size
```

Four script types, 10 to 320 inscriptions, seeds 100 to 102. Verdict counts
are consistent/partial/inconclusive. "Determined-sign acc" pools the signs that
each run itself marked as settled. "Advantage" is how much better the
reference language predicts held-out text than a model of the signs alone, in
nats per event.

#### alphabetic

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 10 | 175 | 1.00 (0.94-1.00) | 1.00 | 0.29 | 1/0/2 | 1.00 (12 signs) | 0.68 |
| 20 | 320 | 1.00 (1.00-1.00) | 1.00 | 0.35 | 3/0/0 | 1.00 (35 signs) | 0.40 |
| 40 | 593 | 1.00 (1.00-1.00) | 1.00 | 0.41 | 3/0/0 | 1.00 (48 signs) | 0.41 |
| 80 | 1207 | 1.00 (1.00-1.00) | 1.00 | 0.53 | 3/0/0 | 1.00 (51 signs) | 0.25 |
| 160 | 2395 | 1.00 (1.00-1.00) | 1.00 | 0.65 | 3/0/0 | 1.00 (51 signs) | 0.19 |
| 320 | 4946 | 1.00 (1.00-1.00) | 1.00 | 0.76 | 3/0/0 | 1.00 (51 signs) | 0.10 |

Smallest size where every seed passed the evidence tests: 20. Smallest size where every seed reached at least 95% sign accuracy: 20.

#### alphabetic_no_dividers

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 10 | 175 | 1.00 (0.94-1.00) | 1.00 | 0.29 | 1/0/2 | 1.00 (12 signs) | 0.72 |
| 20 | 320 | 1.00 (1.00-1.00) | 1.00 | 0.35 | 3/0/0 | 1.00 (35 signs) | 0.35 |
| 40 | 593 | 1.00 (1.00-1.00) | 1.00 | 0.41 | 3/0/0 | 1.00 (48 signs) | 0.44 |
| 80 | 1207 | 1.00 (1.00-1.00) | 1.00 | 0.53 | 3/0/0 | 1.00 (50 signs) | 0.27 |
| 160 | 2395 | 1.00 (1.00-1.00) | 1.00 | 0.65 | 3/0/0 | 1.00 (51 signs) | 0.20 |
| 320 | 4946 | 1.00 (1.00-1.00) | 1.00 | 0.76 | 3/0/0 | 1.00 (51 signs) | 0.14 |

Smallest size where every seed passed the evidence tests: 20. Smallest size where every seed reached at least 95% sign accuracy: 20.

#### abjad

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 10 | 91 | 1.00 (0.91-1.00) | 1.00 | 0.25 | 2/0/1 | 1.00 (13 signs) | 0.60 |
| 20 | 158 | 1.00 (1.00-1.00) | 1.00 | 0.33 | 2/0/1 | 1.00 (19 signs) | 0.37 |
| 40 | 300 | 1.00 (1.00-1.00) | 1.00 | 0.33 | 3/0/0 | 1.00 (35 signs) | 0.37 |
| 80 | 597 | 1.00 (1.00-1.00) | 1.00 | 0.67 | 3/0/0 | 1.00 (36 signs) | 0.47 |
| 160 | 1224 | 1.00 (1.00-1.00) | 1.00 | 0.69 | 3/0/0 | 1.00 (36 signs) | 0.19 |
| 320 | 2385 | 1.00 (1.00-1.00) | 1.00 | 0.69 | 3/0/0 | 1.00 (37 signs) | 0.18 |

Smallest size where every seed passed the evidence tests: 40. Smallest size where every seed reached at least 95% sign accuracy: 20.

#### syllabic_cv

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 10 | 84 | 0.18 (0.14-0.60) | 0.39 | 0.11 | 0/0/3 | n/a (0 signs) | -0.46 |
| 20 | 162 | 0.81 (0.41-0.85) | 0.90 | 0.06 | 0/0/3 | n/a (0 signs) | -0.42 |
| 40 | 303 | 0.91 (0.71-1.00) | 0.99 | 0.08 | 0/2/1 | 1.00 (34 signs) | 0.38 |
| 80 | 607 | 0.88 (0.83-0.96) | 0.92 | 0.13 | 0/2/1 | 0.98 (62 signs) | 0.47 |
| 160 | 1182 | 0.94 (0.91-0.98) | 0.99 | 0.15 | 1/2/0 | 0.98 (140 signs) | 0.43 |
| 320 | 2426 | 1.00 (0.97-1.00) | 1.00 | 0.17 | 1/1/1 | 1.00 (103 signs) | 0.33 |

Smallest size where every seed passed the evidence tests: 160. Smallest size where every seed reached at least 95% sign accuracy: 320.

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

- **Alphabetic and consonant-only scripts** reach at least 95% sign accuracy
  for every seed from about 160 to 320 sign tokens (20 short inscriptions),
  and pass the evidence tests from 20 to 40 inscriptions.
- **The CV syllabary needs about ten times more text**: every seed passes from
  160 inscriptions (about 1,200 tokens) and reaches 95% from 320 (about 2,400).
- **Held-out margins are well calibrated**: signs with a held-out margin of at
  least 1 nat were right 94% to 100% of the time in every script type, while
  margins measured on the fitting data are overconfident for the syllabary.

## Non-linguistic controls across sizes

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


None of the 27 control runs passed even the surrogate null on its own, and
all were far below the unknown-language model (about -1.2 to -1.8 nats per
event).

## Distance to the reference language

```bash
python benchmarks/sweep.py out/distance --grid distance
```

The cipher is written in one synthetic language; the solver is given text in
a *descendant* of it. Distance d sets, together, regular sound changes (each
phoneme shifts with probability 0.4 d), word replacement (share 0.5 d),
ending replacement (0.5 d) and frequency drift. "Unrelated" is an
independently generated language. Sign accuracy here counts a sign as right if
its value is the regular counterpart of the true sound in the reference
language, which is the best a solver can do with that language.

#### alphabetic_d0.0

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 1.00 (1.00-1.00) | 1.00 | 0.47 | 3/0/0 | 1.00 (48 signs) | 0.40 |
| 160 | 2395 | 1.00 (1.00-1.00) | 1.00 | 0.53 | 3/0/0 | 1.00 (51 signs) | 0.19 |

Smallest size where every seed passed the evidence tests: 40. Smallest size where every seed reached at least 95% sign accuracy: 40.

#### alphabetic_d0.15

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 1.00 (1.00-1.00) | 1.00 | 0.35 | 2/0/1 | 1.00 (31 signs) | 0.21 |
| 160 | 2395 | 1.00 (1.00-1.00) | 1.00 | 0.29 | 1/0/2 | 1.00 (17 signs) | 0.06 |

Smallest size where every seed passed the evidence tests: not reached. Smallest size where every seed reached at least 95% sign accuracy: 40.

#### alphabetic_d0.3

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 1.00 (0.94-1.00) | 1.00 | 0.29 | 2/0/1 | 1.00 (31 signs) | 0.21 |
| 160 | 2395 | 1.00 (0.94-1.00) | 1.00 | 0.47 | 0/0/3 | n/a (0 signs) | -0.05 |

Smallest size where every seed passed the evidence tests: not reached. Smallest size where every seed reached at least 95% sign accuracy: not reached.

#### alphabetic_d0.5

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 0.82 (0.76-0.94) | 0.95 | 0.24 | 0/0/3 | n/a (0 signs) | -0.33 |
| 160 | 2395 | 0.94 (0.76-1.00) | 0.97 | 0.12 | 0/0/3 | n/a (0 signs) | -0.47 |

Smallest size where every seed passed the evidence tests: not reached. Smallest size where every seed reached at least 95% sign accuracy: not reached.

#### alphabetic_d0.75

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 0.94 (0.71-0.94) | 0.98 | 0.24 | 0/0/3 | n/a (0 signs) | -0.39 |
| 160 | 2395 | 0.88 (0.82-0.94) | 0.96 | 0.29 | 0/0/3 | n/a (0 signs) | -0.60 |

Smallest size where every seed passed the evidence tests: not reached. Smallest size where every seed reached at least 95% sign accuracy: not reached.

#### alphabetic_d1.0

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) | advantage over no-language model (median) |
|---|---|---|---|---|---|---|---|
| 40 | 593 | 0.24 (0.18-0.29) | 0.24 | 0.18 | 0/0/3 | n/a (0 signs) | -0.73 |
| 160 | 2395 | 0.24 (0.24-0.65) | 0.36 | 0.18 | 0/0/3 | n/a (0 signs) | -0.86 |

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

- **Decipherment survives a lot of distance**: up to d = 0.75 (about 40% of
  words replaced and several sound shifts) sign accuracy stays at 82% to 94%.
  It breaks at d = 1.0.
- **The verdicts never overclaim**: nothing past d = 0.3 and nothing unrelated
  gets a positive verdict.
- **But they are too cautious**: at d = 0.5 the decipherment is 82% to 94%
  right and still inconclusive, and even d = 0.15 is inconclusive in 3 of 6
  runs.

## Fixed-case benchmark

```bash
python benchmarks/run_benchmarks.py out/bench --workers 4
```

Seed 3, 600 inscriptions unless stated (800 for syllabic).

| case | verdict | sign acc | token acc | freq baseline | random | signs | determined (acc) | val ll/event | null mean | p | converged restarts | true-key gap (nats) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| alphabetic | consistent | 1.00 | 1.00 | 0.65 | 0.06 | 17 | 17 (1.00) | -1.29 | -2.41 | 0.050 | 5/6 | 0.0 |
| alphabetic_homophony | consistent | 1.00 | 1.00 | 0.03 | 0.06 | 33 | 33 (1.00) | -1.63 | -2.73 | 0.050 | 5/6 | 0.0 |
| alphabetic_no_dividers | consistent | 1.00 | 1.00 | 0.65 | 0.06 | 17 | 17 (1.00) | -1.47 | -2.24 | 0.050 | 5/6 | 0.0 |
| alphabetic_damaged | inconclusive | 1.00 | 1.00 | 0.59 | 0.06 | 17 | 0 (n/a) | -1.48 | -2.77 | 0.050 | 5/6 | 0.0 |
| alphabetic_small_25 | consistent | 1.00 | 1.00 | 0.53 | 0.06 | 17 | 14 (1.00) | -1.10 | -2.40 | 0.050 | 5/6 | 0.0 |
| alphabetic_tiny_8 | inconclusive | 1.00 | 1.00 | 0.38 | 0.00 | 17 | 0 (n/a) | -1.19 | -1.99 | 0.050 | 5/6 | 0.0 |
| abjad | consistent | 1.00 | 1.00 | 0.62 | 0.08 | 13 | 12 (1.00) | -1.42 | -2.84 | 0.050 | 6/6 | 0.0 |
| syllabic_cv | consistent | 0.98 | 1.00 | 0.27 | 0.02 | 63 | 54 (1.00) | -1.35 | -2.88 | 0.050 | 6/6 | -0.9 |
| syllabic_cv_polyvalent | inconclusive | 0.96 | 0.99 | 0.24 | 0.02 | 55 | 0 (n/a) | -1.53 | -3.00 | 0.050 | 5/6 | n/a |
| control_iid_powerlaw | inconclusive | n/a | n/a | n/a | n/a | 17 | 0 (n/a) | -4.63 | -4.63 | 0.550 | 6/6 | n/a |
| control_chain_random | inconclusive | n/a | n/a | n/a | n/a | 17 | 0 (n/a) | -3.70 | -3.80 | 0.150 | 3/6 | n/a |
| control_slots | inconclusive | n/a | n/a | n/a | n/a | 15 | 0 (n/a) | -3.08 | -3.18 | 0.400 | 5/6 | n/a |

The 600-inscription cases show the main weakness: the language's advantage
over the unknown-language model shrinks as the corpus grows (0.06 nats per
event for the plain alphabetic case), so the damaged and polyvalent cases are
inconclusive although they are 96% to 100% right.

## Changes and why

- **0.3.0: unknown-language comparison.** With an unrelated reference
  language the solver still beat the surrogate null and was marked
  *consistent* with 12% sign accuracy: the null shows that the cipher has
  structure, not that the language is right. A positive verdict now also
  requires the candidate language to predict held-out text better than an
  n-gram model of the signs fitted on dev (the brief's explicit
  unknown-language model).
- **0.3.0: edge-aware null.** The bigram-preserving null let the
  positional-slot control reach *partial*. The null chain now has start and
  end states, so it also copies what happens at the edges of words and
  inscriptions.
- **0.2.0: keys are scored on the cipher.** Without log P(sign | unit), a key
  could map every sign onto two letters and outscore the true key.
- **0.2.0: margins on held-out data,** suppressed when the verdict is
  inconclusive.
- **0.1.0: bigram-preserving null.** An order-destroying null let two of three
  controls pass.

## Known failures (open work)

1. **The language test loses power as the corpus grows.** The
   unknown-language model is trained on the cipher itself, so with more text
   it catches up with the reference language, and correct results on large
   corpora (and close relatives) become inconclusive. Planned fix: compare the
   candidate language with *decoy languages* (phonotactically similar
   pseudo-languages without the candidate's vocabulary) run through the same
   solver, which asks directly whether this language beats languages like it.
2. **Syllabic search convergence.** Several syllabic runs stay *partial*
   because only one restart reaches the best score.
3. **Polyvalence is not modelled.**
4. **Script type is still given** (blind level 1).
