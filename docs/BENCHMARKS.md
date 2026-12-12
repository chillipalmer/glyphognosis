# Benchmark log

All cases are fully blind synthetic experiments: a fresh artificial language,
random neutral sign IDs, metadata stripped, grouped dev/val/test splits, the
test split untouched, and ground truth read only by the evaluator.

Common settings: reference text of 3000 independently sampled texts in the
same synthetic language, trigram unit model, 6 annealing restarts, 19 null
runs on bigram-preserving surrogates (so the smallest attainable p is 0.05),
margin threshold 3 nats on held-out data, alpha 0.05. The script type and
spelling convention are given (blind level 1) in every case.

**Read every number below as an upper bound for real corpora.** The solver
is given a large sample of exactly the right language and the right script
type. Historical work has neither.

## Minimum-evidence sweep (version 0.2.0)

```bash
python benchmarks/sweep.py out/sweep --workers 4 --seeds 3
```

Four script types, six corpus sizes from 10 to 320 inscriptions, three seeds
each (seeds 100 to 102), 72 blind runs. Alphabetic and abjad use 30,000
annealing steps per restart, syllabic 150,000. Verdict counts are
consistent/partial/inconclusive. "Determined-sign acc" pools, over seeds, the
signs that the run itself marked as settled.

#### alphabetic

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) |
|---|---|---|---|---|---|---|
| 10 | 175 | 1.00 (0.94-1.00) | 1.00 | 0.29 | 3/0/0 | 1.00 (34 signs) |
| 20 | 320 | 1.00 (1.00-1.00) | 1.00 | 0.35 | 3/0/0 | 1.00 (35 signs) |
| 40 | 593 | 1.00 (1.00-1.00) | 1.00 | 0.41 | 3/0/0 | 1.00 (48 signs) |
| 80 | 1207 | 1.00 (1.00-1.00) | 1.00 | 0.53 | 3/0/0 | 1.00 (51 signs) |
| 160 | 2395 | 1.00 (1.00-1.00) | 1.00 | 0.65 | 3/0/0 | 1.00 (51 signs) |
| 320 | 4946 | 1.00 (1.00-1.00) | 1.00 | 0.76 | 3/0/0 | 1.00 (51 signs) |

Smallest size where every seed beat the null: 10. Smallest size where every seed reached at least 95% sign accuracy: 20.

#### alphabetic_no_dividers

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) |
|---|---|---|---|---|---|---|
| 10 | 175 | 1.00 (0.94-1.00) | 1.00 | 0.29 | 2/0/1 | 1.00 (22 signs) |
| 20 | 320 | 1.00 (1.00-1.00) | 1.00 | 0.35 | 3/0/0 | 1.00 (35 signs) |
| 40 | 593 | 1.00 (1.00-1.00) | 1.00 | 0.41 | 3/0/0 | 1.00 (48 signs) |
| 80 | 1207 | 1.00 (1.00-1.00) | 1.00 | 0.53 | 3/0/0 | 1.00 (50 signs) |
| 160 | 2395 | 1.00 (1.00-1.00) | 1.00 | 0.65 | 3/0/0 | 1.00 (51 signs) |
| 320 | 4946 | 1.00 (1.00-1.00) | 1.00 | 0.76 | 3/0/0 | 1.00 (51 signs) |

Smallest size where every seed beat the null: 20. Smallest size where every seed reached at least 95% sign accuracy: 20.

#### abjad

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) |
|---|---|---|---|---|---|---|
| 10 | 91 | 1.00 (0.91-1.00) | 1.00 | 0.25 | 3/0/0 | 1.00 (21 signs) |
| 20 | 158 | 1.00 (1.00-1.00) | 1.00 | 0.33 | 3/0/0 | 1.00 (26 signs) |
| 40 | 300 | 1.00 (1.00-1.00) | 1.00 | 0.33 | 3/0/0 | 1.00 (35 signs) |
| 80 | 597 | 1.00 (1.00-1.00) | 1.00 | 0.67 | 3/0/0 | 1.00 (36 signs) |
| 160 | 1224 | 1.00 (1.00-1.00) | 1.00 | 0.69 | 3/0/0 | 1.00 (36 signs) |
| 320 | 2385 | 1.00 (1.00-1.00) | 1.00 | 0.69 | 3/0/0 | 1.00 (37 signs) |

Smallest size where every seed beat the null: 10. Smallest size where every seed reached at least 95% sign accuracy: 20.

#### syllabic_cv

| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) | freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) |
|---|---|---|---|---|---|---|
| 10 | 84 | 0.18 (0.14-0.60) | 0.39 | 0.11 | 0/1/2 | 0.80 (5 signs) |
| 20 | 162 | 0.81 (0.41-0.85) | 0.90 | 0.06 | 0/3/0 | 0.80 (20 signs) |
| 40 | 303 | 0.91 (0.71-1.00) | 0.99 | 0.08 | 0/3/0 | 0.95 (62 signs) |
| 80 | 607 | 0.88 (0.83-0.96) | 0.92 | 0.13 | 0/3/0 | 0.93 (101 signs) |
| 160 | 1182 | 0.94 (0.91-0.98) | 0.99 | 0.15 | 1/2/0 | 0.98 (140 signs) |
| 320 | 2426 | 1.00 (0.97-1.00) | 1.00 | 0.17 | 1/2/0 | 0.99 (161 signs) |

Smallest size where every seed beat the null: 20. Smallest size where every seed reached at least 95% sign accuracy: 320.

#### Margin calibration (all sizes and seeds pooled, all verdicts)

Sign accuracy per margin bin. *held-out* margins are measured on val (the default); *fitted* margins on the dev data the key was fitted to.

| script | margins on | [0, 1) nats | [1, 3) nats | [3, 10) nats | [10, 30) nats | [30, inf) nats |
|---|---|---|---|---|---|---|
| alphabetic | held-out | 1.00 (n=13) | 1.00 (n=7) | 1.00 (n=22) | 1.00 (n=50) | 1.00 (n=198) |
| alphabetic | fitted | 0.00 (n=1) | 1.00 (n=2) | 1.00 (n=9) | 1.00 (n=22) | 1.00 (n=271) |
| alphabetic_no_dividers | held-out | 1.00 (n=14) | 1.00 (n=8) | 1.00 (n=31) | 1.00 (n=52) | 1.00 (n=181) |
| alphabetic_no_dividers | fitted | 1.00 (n=1) | 0.75 (n=4) | 1.00 (n=9) | 1.00 (n=32) | 1.00 (n=259) |
| abjad | held-out | 1.00 (n=15) | 1.00 (n=4) | 1.00 (n=28) | 1.00 (n=42) | 1.00 (n=121) |
| abjad | fitted | 0.50 (n=2) | 1.00 (n=3) | 1.00 (n=7) | 1.00 (n=26) | 1.00 (n=183) |
| syllabic_cv | held-out | 0.77 (n=124) | 0.96 (n=28) | 0.96 (n=94) | 0.94 (n=157) | 0.98 (n=243) |
| syllabic_cv | fitted | 0.32 (n=41) | 0.42 (n=60) | 0.65 (n=138) | 0.84 (n=208) | 0.97 (n=475) |

### Reading the sweep

- **With the right language and script type, alphabetic and consonant-only
  scripts need very little text**: about 300 sign tokens (20 short
  inscriptions) gave every seed at least 95% sign accuracy, with or without
  word dividers. This matches the classical expectation that a simple
  substitution is fixed by a few hundred characters of a known language.
- **A CV syllabary needs roughly ten times more**: about 2,400 tokens (320
  inscriptions) before every seed reached 95%. Its 60+ signs each occur far
  less often, and the search converges less reliably (several runs stay
  *partial* because only one restart reached the best score).
- **The verdicts never overclaimed in the sweep.** Every run with sign
  accuracy below 0.8 was marked partial or inconclusive, and every
  "consistent" verdict had at least 90% sign accuracy (lowest 0.91).
- **Held-out margins are the right confidence signal.** Signs whose held-out
  margin is at least 1 nat were correct 94% to 100% of the time in every
  script type. Margins measured on the fitting data look confident but are
  not: for the syllabary, signs with fitted margins of 3 to 10 nats were right
  only 65% of the time. Small held-out margins are conservative (many such
  signs are right but unproven), which is the safe direction.

## Fixed-case benchmark (version 0.2.0)

```bash
python benchmarks/run_benchmarks.py out/bench --workers 4
```

Seed 3, 600 inscriptions unless stated (800 for syllabic), 50,000 steps
(150,000 for syllabic).

| case | verdict | sign acc | token acc | freq baseline | random | signs | determined (acc) | val ll/event | null mean | p | converged restarts | true-key gap (nats) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| alphabetic | consistent | 1.00 | 1.00 | 0.65 | 0.06 | 17 | 17 (1.00) | -1.29 | -2.59 | 0.050 | 5/6 | 0.0 |
| alphabetic_homophony | consistent | 1.00 | 1.00 | 0.03 | 0.06 | 33 | 33 (1.00) | -1.63 | -2.92 | 0.050 | 5/6 | 0.0 |
| alphabetic_no_dividers | consistent | 1.00 | 1.00 | 0.65 | 0.06 | 17 | 17 (1.00) | -1.47 | -2.27 | 0.050 | 5/6 | 0.0 |
| alphabetic_damaged | consistent | 1.00 | 1.00 | 0.59 | 0.06 | 17 | 17 (1.00) | -1.48 | -2.81 | 0.050 | 5/6 | 0.0 |
| alphabetic_small_25 | consistent | 1.00 | 1.00 | 0.53 | 0.06 | 17 | 14 (1.00) | -1.10 | -2.45 | 0.050 | 5/6 | 0.0 |
| alphabetic_tiny_8 | consistent | 1.00 | 1.00 | 0.38 | 0.00 | 17 | 5 (1.00) | -1.19 | -2.17 | 0.050 | 5/6 | 0.0 |
| abjad | consistent | 1.00 | 1.00 | 0.62 | 0.08 | 13 | 12 (1.00) | -1.42 | -2.92 | 0.050 | 6/6 | 0.0 |
| syllabic_cv | consistent | 0.98 | 1.00 | 0.27 | 0.02 | 63 | 54 (1.00) | -1.35 | -3.29 | 0.050 | 6/6 | -0.9 |
| syllabic_cv_polyvalent | consistent | 0.96 | 0.99 | 0.24 | 0.02 | 55 | 45 (0.98) | -1.53 | -3.26 | 0.050 | 5/6 | n/a |
| control_iid_powerlaw | inconclusive | n/a | n/a | n/a | n/a | 17 | 0 (n/a) | -4.63 | -4.60 | 0.600 | 6/6 | n/a |
| control_chain_random | inconclusive | n/a | n/a | n/a | n/a | 17 | 0 (n/a) | -3.70 | -3.76 | 0.200 | 3/6 | n/a |
| control_slots | partial | n/a | n/a | n/a | n/a | 15 | 0 (n/a) | -3.08 | -3.32 | 0.050 | 5/6 | n/a |

*True-key gap* is evaluator-side: positive means the model prefers the true
key and the search missed it; zero or negative means search is not the
bottleneck. Not applicable where a sign has several true values.

## Changes between 0.1.0 and 0.2.0, and why

1. **Keys are now scored on the cipher, not just the decoded text.** In the
   first sweep, one seed's language was dominated by a few very common
   syllables. The solver mapped all 17 signs onto just two letters, producing
   highly predictable decoded text that outscored the true key by 358 nats,
   passed the null and was marked consistent with 12% accuracy. The key score
   now adds log P(sign | unit), which charges for writing one unit with many
   signs. That case now decodes at 100%, the no-divider failures of 0.1.0
   disappear, and the syllabic results improve sharply (0.73 to 0.98 sign
   accuracy on the fixed case).
2. **Margins moved to held-out data** and are suppressed entirely when the
   verdict is inconclusive. In the first sweep, fitted margins marked 15 of 17
   signs as settled in a 10-inscription run whose sign accuracy was 25%.
3. **The null keeps bigram structure** (since 0.1.0's second run). An
   order-destroying null let two of three non-linguistic controls pass.

## Known failures (open work)

1. **The positional-slot control is not fully rejected.** It comes out
   *partial* with p = 0.05 (the smallest attainable value with 19 runs). Its
   held-out advantage over the null is 0.24 nats per event; every real
   language case is above 1.2. The bigram-preserving null does not reproduce
   where inscriptions end, and the slot control is mostly structure at the
   edges. Needed: a null that also keeps edge and position structure, and a
   sweep of all controls across corpus sizes (M4 acceptance is not met until
   then).
2. **Syllabic search convergence.** Several syllabic runs stay partial
   because only one restart reaches the best score. Better initialisation and
   more restarts are needed.
3. **Easy conditions only.** Every result assumes the exact language and
   script type. The next sweeps must vary the reference sample size and use a
   related but different reference language (M5).
4. **Polyvalence is not modelled.** The polyvalent syllabic case does well
   only because few signs were affected; those signs are forced onto one value.
