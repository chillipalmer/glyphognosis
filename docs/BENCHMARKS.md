# Benchmark log

All cases are fully blind synthetic experiments: a fresh artificial language,
random neutral sign IDs, metadata stripped, grouped dev/val/test splits, the
test split untouched, and ground truth read only by the evaluator. Reproduce
with:

```bash
python benchmarks/run_benchmarks.py out/bench --workers 4
```

Settings: seed 3, 600 inscriptions unless stated (800 for syllabic), reference
text of 3000 independently sampled texts in the same synthetic language,
trigram unit model, 6 annealing restarts of 50,000 steps (150,000 for
syllabic), 19 null runs (so the smallest attainable p is 0.05), margin
threshold 3 nats, alpha 0.05. "Script type known" (blind level 1) in every case.

## Run 2026-12-12, version 0.1.0

| case | verdict | sign acc | token acc | freq baseline | random | signs | determined (acc) | val ll/event | null mean | p | converged restarts | true-key gap (nats) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| alphabetic | consistent | 1.00 | 1.00 | 0.65 | 0.06 | 17 | 17 (1.00) | -1.29 | -1.81 | 0.050 | 5/6 | 0.0 |
| alphabetic_homophony | consistent | 1.00 | 1.00 | 0.03 | 0.06 | 33 | 33 (1.00) | -1.28 | -1.82 | 0.050 | 6/6 | 0.0 |
| alphabetic_no_dividers | consistent | 0.65 | 0.91 | 0.65 | 0.06 | 17 | 17 (0.65) | -1.49 | -1.65 | 0.050 | 5/6 | 1.7 |
| alphabetic_damaged | consistent | 1.00 | 1.00 | 0.59 | 0.06 | 17 | 17 (1.00) | -1.48 | -1.92 | 0.050 | 6/6 | 0.0 |
| alphabetic_small_25 | consistent | 0.88 | 0.98 | 0.53 | 0.06 | 17 | 13 (1.00) | -1.17 | -1.74 | 0.050 | 5/6 | -2.5 |
| alphabetic_tiny_8 | partial | 0.81 | 0.95 | 0.38 | 0.00 | 17 | 12 (0.92) | -1.22 | -1.67 | 0.050 | 1/6 | -4.3 |
| abjad | consistent | 0.92 | 1.00 | 0.62 | 0.08 | 13 | 12 (1.00) | -1.42 | -1.90 | 0.050 | 6/6 | -4.2 |
| syllabic_cv | partial | 0.73 | 0.95 | 0.27 | 0.02 | 63 | 55 (0.80) | -1.38 | -2.21 | 0.050 | 1/6 | 94.3 |
| syllabic_cv_polyvalent | partial | 0.67 | 0.95 | 0.24 | 0.02 | 55 | 47 (0.79) | -1.51 | -2.21 | 0.050 | 1/6 | n/a&sup1; |
| control_iid_powerlaw | inconclusive | n/a | n/a | n/a | n/a | 17 | 0 (n/a) | -3.52 | -3.58 | 0.300 | 6/6 | n/a |
| control_chain_random | inconclusive | n/a | n/a | n/a | n/a | 17 | 0 (n/a) | -2.58 | -2.62 | 0.350 | 1/6 | n/a |
| control_slots | inconclusive | n/a | n/a | n/a | n/a | 15 | 0 (n/a) | -2.31 | -2.43 | 0.150 | 2/6 | n/a |

&sup1; Not applicable: polyvalent signs have no single true value. The runner
now reports this case as not applicable.

Column notes: *sign acc* is the share of phonetic sign types given a correct
value; *token acc* weights by frequency. *Determined* counts signs whose value
beats every single reassignment and every pairwise swap by at least 3 nats,
with the accuracy of those signs in brackets. *Null mean* is the held-out fit
of the same solver on bigram-preserving surrogates of the cipher. *True-key
gap* is evaluator-side: positive means the model prefers the true key and the
search missed it; zero or negative means search is not the bottleneck.

## What this shows

- **Easy alphabetic scripts are solved** with or without homophony and with 10%
  missing signs and 2% transcription errors, well above the frequency-rank
  baseline (which collapses to 0.03 under homophony).
- **Negative controls come out inconclusive.** All three non-linguistic
  controls (power-law i.i.d., random sparse chain, positional slots) fail to
  beat the null.
- **Small corpora degrade honestly.** With 25 inscriptions, the 13 signs marked
  determined are all correct and the 4 wrong signs are among those flagged as
  underdetermined. With 8 inscriptions the verdict drops to partial.
- **The abjad case** gets every frequent sign right; the one error is a rare sign.

## Known failures (open work)

1. **Null choice matters.** A first version used an order-destroying null
   (global shuffle). Two of the three non-linguistic controls then passed,
   because any sequential regularity beats a shuffle. The null now preserves
   first-order structure. This is the single most important lesson so far: a
   null must keep every kind of structure that is not the claim being tested.
2. **Margins are overconfident without word dividers.** In
   `alphabetic_no_dividers` all 17 signs are marked determined but 6 are wrong
   (rare signs; token accuracy 0.91). The found key is within 1.7 nats of the
   true key over the whole dev set, so the error is a near-equivalent
   multi-sign permutation that single changes and pairwise swaps do not test.
   Needed: cycle-aware margins, or margins estimated from resampled dev sets.
3. **Syllabic search is not converged.** Only one restart in six reaches the
   best score and the model prefers the true key by 94 nats: this is a search
   failure, not an identifiability limit. Needed: better initialisation (for
   example from consonant/vowel grid structure), longer schedules, or
   restarts seeded from partial solutions.
4. **Polyvalence is not modelled.** Keys assign one value per sign. The
   syllabic polyvalent case is therefore partial by construction.
