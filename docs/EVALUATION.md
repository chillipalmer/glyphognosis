# Evaluation protocol

The decoder is meant for scripts nobody can read, so the only results that
count are on cases it was not shaped on. Four rules, in force from 0.10:

## 1. Development and held-out cases are separate

- **Development cases** may be looked at as often as needed while designing:
  synthetic seeds below 900000, the sweeps in `benchmarks/sweep.py`, unit
  tests, and real corpora not marked as held out.
- **Held-out cases** are never used to design or tune anything: synthetic
  frozen sets (seeds 900000 and up) and real corpora marked
  `"role": "heldout"` in the local manifest. Using one to tune spends it; a
  new set must then be drawn.

## 2. Test sets are frozen before the change they judge

```bash
python benchmarks/frozen.py draw NAME       # writes benchmarks/frozen/NAME.json (never overwrites)
python benchmarks/frozen.py register NAME   # records its SHA-256 in benchmarks/frozen/REGISTRY.json
git commit ...                              # before the change is written
```

A set's file holds its cases, its run settings and its pass rule for every
case. `frozen.py run` refuses a set whose bytes no longer match the
registered hash. A local real-corpus manifest is frozen the same way: its
SHA-256 is added to the registry, and `real_scripts.py --heldout NAME`
refuses any other manifest.

## 3. Run once, before and after

Each frozen set is run on the code before the change and once on the code
after it. Both tables go into BENCHMARKS.md. A second "after" run is only
allowed to fix a crash, and the crash is reported.

## 4. Every result is reported

`frozen.py run` writes every case to `result.json` and `result.md`:
failures, crashes (as failures) and cases that pass. Real held-out runs are
appended to `heldout_log.jsonl`. Summaries quote the pass count over all
cases, never over a subset.

## Scoring readings when the spelling merges or loses sounds

When the solver infers that two sounds are written alike, its value for a
sign stands for both. Each value is expanded to the reference-stage
syllables or letters it can stand for, on both sides. A sign counts as right
if the solver's set is non-empty and inside the true set: missing a merger
is not penalised, merging sounds that the script keeps apart is (so merging
everything cannot make every sign right). The exact-match accuracy is
reported next to it.
