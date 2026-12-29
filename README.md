# glyphognosis

A computational research environment for analysing writing systems and
testing decipherment hypotheses under blind, reproducible conditions.

The aim is not to teach software what inscriptions mean, but to build tools
that can discover structure, propose competing explanations, test them on
held-out evidence, and say plainly when the evidence is not enough.

## Status

Version 0.21. What works today:

- **Corpus layer**: a universal inscription schema (nested segments, explicit
  reading orders, damaged/missing/uncertain signs, alternatives, spatial boxes,
  provenance, licensing), lossless JSON import/export, JSONL and plain-text
  import, validation, duplicate and near-duplicate detection, neutral sign IDs,
  blinding, and leakage-safe grouped splits.
- **Statistics**: n-grams, entropies, conditional entropy, mutual information,
  transition matrices, positional profiles, repeated sequences, bootstrap
  intervals, and seven surrogate baselines with corrected empirical p-values.
- **Synthetic benchmarks**: freshly generated artificial languages written in
  alphabetic, abjad or syllabic scripts, with configurable homophony,
  polyvalence, logograms, numerals, damage, transcription errors and missing
  word dividers, plus non-linguistic negative controls.
- **Blind experiments**: an isolated evaluator, a substitution solver
  (simulated annealing over a unit language model), frequency and random
  baselines, a surrogate null distribution, per-sign evidence margins, and
  verdicts that can be *inconclusive*. A wrong reference language is caught
  by comparing it with decoy languages built from its own text.
- **Script-type detection**: from the signs alone, an estimate of whether a
  corpus is alphabetic, consonant-only, syllabic, mixed logo-syllabic,
  logographic or not language at all, with calibrated probabilities and an
  *undetermined* answer when unsure. With a candidate language, the solver can
  also choose the spelling convention itself (`--infer-orthography`), or
  answer that none of the conventions it knows fits. Since 0.10 a spelling is
  a point in one general family (sound mergers and losses, which consonants
  are written before a consonant, final and doubled consonants, vowel
  sequences, glides). An experimental search infers that point from the cipher
  (`spelling_search`, off by default: on held-out tests it still claims wrong
  readings in some cases; see docs/BENCHMARKS.md).
  Both are trained and tested on synthetic scripts only; see
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for where they fail.

Since 0.11 a sign may be read as a *word-sign* (a whole word with no sound
value), so scripts that mix word-signs with sound signs can be read.

How much text each kind of script needs (sign tokens, from a frozen held-out
set): about 250 to read an alphabetic script and 1,000 a consonantal one or a
syllabary when the language is known. A script with a few hundred word-signs
and word dividers is recognised and starts to be read at about 2,000 tokens
(every seed at 2,000, two of three above). Since 0.12 texts of one to three
words without dividers are read too: a script with 50 to 100 word-signs from
about 8,000 tokens; one with 200 to 300 starts to be read at 2,000 (every seed
at 2,000 and 16,000, two of three at 4,000 and 8,000); a plain syllabary in such texts from about
8,000 (docs/BENCHMARKS.md). Since 0.13 the search weighs every value of a
sign at once, so syllabaries with large sign inventories (about 75 to 120
signs) are read far more often: with word dividers every seed from 8,000
tokens (0.12: not reached), and the right kind of spelling is chosen in every
held-out run. Since 0.14 the search can change a whole recurring run of signs
at once, so independent searches agree on small corpora: on a new held-out set
such large syllabaries got a complete reading in every case run from 2,000
tokens, and in 11 of 16 at 500 and 1,000. Since 0.15 signs seen only once or
twice are read with whole words of the reference: 82% right on a new held-out
set of 500 to 2,000 tokens (0.14: 66%), and half of them can be claimed (438
claims, all right). When only a relative of the language is known, half
of the cases are read (36 of 70 cases of the latest held-out set, at 1,000 and 2,000
tokens). Since 0.19 such a reading is trusted if words of the relative
occur in text held out from it, or if it adds information and most of its signs are
settled. Since 0.20 a reading in the wrong kind of spelling, such as a syllabary read as
consonants only, is caught by its signs: those given the same sound are not interchangeable.
2.0% of the claims made with a relative were wrong (0.19: 6.8%). Since 0.21 the text is then
read again in the other kinds of spelling: 16 of 21 such second readings were complete on a new
held-out set, though in ordinary use a second reading is rarely needed.

Historical corpora are not included. See [docs/ROADMAP.md](docs/ROADMAP.md).
Results count only on held-out cases, frozen before the change they judge:
see [docs/EVALUATION.md](docs/EVALUATION.md) and [docs/AUDIT.md](docs/AUDIT.md).

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest
```

Requires Python 3.10+, NumPy and SciPy.

## Quick start

```bash
# a synthetic corpus (ground truth is written to a separate file)
glyphognosis synth out/synth --n 400 --seed 1

glyphognosis validate out/synth/corpus.json
glyphognosis stats out/synth/corpus.json --baselines 100
glyphognosis repeats out/synth/corpus.json
glyphognosis classify out/synth/corpus.json      # script type, no language needed

# a complete blind experiment: generate, blind, split, solve, test against null, evaluate
glyphognosis experiment out/run1 --seed 1

# the same pipeline on a non-linguistic control should come out inconclusive
glyphognosis experiment out/control --seed 1 --control iid_powerlaw

# withhold the spelling convention: the solver must choose it
glyphognosis experiment out/run2 --seed 1 --orthography abjad --infer-orthography
```

Your own data: write a corpus in the JSON schema (see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)) or as plain text, one
inscription per line:

```
INS0001	G001 G024 | G017? G001 [?] G039
```

`|` is a word divider, `?` an uncertain sign, `#` a damaged sign, `[?]` a
missing sign and `X` an unreadable one. See `examples/`.

## Reading the results

Each experiment writes `results/report.md` and `results/metrics.json`.

- **Verdict** is `inconclusive`, `partial` or `consistent`. A consistent
  verdict means the key predicts held-out text in the reference language far
  better than keys fitted to order-destroyed surrogates, and that independent
  search restarts agree. It is not a decipherment.
- **Underdetermined signs** are those whose assigned value is preferred over
  the next best by less than the margin threshold. Treat their values as open.
- **Scores** are log-likelihoods per event, not probabilities.

## Repository rules

- No personal names, personal information, local paths or credentials.
- No texts later than the 1930s are quoted or cited.
- No copyrighted datasets. Historical corpora stay in a local, git-ignored
  `data/` directory and are never committed.

## Licence

MIT. See [LICENSE](LICENSE).
