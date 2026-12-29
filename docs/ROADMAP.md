# Roadmap and acceptance criteria

Each milestone is admitted only when the previous one passes its criteria.
Criteria are checked by automated tests or by the benchmark scripts, and the
results are logged in [BENCHMARKS.md](BENCHMARKS.md).

## M1. Corpus foundation (done)

- Schema with nested segments, reading orders, token status, spatial boxes, groups, provenance.
- Lossless JSON round trip, JSONL and plain-text import, text export.
- Validation, exact and near-duplicate detection, neutral relabelling, blinding, grouped splits.

**Acceptance:** round trip is byte-stable and object-equal on a fixture that
exercises every field; validation catches duplicate IDs, bad reading orders,
bad date ranges and unknown signs; blinding removes all metadata strings;
grouped splits never separate a group. *(tests/test_corpus.py)*

## M2. Statistics (done)

- Counts, entropies, conditional entropy, mutual information, transitions,
  positions, repeats, rank-frequency slope, bootstrap intervals.
- Five surrogate baselines, empirical p-values, step-down adjustment.

**Acceptance:** known-value checks (uniform, constant, deterministic chain);
n-grams never cross lacunae; identical seeds give identical results;
structured sequences differ from their shuffles. *(tests/test_stats.py)*

## M3. Synthetic generator and blind substitution experiments (done, first version)

- Seeded synthetic languages and scripts (alphabetic, abjad, CV syllabary),
  homophony, polyvalence, logograms, numerals, damage, errors, no dividers,
  non-linguistic controls.
- Isolated evaluator, grouped splits, annealing solver, frequency and random
  baselines, surrogate null, per-sign margins, verdict rules, reports.

**Acceptance:**
- generation is deterministic; truth agrees with the written signs;
- solver code cannot import truth (static test); solver inputs contain no truth;
- on the easy alphabetic benchmark the solver reaches at least 0.9 sign
  accuracy and beats the frequency baseline;
- signs reported as determined are at least 95% correct;
- non-linguistic controls come out inconclusive;
- too few null runs can never yield a positive verdict.

## M4. Evidence sweeps (in progress)

- Sweep corpus size, damage, homophony and divider loss; plot accuracy,
  verdict and margin calibration against each. Find the minimum corpus at
  which each script type becomes decidable.
- Calibrate margins: the fraction of correct signs per margin bin.
- Add abjad and syllabic benchmarks to the regression suite with targets.

**Acceptance:** curves are reproducible from one command; margin bins are
monotone in accuracy; controls stay inconclusive at every size.

Status (0.4.0): size, control and language-distance sweeps are done
(BENCHMARKS.md). Controls and unrelated languages stay inconclusive at every
size; close relatives are accepted; held-out margins are calibrated within a
few percent. Open: damage, homophony and reference-sample-size sweeps.

Status (0.10.1, `text-requirements-v1`): the minimum corpus per script family
is measured on a frozen held-out set (BENCHMARKS.md, "How much text each script
family needs"). Script type: 125 tokens for alphabetic, consonantal and
word-sign scripts, about 2,000 for a large logo-syllabic script and 4,000 when
its texts are very short. Reading with the right language: 250 tokens
(alphabetic), 1,000 (consonantal), 4,000 (syllabic). Large logo-syllabic
scripts are not read at any size up to about 20,000 tokens: the limit is the
handling of word-signs, not the amount of text.

Status (0.11.0, same frozen set): a sign may be read as a word-sign. Large
logo-syllabic scripts with word dividers are read and claimed from about 2,000
tokens (two of three seeds above that); claimed sound signs 98.6% right; all
controls claim nothing. Very short texts without dividers are still not read.

Status (0.12.0, frozen set `short-undivided-v1`): texts of one to three words
without dividers. The null now keeps every sign pair exactly (it was out of
reach for even the true reading on such text) and the search assigns frequent
signs first. Scripts with 50 to 100 word-signs pass 15 of 18 runs (0.11: 10),
every seed from 8,000 tokens; with 200 to 300 word-signs 11 of 18 (0.11: 5).
Controls claim nothing. Open: the choice between a syllabary and its
consonant-only reading (one run read a syllabary as consonants only and
claimed consonants).

Status (0.13.0, frozen set `spelling-choice-v1`): the syllabary read as
consonants only was a search failure (the syllable search stopped far below
the true key, the consonant-only search did not). New heat-bath search, and
the null and decoy tests now compare equal search budgets. No wrong kind of
spelling before or after on the new set; syllabaries of 15 to 20 consonants
pass 10 of 15 runs (0.12: 5) with dividers and 8 of 15 (0.12: 4) in short
undivided texts; claims 99.7% right; controls claim nothing. Open: large
syllabaries in short texts below about 4,000 tokens; restarts still end far
apart on small corpora, so many such readings stay *partial*.

Status (0.14.0, frozen set `small-corpora-v1`): restarts disagreed because the
signs of a frequent word were wrong together, which no move of one sign can
undo; the search now also redraws whole recurring runs of signs. Complete
readings (restarts agree, claims right) of syllabaries of 15 to 20 consonants
from 500 to 4,000 tokens: 13 of 16 with dividers (0.13: 8), 14 of 16 in short
undivided texts (0.13: 3); claims 2,241 of 2,242 right; controls claim nothing.
Open: signs seen once or twice are read right only three times in four.

Status (0.15.0, frozen set `rare-signs-v1`): once the verdict stands, every
sign is read again with whole words of the reference, averaged over sampled
keys. Signs seen once or twice, corpora of 500 to 2,000 tokens: 82% read right
(0.14: 66%), 438 of 875 claimed, all right (0.14: 53). Complete readings 56 of
61 (0.14: 46); controls claim nothing. Open: claims through a related language
are right only 96% of the time; the verdict's own tests do not use words yet.

Status (0.16.0, frozen set `related-languages-v1`): a reference that lacks many
of the cipher's words is read as a relative: words coined once, merged sounds,
regular sound changes. The targets were missed: complete readings 29 of 60
(0.15: 30), claims 92% right (0.15: 88.5%; target 97%). Two thirds of the
wrong claims come from choosing the wrong kind of spelling. Controls claim
nothing. Open: spelling choice with a relative; sound changes that merge too
many sounds.

Status (0.17.0, frozen set `related-languages-v2`): the kind of spelling is
chosen with the model of related languages, and sound changes are checked on
the whole cipher. Complete readings through a relative 27 of 60, as with 0.16;
claims 97.6% right (0.16: 98.0%); signs read right 74% (71%); wrong kind of
spelling 2 of 60 (3). The goal of more complete readings was missed. Controls
claim nothing. Open: the reading test does not use the model of related
languages and refuses some good readings.

Status (0.18.0, frozen set `related-languages-v3`): a reading through a relative
has to put the reference's words into held-out text. Claims 97.5% right (0.17:
96.0%), but complete readings stay at 38 of 90, because about as many right
readings are newly refused as newly accepted. Controls claim nothing.

Status (0.19.0, frozen set `related-languages-v4`): either reading test is enough,
the older one only if most signs are settled, and claims need a higher probability.
Complete readings 45 of 90 (0.18: 37), right readings without a claim 3 of 49 (9),
claims 96.9% right (96.2%; target 97%, missed). Controls claim nothing. Open: a wrong
kind of spelling that passes every test; readings with too few signs right.

Status (0.20.0, frozen set `mistaken-spelling-v1`): a reading whose signs keep apart what
its kind of spelling leaves out is refused. With the true kind of spelling withheld, claims fall
from 108 to 0; through a relative 98.0% of claims are right (0.19: 93.2%). No complete
reading is lost and controls claim nothing. All targets met. Open: a refused reading
of this sort often has the right consonants, which could start the search for the syllables;
readings with too few signs right.

Status (0.21.0, frozen set `second-look-v1`): after such a refusal the text is read again in the other
kinds of spelling. 16 of 21 second readings are complete, 97.9% of claims right, controls claim nothing.
All targets met. The refused consonants gave the search no useful start. Open: readings through
a relative with too few signs right. There the score often prefers a wrong key to the true one, and
sampling from the true key sometimes finds a much more probable reading than the search did.

## M5. Unknown script type and spelling (blind levels 2 and 3)

- Cipher-side likelihood that is comparable across script types and spelling conventions.
- Model selection across alphabetic, abjad and syllabic hypotheses, with an explicit
  "none of these" outcome.
- Multiple candidate reference languages (synthetic families with controlled
  relatedness) and an explicit unknown-language model. Done in part: derived
  languages, decoy-language test, unknown-language comparison (0.4.0).
- Regular sound-correspondence modelling, so distant relatives can be read
  and not only recognised.

**Acceptance:** correct script type on synthetic sweeps above a pre-set
accuracy; language identification returns "unknown" when the true language is
withheld from the candidates.

Status (0.7.0): script type from signs alone (six classes, calibrated,
declines when unsure or when a corpus is unlike its training data, tested on
stress sets fixed in advance) and spelling-convention choice with a candidate
language, including a "none of these" answer, are in place (BENCHMARKS.md).
Open: frequent declines on small corpora; many interchangeable signs still
confound sound scripts; damaged non-linguistic controls untested; only four
conventions are tried; nothing is calibrated on real scripts.

## M6. Mixed systems and morphology

- Mixture keys: polyvalent signs, logograms, determinatives, numerals, with a
  description-length penalty. Done in part (0.11): a sign may be a word-sign
  with no sound value; which word it writes is not inferred.
- Unsupervised segmentation when dividers are absent; suffix-paradigm grids
  inferred from sign co-variation, without assuming a language.
- Reading-direction inference from positional asymmetries.

## M7. Historical benchmarks

Decided policy: this repository does not quote, cite or redistribute texts
later than the 1930s and names no individuals, so historical corpora are local
data only. The engine provides importers; corpora live in a git-ignored
`data/` directory on the user's machine and are never committed or cited.
Benchmark scripts read from `data/` if present and skip otherwise, and reports
refer to each corpus by a neutral local label.

Order of scripts follows the brief: simpler alphabetic and syllabic systems
first, then the first major syllabic benchmark, then complex logosyllabic
systems with spatial blocks.

Status (0.7.x): a harness for local real corpora is in place
(`corpus/importers.py`, `experiments/real.py`, `benchmarks/real_scripts.py`):
transliterated or running text to neutral sign IDs with the readings kept as
evaluator-only truth, the script-type test, and blind decipherment against a
real reference text (written units, or phonemes with the spelling withheld).
Data and results stay in the git-ignored `data/` folder; reports use neutral
labels.

## M8. Undeciphered targets

Only after M7 shows that the pipeline recovers known systems under blind
conditions and returns inconclusive verdicts where it should. Outputs are
structural findings (sign classes, positional constraints, formulas, numeral
candidates, linguistic vs non-linguistic model comparison), each with its
null and its evidence-sufficiency estimate from the M4 curves.

## Later

Workstation interface (corpus browser, sign catalogue, statistics and
hypothesis laboratories, experiment dashboard, notebook), glyph image
recognition, plugin interfaces, collaboration and export formats.
