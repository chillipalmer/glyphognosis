# Architecture

This document describes the design of the computational foundation, the data
schemas, and the reasoning behind them. Planned work and acceptance criteria
are in [ROADMAP.md](ROADMAP.md); measured results are in
[BENCHMARKS.md](BENCHMARKS.md).

## Principles

1. **Discover, do not encode.** No historical reading, sign value or language
   assignment is hard-coded. Methods are generic; historical corpora are data.
2. **Every claim has a null.** A statistic or a fit is reported next to the
   same quantity computed on surrogate data that lacks the structure in question.
3. **Ground truth is physically separated.** Solvers read one directory;
   evaluators read another. A static test enforces the import boundary.
4. **Inconclusive is a valid outcome.** Verdicts are gated on held-out fit beating
   a null *and* on search convergence; per-sign margins mark what the data cannot decide.
5. **Scores are named, not dressed up.** No score is called a probability unless
   it has been calibrated. Each score carries a written definition.
6. **Reproducible by construction.** Seeds are explicit and derived from named
   streams; corpora are content-hashed; every run writes its full configuration.

## Package layout

```
src/glyphognosis/
  corpus/        schema, import/export, validation, de-duplication, blinding, splits
  stats/         n-grams, entropies, positional and repetition analysis, surrogates
  spelling.py    spelling conventions (phonemes -> written units); shared by generator and solver
  synth/         synthetic languages, synthetic scripts, controls
  classify/      script-type features, classifier, synthetic training sets
  decipher/      unit language model, substitution solver, per-sign margins
  hypotheses/    hypothesis and evidence records
  experiments/   runner (orchestration), solver_phase (blind side), evaluator (truth side)
  cli.py         headless command-line entry point
tests/           unit, property and end-to-end tests
docs/            this file, roadmap, benchmark log
```

The engine has no UI dependency. A future workstation interface (FastAPI +
TypeScript, per the provisional stack) would call the same modules.

## Corpus schema

A corpus is a JSON document (`schema_version` 0.1.0):

```json
{
  "schema_version": "0.1.0",
  "corpus_id": "experimental_corpus",
  "provenance": {"source": "...", "license": "..."},
  "catalogue": [{"sign_id": "G001"}, {"sign_id": "G002", "allograph_of": "G001"}],
  "inscriptions": [
    {
      "inscription_id": "INS0001",
      "corpus_id": "experimental_corpus",
      "original_transcription": "verbatim source text, never rewritten",
      "reading_direction": "unknown",
      "segments": [
        {"kind": "word", "tokens": ["G001", {"sign": "G024", "status": "uncertain", "alternatives": ["G025"]}],
         "divider_after": true},
        {"kind": "block", "reading_order": [1, 0], "children": [
          {"kind": "sub", "tokens": [{"sign": null, "status": "missing"}]},
          {"kind": "sub", "tokens": [{"sign": "G017", "status": "damaged", "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}]}
        ]}
      ],
      "object_type": null, "material": null, "findspot": null, "site": null,
      "date_range": null, "source": null, "license": null, "group": null
    }
  ]
}
```

* **Tokens** carry a status (`certain`, `uncertain`, `damaged`, `missing`,
  `unreadable`), alternative sign IDs, orientation, a bounding box and a
  ligature flag. A bare string is shorthand for a certain sign.
* **Segments** nest (lines, words, glyph blocks, fields) and may declare an
  explicit `reading_order`, so non-linear layouts are representable. Linear
  statistics use `Inscription.sequence()`, which applies those orders.
* **`group`** names a formula family, object cluster or site. Splits never
  separate a group.
* **Unknown keys** at any level are kept in `extra` and written back, so
  import/export is lossless (tested).
* The brief's flat example record (`"signs": [...]`) is accepted on import.
* Sign values are **not** part of the catalogue. Values belong to hypotheses.

Plain-text import is also supported: one inscription per line, optional
`ID<TAB>` prefix, `|` for a word divider, `G012?` uncertain, `G012#` damaged,
`[?]` missing, `X` unreadable.

## Statistics

`stats.core` computes unigram and n-gram counts (never across a lacuna or an
inscription edge), entropy with optional first-order bias correction,
block entropies, conditional entropy (from context-wise next-sign
distributions, so never negative), adjacent mutual information, pointwise
association, transition matrices, positional profiles that distinguish true
edges from lacuna edges, maximal repeated sequences, rank-frequency slope,
and inscription-level bootstrap intervals.

`stats.baselines` provides five surrogates, each destroying one kind of
structure: within-inscription shuffle, global shuffle, i.i.d. from unigram
frequencies, i.i.d. uniform, and a fitted first-order chain. Comparisons
return empirical two-sided p-values with the +1 correction, and a step-down
family-wise adjustment for multiple statistics.

## Synthetic benchmarks

`synth.language` builds a fresh artificial language from a seed: phoneme
inventory with skewed frequencies, syllable shapes, a power-law lexicon, a
suffix paradigm, word classes with a class-transition chain, and optional
recurring formulas. Because it is new, no pretrained model can have seen it.

`synth.orthography` turns phonemes into written units: alphabetic, abjad, or a
CV syllabary that drops or echo-writes codas, or follows a mixed "cluster"
rule (continuant codas before a consonant left out, other cluster consonants
written with the next vowel, final consonants left out, doubled consonants
written once, optional diphthong offglides left out and glides written in
hiatus). The cluster rule is used when the convention is given
(`syllabic_cv/cluster`); it is not among the conventions the solver infers. `synth.script` assigns signs to
units with optional homophony, polyvalence, logograms, numerals, damage,
transcription errors, missing word dividers and right-to-left storage, and
returns the ground truth as a separate object. `control_corpus` produces
non-linguistic controls (power-law i.i.d., random sparse chain, positional slots).

## Blind experiment protocol

```
run/
  config.json
  solver_input/   dev.json, val.json, params.json, and either reference_text.json
                  (convention given) or reference_phonemes.json (convention withheld)
  evaluator/      truth.json, test.json, split.json
  results/        solver_output.json, metrics.json, report.md
```

1. Generate the corpus and truth.
2. Blind: random neutral sign IDs, shuffled neutral inscription IDs, metadata
   stripped. The key goes to `evaluator/`.
3. Split dev/val/test by groups, where groups are the union of explicit group
   labels and near-duplicate clusters (k-shingle overlap). Test goes to
   `evaluator/` and is not read by the solver.
4. The solver phase reads only `solver_input/`. It fits keys on dev with
   simulated annealing (many restarts), scores them on val, computes per-sign
   margins on val (single reassignments and pairwise swaps), and repeats the full
   procedure on surrogates of the cipher to obtain a null distribution. The
   default surrogate is a first-order chain with start and end states, so it
   keeps bigram structure and what happens at the edges of each word or
   inscription; sequential or positional regularity alone cannot pass.
5. The solver then tests the language itself against *decoy languages*. Each
   decoy is built from the candidate's own reference text: same units, same
   word-internal sound patterns up to pairs of units, same word frequencies,
   word order and text lengths, but every word replaced (consistently) by an
   invented one. Each decoy goes through the same solver. The surrogate null
   asks "is there structure here?"; the decoy test asks "is it this
   language's vocabulary?". A wrong language passes the first and fails the
   second (see BENCHMARKS.md).
   The solver also reports, without gating on it, a comparison with an
   *unknown-language model* (an n-gram model of the signs fitted on dev). That
   comparison was the gate in 0.3.0; it loses power as the corpus grows,
   because the model of the signs improves with more text.
6. The evaluator scores every hypothesis and both baselines against truth.

### Withheld spelling convention (blind level 2)

With `infer_orthography`, the solver receives the candidate language as
phonemes plus its vowel inventory, not as written units. For each hypothesis
(alphabetic, consonant-only, CV syllabary with closing consonants dropped or
written with an echo vowel) it spells the reference text, fits a key on dev,
and scores val. The score is log P(cipher signs), the probability of the same
held-out sign sequence under each hypothesis, so totals are comparable. A
paired bootstrap over held-out units decides whether the best beats the
runner-up; if not, the convention is reported as undetermined (the best is
still used downstream, and the report says so). The true-convention reference
text is written to `evaluator/` only.

Fitting best is not enough to be accepted. Taking the conventions in order of
held-out fit, each is screened: spelled that way, the candidate language must
beat its decoy languages *and* the fit must beat the surrogate null (both at
alpha). The first convention to pass is chosen. If none passes, the answer is
**none of these**, and the verdict is inconclusive with that reason. The
screens stop as soon as a test can no longer pass (with 19 runs and alpha
0.05, at the first decoy or surrogate that does as well), so a wrong
convention usually costs one or two extra fits. Both screens are needed: a
word-sign script read as a syllabary can beat the decoys, because its signs
still follow the language's words, yet it fails the null.

### Script type without a language

`classify/` estimates script type from the signs alone, for corpora with no
candidate language. Features are language-free: inventory size and its growth
with corpus size, hapax share, entropies, rank-frequency slope, word lengths
and their spread (when dividers exist), repeated pairs, how the sign
distribution at word edges differs from the overall one, signs confined to
one edge (word signs followed by endings), and an *alternation split* (the
two-class division of the signs that maximises how often adjacent signs fall
in different classes, as vowels and consonants alternate). Edge features are
direction-free, since reading order may be unknown.

The model is an average of five small networks (one hidden layer), each
trained on a bootstrap resample of synthetic corpora of six kinds
(alphabetic, consonant-only, syllabic, mixed logo-syllabic, logographic,
non-linguistic controls) with randomised language and script parameters,
degradation and writing conventions (`classify/training.py`, "robust2"). One
temperature is fitted on separate calibration languages. The classifier
answers *undetermined* (with the candidates) when its top probability is
below 0.8, or when the corpus lies far from all calibration corpora in
feature space. Stress sets with conditions never varied in training are
fixed before each training run and evaluated once (BENCHMARKS.md). These
probabilities are calibrated on synthetic scripts only; nothing yet shows
they transfer to real corpora.

### Verdict rules

| Verdict | Condition |
|---|---|
| inconclusive | held-out fit does not beat the surrogate null at alpha (or too few null runs to reach alpha), **or** the reference language does not fit held-out text better than its decoy languages at alpha |
| partial | beats the null and the decoys, but the reading adds no information to a model of the signs alone (cross-fitted mixture gain not above zero, or mixture weight below 0.1), or fewer than two restarts reached the best score after the adaptive extra restarts, or equally good restarts disagree on signs covering more than 20% of the text (since 0.11 weighted by tokens); in every case all sign values are withheld |
| consistent | beats the null and equally good restarts agree |

Any verdict other than inconclusive also lists underdetermined signs: those
whose assigned value beats the best alternative (any single reassignment or
pairwise swap) by less than the margin threshold (default 3 nats, measured on
held-out val; margins measured on the fitting data are inflated by the fit).
An inconclusive verdict marks every sign underdetermined.
Longer permutation cycles are not yet tested, so margins can be overconfident
(see BENCHMARKS.md). "Consistent" means predictive consistency
with the reference language; it is never reported as a decipherment.

### Scoring a key

A key is scored by the log-likelihood of the *cipher*, not only of the decoded
text: log P(decoded units) under the reference language model plus
log P(signs | units), where P(sign | unit) is the share of a unit's tokens
written with that sign (fitted on dev; smoothed when applied to val). The
second term charges a key for spreading one unit over many signs. Without it,
a many-to-one key can map every sign onto the two or three units whose strings
the language model finds most predictable, and outscore the true key; the
first sweep found exactly this. Held-out scores and margins always use
probabilities fitted on dev only.

### Word-signs (0.11)

A sign may also be given the value *word-sign*: it writes a word (or part of
one) as a whole and has no sound value. Nothing is assumed about which words
are written so, how many word-signs there are, or how often they are used;
the option is open to every script and every spelling hypothesis, and to the
null and decoy fits as well. The cipher is then scored as a mixture:

- each event (sign token or boundary) is a word-sign with probability pi,
  otherwise a sound unit or boundary predicted by the language model;
- which word-sign it is: the share of word-sign tokens written with that sign
  (the channel term, as for sound units);
- a word-sign ends the stretch of sound units before it, which pays the
  language model's probability of a word end there, so a word-sign inside a
  run of sounds is not free; the next stretch starts as from a word start.
  Without word dividers the model of whole texts does not know word edges, so
  these two edges are scored by a model of single words of the same reference;
- after a word-sign the word ends with probability q, otherwise it goes on.

pi and q are maximum-likelihood estimates on dev (smoothed on val), so a key
without word-signs scores exactly as before. q matters: with the word end
after a word-sign free, reading *every* sign as a word-sign (a model of sign
frequencies alone) fitted scrambled copies of the cipher as well as real text,
and real logo-syllabic corpora failed the null.

Two gates changed with it, both general:

- The reading test leaves out held-out units whose every sign is read as a
  word-sign: there the reading says nothing about sounds, and both models only
  differ in how they model sign frequencies. The choice depends on the key
  (fitted on dev), not on how either model predicts the unit.
- Restart agreement is weighted by tokens: the share of the text whose reading
  equally good restarts agree on. A script with a few hundred rare word-signs,
  each seen once or twice, otherwise never passed, however stable the reading
  of its text. Per-sign margins still guard every claim.

A word-sign claim says only "this sign has no sound value"; which word it
writes is not inferred. The evaluator counts word-signs given a sound value
and claimed as wrong claims, separately from the reading accuracy (which
covers sound signs only).

### Null surrogates (0.11)

The null fits one surrogate of the whole cipher (dev and val together) and
cuts it back into dev and val, so that the two halves share one distribution
as the real ones do. Before 0.11 each half had its own surrogate, fitted on
that half alone; on corpora with a few hundred signs the val surrogate then
followed its own sparse chain, which a key fitted on dev predicts badly, and
non-language controls beat their null (development cases; set
`null_pooled: false` for the old behaviour).

### Null surrogates (0.12): exact sign pairs

Since 0.12 the null shuffles each half (dev, val) on its own with a
pair-preserving shuffle (`pairs_exact`): a random path through exactly the
sign pairs of that half, each used as often as in the text, with the same
run starts and ends. The held-out surrogate then has exactly the sign pairs of
the real held-out text, so it is exactly as new to a key fitted on dev as the
real text is. The chain surrogates sample pairs *with replacement* from the
fitted chain, which makes sparse text more repetitive than it is. On short
texts with many rare signs (development cases, one to three words per text, no
dividers), 14% of held-out sign pairs were unseen in dev in the chain
surrogate against 36% in the real text, and even the *true* reading scored
below every surrogate: no reading of such a corpus could pass. With word
dividers the two kinds of surrogate differ little (about 4% and 6%).
`null_kind: chain1_edges` gives the behaviour before 0.12.

### Frequent signs first (0.12)

When word-signs are allowed and a script has more signs than the language
model has units, each restart of the search first assigns only the most
frequent signs (as many as there are units) and holds every other sign as a
word-sign; then twice as many signs are free, and so on until all are. Later
stages start from the previous key at a low temperature (1/30 of the first)
and half the iterations. With every sign free from the start, rare signs
(in a script with hundreds of signs, mostly word-signs seen once or twice)
took sound values early and drew the search into readings much worse than the
true one, by score as well as accuracy. The order in which signs are searched
is the only change; the score is the same, and it applies to every script,
spelling hypothesis, null fit and decoy fit alike.

### Heat-bath search (0.13)

Each step of the search now gives one sign a value drawn from *all* its
values (every unit, and word-sign where allowed), with probability in
proportion to exp(change in score / temperature), the other signs held fixed.
Signs are visited in random order, sweep after sweep, on the same falling
temperature schedule. Up to 0.12 a step proposed one random value (or a swap
of two signs' values) and accepted or rejected it. A heat-bath step costs
about six proposal steps, so it gets a sixth of the steps
(`heat_bath_share`); the time spent is about the same. The score is
unchanged.

Why: in a syllabary of a hundred values, a sign was offered its right value
about once in a hundred steps, and in a small corpus most of those offers
came while other signs were still wrong. On development cases (syllabaries
of 80 to 120 signs, under 1,000 tokens to fit) the proposal search stopped at
keys reading about a sixth of the signs right and scoring far below the true
key; the consonant-only reading, with five times fewer values, was searched
better and fitted held-out text better, so the wrong kind of spelling was
chosen. Nothing here depends on the script. `moves: proposals` gives the
search before 0.13.

### Equal search on both sides of a test (0.13)

The null and decoy tests compare the cipher's held-out score with the scores
of the same pipeline on shuffled copies and decoy languages. Each comparison
fit gets half the restarts and no extra restarts; the cipher's own fit gets up
to three times the restarts when they disagree. Since 0.13 the cipher's score
in these two tests is that of the best of its first restarts, as many as each
comparison fit gets (`matched_search`); the reading itself still comes from
all restarts. When restarts end far apart, the extra restarts alone could lift
the cipher above every comparison: on a development control (a random sign
chain, no language), the consonant-only reading beat all 19 shuffled copies
and all 19 decoy languages by under 0.01 nats per event. With equal search it
does not.

### Run moves (0.14)

Every tenth step of the heat-bath search redraws a whole run of signs instead
of one sign (`run_moves`, class `RunMoves`). The run is two to four signs that
stand together at least twice in the cipher, picked in proportion to its
repetitions. Its options are the reference's 1,000 most frequent runs of the
same length, plus the present values, and one is drawn with probability in
proportion to exp(change in score / temperature), the other signs held fixed.
The score is unchanged, and null and decoy fits get the same moves (with the
runs of their own reference).

Why: the signs of a frequent word support each other. Once a frequent word is
read as a wrong word, putting any one of its signs right leaves that sign
among wrong neighbours and scores far worse, so moves of one sign cannot leave
such a reading at low temperature. This is where most restarts ended on
development cases of syllabaries of 80 to 110 signs: 85% to 95% of the signs
right, the three or four signs of one or two frequent words wrong together,
100 to 3,000 nats below the true key. No two restarts agreed, so the reading
stayed *partial*. More steps or other temperatures helped little. With run
moves nearly all restarts reached the same score, and that score was that of
the true key or better. A restart takes about twice as long. `run_moves: false` gives the search
before 0.14.

### Equally good restarts (0.14)

Two or more restarts must reach the best score before anything is claimed.
"Reach" meant within 0.005 nats per event. In a corpus of 400 events that is
2 nats in all, less than the 3 nats asked for a single sign value, so keys the
data cannot tell apart were counted as failed searches. Restarts within 3
nats of the best in total (`convergence_nats`) now count too; on corpora above
600 events the bound per event is the wider one and nothing changes. In
return, a sign is claimed only if at least 80% of the equally good restarts
give it the same value (`claim_stability`), besides its margin: margins look
at changes of one or two signs, while restarts also find larger ones.

### Reading rare signs with whole words (0.15)

The search scores a key with a trigram model of units, so a sign is judged by
two neighbours on each side. In small corpora the key it finds scores as well
as the true key, yet signs seen once or twice are often wrong: more search
cannot help, the model has to use more of the evidence. Since 0.15
(`rare_signs`, module `decipher/word_model.py`) every sign is read once more
after the verdict, with three additions:

- **Words.** A stretch of sound units is a sequence of words: words of the
  reference in proportion to their frequency, or new words drawn from the
  trigram model. Without word dividers all ways to cut the text are summed.
  The rate of new words is fitted on the cipher, so a reference whose
  vocabulary does not match counts for less.
- **Signs sharing a value.** The share of each of a unit's signs, the rate of
  units with several signs and the rate of word-signs are integrated out under
  uniform priors. One sign per unit is therefore not assumed; it is what the
  model expects when the frequent signs look like that.
- **Averaging over keys.** Six chains of Gibbs sampling draw keys at
  temperature 1, after a hot burn-in in which runs of neighbouring signs are
  also redrawn together. A sign gets the value it has most often.

The verdict does not change: spelling choice, null, decoy and reading tests
still use the key fitted on dev and scored on val (`search_key` in the
output). Because the tests are over by then, the new reading may use dev and
val together. If the verdict is *consistent*, a value is claimed when at least
99% of the samples of all chains agree on it (`claim_probability`), or when it
was claimed by its held-out margin as before and at least 90% agree. A sign
that val does not contain has no margin, so before 0.15 it could never be
claimed. Agreement is asked of every chain, also of those left out of the
reading for scoring worse: a chain can settle on a wrong word whose signs
stand nowhere else and be sure of all of them. If the fitted rate of new words
is above one half (`claim_max_new_words`), the reference does not have the
cipher's vocabulary, and only the margins support claims. On development cases
with a close relative as reference this kept claims as often right as before
(96%); without it, 95%.

Nothing is set per script. `rare_signs: false` gives the reading before 0.15.

### Reading through a related language (0.16)

The word model takes the reference's words for the cipher's own. With a
relative of the cipher's language that misleads it, and more so the more
frequent the words are that differ: a word seen forty times that the relative
has replaced counted as forty pieces of evidence that its signs must spell
something the reference knows, and its signs were read wrongly with great
confidence. That, not the sound shifts, caused most wrong values in
development. (A shift of one sound into another, everywhere, is no obstacle:
the key simply gives the sign the reference's sound.)

So when the word model finds that more than a quarter of the cipher's words
are new to the reference (`relative_new_words`), the signs are read by another
model (`decipher/related.py`):

- **A word is coined once.** The cipher's lexicon is drawn from the
  reference's words and from new words; a word used again is only used again.
  Its first occurrence is the evidence for its reading, the others count as
  far as word frequencies in the two languages agree, which is fitted too.
  Without word dividers the division into words is sampled along with the key.
- **Endings.** A relative with another ending makes one sign look like another
  in every word it closes. If a sign stands mostly at one edge of its words,
  its value is claimed only if its other places support it as well.
- **Merged sounds.** Where the reference has merged two consonants or vowels, a
  syllabary shows two whole rows or columns of signs with the same reading.
  The model can expect such doubles together.
- **Regular sound changes.** The sampler then looks for the one regular change
  of the reference's words (a sound becomes another or is lost: everywhere,
  at the beginning, at the end, between vowels, before a consonant or before a
  given vowel) that explains the cipher's words best, applies it, and looks
  again, up to six times. A change must gain ten nats more than the cost of
  naming it. Every changed word is kept in its old form too, since changes
  have exceptions. The changes found are listed in the output
  (`related_language.sound_changes`). They are hints, not claims: each also
  depends on the key.
- **Fresh searches.** The sampler starts from the search's key and from new
  searches in which every word counts once; half of the last chains use the
  changed words, half do not, and a claim needs 99% over all of them.

Held-out margins support no claims here, because they count every occurrence
of a replaced word. If more than 80% of the words are new
(`relative_max_new_words`), nothing is claimed: on development cases claims
were right 98% of the time below that and 90% above. The verdict and all its
tests are as before, so no additional text can be accepted. Sound changes and
merged sounds need the reference as sounds, which the solver has when it
chooses the spelling itself.

On its held-out set this lowered the number of wrong claims but gave no more
complete readings; see "Reading through a related language" in BENCHMARKS.md
for the two known causes.

Nothing is set per script or language. `relative_new_words: 1.0` gives the
reading of 0.15.

### Choosing the spelling with a relative in mind (0.17)

The kind of spelling (one sign per sound, consonants only, or syllables with
closing consonants dropped or written) is chosen before any sign is read. Up to
0.16 the held-out score of the first search decided it. With a relative as
reference that score is misleading: every occurrence of a word that the
relative has replaced counts against the right spelling, and consonants alone
differ less between related languages than whole syllables do. So syllabaries
were sometimes taken for consonant-only scripts, and then no sign can be right.

Now each spelling is judged by how probable it makes the whole text under the
model of related languages (`SpellingTrial` in `decipher/related.py`):

- **Words are coined once**, as above, but a new word pays for its signs every
  time it is drawn from the reference. Otherwise a reading that explains
  nothing would get repeated words for free, and spellings could not be
  compared.
- **Unexplained signs cost something.** A spelling with 15 units for a script of
  60 signs must say which of several signs stands in each place.
- **Sound changes** are looked for under every spelling. A few regular changes
  can make most words of a syllabary look new while its consonants still match.
- **Close races get more search.** Spellings within 100 nats of the best one are
  searched again from new starting points.

The ranking only decides which spelling is tested first. The tests themselves
(decoy languages, shuffled copies) are unchanged, and "none of these" is still
a possible answer. The output lists the figures under
`orthography_inference.evidence`. `spelling_choice: "held_out"` gives the
choice of 0.16.

Sound changes are also kept on a shorter lead (`check_sound_changes`). A
change stays only if the cipher as a whole, read afresh with it, is more
probable; the reading with changes is used only if it beats the reading
without them; and a sound that has changed everywhere is gone and cannot change
again, so one sound no longer turns into several others in turn.

### Trusting a reading through a relative (0.18)

Before any sign is claimed the reading itself is tested. Up to 0.17 that test
(`reading_adds_information`) took the reference for the cipher's own language.
Every occurrence of a word that the relative has replaced counted against the
reading, and only the validation part of the text was used, about a fifth. Readings
that were entirely right were refused.

When more than a quarter of the words look new, or when the older test finds
too little, the reading is now judged by another question: **do the
reference's words occur in text that the reading has not seen?**
(`decipher/shared_words.py`)

- **Every text is held out once.** The cipher is read four times from scratch, each
  time without a quarter of its texts, and that quarter is then predicted. The
  key found by the main search is not used, since it has seen those texts.
- **Two predictions with the same key.** One says that a word not met before is
  either one of the reference's words or a new word with its sound patterns.
  The other knows the sound patterns only. A wrong key can group signs well and
  give strings that sound right, but those are not the reference's words, so
  it gains nothing from the first prediction.
- **A word met before counts for neither**, so a frequent word that the relative
  has replaced is no longer evidence against a right reading. The rate of new
  words is averaged over, not fitted.
- **The bound** is a ratio of one hundred to one, 4.6 nats over all held-out texts
  (`min_shared_words_nats`).

A reading that fails is *partial* and claims nothing, also if the older test
would have let it pass. One that passes may claim signs even if more than 80%
of the words are new, since the test has shown that the others are really
there. All other tests come first and are unchanged: shuffled copies, decoy
languages, agreement between restarts. If the older test accepts a reading and
few words are new, nothing changes. The output lists the figures under
`shared_words`; `shared_words_test: false` gives the verdict of 0.17.

The test cannot see a reading that rests on sound patterns alone. If hardly
any of the reference's words survive in the cipher's language, a right
reading is still refused. In development that happened to readings that were
up to 96% right, all with 85% or more new words.

On its held-out set this halved the wrong claims but gave no more complete
readings; see "Trusting a reading through a related language" in BENCHMARKS.md.

### Either reading test (0.19)

The test of 0.18 makes fewer mistakes than the older one, but it refuses right
readings in which few of the reference's words turn up. The older test accepts
those, and wrong ones too. What tells them apart is how much of the reading is
settled: in a right reading most signs have one value in nearly all sampled keys,
while in the wrong ones that pass the older test most signs stay open.

- **A reading through a relative is trusted if the test of shared words passes, or if
  the older test passes and at least 70% of the signs are settled**
  (`min_settled_signs`: the share of signs with a value of probability 0.99 or
  more). All other tests are unchanged and come first.
- **Every claim through a relative needs a probability of 0.9999**
  (`relative_claim_probability`), not 0.99. The model of related languages leaves
  out some of the ways in which such languages differ, so it is too sure of
  itself: of the claims at 0.99 about 3% were wrong, not 1% or fewer.

Both figures were chosen on cases already used up: the 123 of
related-languages-v3 and 55 others. The output lists `settled_signs` and
`rests_on_older_test`. `either_reading_test: false` with
`relative_claim_probability: 0.99` gives the verdict and claims of 0.18.

On the held-out set related-languages-v4 complete readings rise from 37 to 45 of 90
and right readings that claim nothing fall from 9 to 3; 96.9% of claims are right,
just short of the target of 97%. The rule is only reached when the cipher is
recognised as written in a relative of the reference (see BENCHMARKS.md).

### The wrong kind of spelling (0.20)

A reading can be in the wrong kind of spelling and still pass every test. When a
syllabary is read as a script that writes consonants only, the signs for ta, ti and tu
all get the value t. The consonants are then right, so the reference's words turn up,
also in held-out text: on the known case the test of shared words gave 36 nats, where 4.6
are enough. The values are wrong all the same, since none of these signs stands for t alone.

What gives such a reading away is that it needs several signs for nearly every sound and
cannot say why (`decipher/fixed_choice.py`). If they were interchangeable, any of them
could stand anywhere. If they keep apart what the spelling leaves out, the word decides.

- **For every value with several signs**, places with the same values before and after are
  compared: do they have the same sign more often than signs dealt out at random would?
  The choice counts as *fixed* if the agreement beyond chance is at least a quarter of the
  most there could be, and at most 1% of 199 shuffles agree as well.
- **A reading is refused** (verdict *partial*, no claims) if less than 20% of the text stands
  for sounds with a sign of their own (`mistaken_own_sign`) and the choice is fixed in at least
  30% of it (`mistaken_fixed_choice`).
- **Both conditions are needed.** Scripts with many interchangeable signs meet the first but
  not the second. Right readings through a relative often have a few sounds with a fixed
  choice, because the relative has lost a distinction that the cipher keeps, but most of
  their sounds still have a sign of their own.

The test is made for every reading, through a relative or not, as the last one before the
verdict *consistent*. The limits were chosen on readings of cases already used up and of new development
cases; the 38 readings in a wrong kind of spelling among them were made by withholding the
true kind. 30 of these were caught, the known case included; in the other 8, at least 70%
of the words looked new, and the tests of 0.18 and 0.19 are there for those. None of the readings that
were at least 80% right was refused. The output lists the figures under `fixed_choice`;
`fixed_choice_test: false` gives the verdict of 0.19.

What it cannot see: a script whose interchangeable signs are really used by habit, one in
each word, looks the same as a mistaken spelling and is refused.

### A second look (0.21)

Up to 0.20 a refusal of this kind was the end, although the reading that was refused said what
was wrong with it. Now the text is read again (`run` in `experiments/solver_phase.py`):

- **When.** The reading is not trusted, for whatever reason, and its signs keep apart what its
  kind of spelling leaves out (the two limits above). If *none of these* was the answer, every
  kind has failed already and there is no second look.
- **How.** The same procedure from the start, with every spelling except the refused kind.
- **What counts.** The second reading has to pass every test, as the first one had to. If it
  does not, the first refusal stands and nothing is claimed. A reading that was trusted at once
  is never looked at again, so nothing changes there.

The output keeps the refused reading's reason and the second reading, trusted or not, under
`second_look`; `second_look: false` gives the verdict of 0.20. `first_look_hypotheses` limits the
spellings open to the first reading and exists for tests only.

**Starting from the refused consonants was tried and left out.** When a syllabary is read as
consonants only, the consonants are often right, so the search for the syllables could start
from them, with only the vowels left to find. On development cases this did not help:

- Of 12 syllabaries of earlier sets that some version had read as consonants only, the refused
  reading had the consonants right in less than half of the text in 7. In 11 of the 12 the usual search
  for syllables had more consonants right than the refused reading.
- Even with every consonant given correctly, only 5 of 13 such cases and 2 of 18 new development
  cases gained 10 points or more in signs read right, and one of these 31 rose above 80%.
- In 8 paired readings, the start from the consonants changed the share of signs read right by
  less than one point on average (between 3 points worse and 4 better).

So the refused reading knows nothing that the search for syllables does not find by itself. What
was missing was to look for the syllables again.

## Hypothesis schema

`hypotheses.model.Hypothesis` records script type, direction, language, sign
values (many-to-many capable), manually locked values, segmentation, grammar,
assumptions, open questions, evidence items (each tagged as observation,
statistical inference, linguistic hypothesis, independently validated,
established scholarship, or manual assumption, and as supporting or
contradicting), named scores with definitions, complexity, per-sign
stability, a `calibrated` flag, status (`candidate`, `rejected`, `retained`,
`equivalent`) and the IDs it is observationally equivalent to.

## Experiment record

Each run writes `results/metrics.json` with the configuration, language and
script parameters, library versions, content hashes of the source, dev, val
and test sets, split method, solver scores, null distribution, verdict and
reason, and evaluator metrics.

## Review of the original brief

Strengths: the brief puts falsifiability, blind evaluation and uncertainty
first, and it orders the work sensibly from synthetic data to historical
benchmarks to undeciphered targets. The points below are where the plan
needed tightening.

1. **Scope.** Eight phases span most of computational philology. Only phases
   1 to 3 have objective acceptance criteria. Each later phase should be
   admitted only when the previous one meets numeric targets (see ROADMAP).
2. **Script-type comparison needs a common likelihood.** Hypotheses with
   different unit inventories (alphabetic vs syllabic) produce language-model
   scores over different event spaces, which are not comparable. A
   cipher-side likelihood (probability of the observed sign sequence under
   language model plus spelling model plus key) is required before automatic
   script classification. The key score now includes the sign-given-unit
   term; normalising per cipher token and adding the spelling model remain. This foundation therefore conditions on the script
   type (blind level 1) and says so in every report.
3. **Nulls must gate, not just accompany.** The brief asks for baselines;
   here they decide the verdict. Non-linguistic controls run through the same
   solver must come out inconclusive, which is itself a regression test.
4. **Agreement is not correctness.** Restart agreement can be high while rare
   signs are wrong (seen in the small-corpus benchmark). Per-sign likelihood
   margins are needed in addition to stability, and both are reported.
5. **Leakage at the inscription level.** Formulaic corpora leak across random
   splits. Splits must be grouped, and near-duplicate detection must use
   shingles long enough for small inventories (short shingles chain unrelated
   texts together in alphabetic corpora).
6. **Minimum-evidence curves.** The question "is the surviving evidence
   enough?" should be answered empirically: sweep corpus size, damage and
   homophony on synthetic data and record where accuracy and verdicts break
   down. These curves are the calibration reference for real corpora.
7. **Data and citation constraints.** This repository quotes and cites no
   texts later than the 1930s and names no individuals. Most digital
   transcriptions and reference-language resources for the historical
   benchmarks are modern works. The engine therefore ships importers and
   synthetic data only; historical corpora must be supplied locally by the
   user, kept in a git-ignored `data/` directory, never committed or cited,
   and referred to in reports by neutral local labels (decided policy).
8. **Polyvalence, logograms and determinatives** cannot be fitted by a
   one-value-per-sign key. They need a mixture model (sign emits one of
   several values, or a whole word) with an explicit complexity penalty.
   Since 0.11 a sign may be read as a word-sign (no sound value; see "Word-signs"),
   but which word it writes is not inferred, and polyvalence and determinatives
   still show up as underdetermined or contradicted.
9. **Multiple comparisons across hypotheses.** Many keys, many languages and
   many statistics mean many implicit tests. Held-out evaluation, a pre-set
   alpha and the untouched test split are the defences; the test split should
   be scored once per pre-registered configuration.
10. **Neural models** should be admitted only by beating the interpretable
    solver on the same synthetic sweeps, as the brief says. The harness makes
    that comparison direct.
