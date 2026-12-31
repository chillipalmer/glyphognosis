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
3. **Reading test (since 0.8.0):** does the reading *add information* to a
   model of the signs alone, fitted on the same corpus? The two are mixed,
   with the weight chosen on one half of the held-out text and scored on the
   other; if the mixture does not beat the signs model, the language may be
   related but no sign value is claimed (verdict *partial*). Up to 0.7.0 the
   reading had to beat that model head to head, which a right reading stops
   doing on large real corpora (see "Reading test and search budget"). Since
   0.18, when many of the cipher's words look new or this test finds too little,
   another one is run: do the reference's words occur in text held out from the
   reading? Since 0.19 passing either test is enough, but the older one only if at
   least 70% of the signs are settled. Since 0.20 a reading is also refused if its signs
   keep apart what its kind of spelling leaves out. Since 0.21 it is then read again in
   the other kinds of spelling, and that reading has to pass all the same tests.
4. **Search and margins:** at least two restarts must agree on the best
   reading (since 0.8.0, up to three times the restarts are run before giving
   up); each sign is claimed only if its value beats every alternative by
   3 nats on held-out text. Since 0.15, once all tests have passed, a value may
   also be claimed on its probability under the word model (at least 99%; see
   "Signs seen once or twice").

## Reading again after a refusal (second-look-v1): 0.20 and 0.21

```bash
python benchmarks/requirements.py run second-look-v1 out/second   # about 4 hours on 4 cores
```

One change: a reading that is not trusted and whose signs keep apart what its kind of
spelling leaves out is followed by a second reading without that kind (see "A second look" in
ARCHITECTURE.md). The set (`benchmarks/frozen/second-look-v1.json`, commit b58bb40; seeds
918000 and up) was drawn and registered before the final code (commit 98add03) was fixed, and run
once. By itself the solver takes a syllabary for a consonant-only script too rarely to measure
the change, so in the 48 cases of the stage *refused* the first reading may use only the alphabetic and
the consonant-only spelling. The second may use all but the refused kind. In the 18 cases of the
stage *related* every kind is open from the start. There are 9 controls.

**All targets are met: 16 of 21 second readings are complete and right. In ordinary use a second
look is rare, though, and in the 18 ordinary cases it gained nothing.**

| target | result | met |
|---|---|---|
| at least a third of the second readings in stage *refused* complete | 16/21 | yes |
| at least 97% of the claims in stages *refused* and *related* right | 1,280/1,307 (97.9%) | yes |
| no control claims a sign | 9/9 | yes |

0.20 was not run separately: it has no second reading, so its result is the first reading of the same
run, which the output keeps. In the 21 cases that is a refusal without claims.

| stage *refused*, reference | cases | second readings | trusted | complete | claims (right) |
|---|---|---|---|---|---|
| descendant | 12 | 4 | 3 | 3 | 147 (147) |
| distant descendant | 12 | 1 | 1 | 1 | 30 (30) |
| sister | 12 | 8 | 7 | 5 | 283 (277) |
| the right language | 12 | 8 | 7 | 7 | 397 (397) |

### What the numbers say

- **A second reading is mostly a good one.** This is partly selection: a text is looked at again
  only if the first reading gets far enough to be judged. In 17 of the other 27 cases no kind open to the first
  reading passed its tests (*none of these*), and in 9 it was refused without the mark of a wrong kind.
- **Two second readings are trusted without being complete**: 71% and 78% of the signs right, with 39 of 43
  and 10 of 11 claims right, both through a sister language.
- **One first reading was wrong and trusted** (*the right language, syllabic*, 2,000 tokens): a syllabary
  read as consonants only, 13 claims, all wrong. The test of 0.20 did not see it: 5% of the text is in
  sounds with a sign of their own, but the choice is fixed in only 11% (limit 30%). The true kind was
  closed to that reading; what 0.21 does is not involved.
- **In ordinary use little changes.** In the stage *related* one case of 18 got a second look, and it
  ended in *none of these*. On the earlier sets about 3 syllabaries in 100 were taken for
  consonant-only scripts. Of four such cases that led to a second look during development, one became
  complete (87% of the signs right, 67 claims, 66 of them right); the other three stayed refused.
- **The controls hardly tested the second look itself.** Only one of the 9, an unrelated language, was
  read twice. The second reading was rightly refused too.

The run was finished without a crash. This set is now spent.

## Readings in the wrong kind of spelling (mistaken-spelling-v1): 0.19 and 0.20

```bash
python benchmarks/requirements.py run mistaken-spelling-v1 out/mistaken   # about 5 hours on 4 cores
```

One change: a reading is refused if next to no sound has a sign of its own and the
surroundings fix which of its signs is used (see "The wrong kind of spelling" in
ARCHITECTURE.md). The set (`benchmarks/frozen/mistaken-spelling-v1.json`, commit 6f6dbf1)
was drawn and registered before the decoder was changed; seeds 917000 and up. It has
70 cases with a relative and 24 with the right language, 20 of these 94 in scripts where 30% to
60% of the sounds have two or three interchangeable signs; 11 controls; and 54 cases in
which the true kind of spelling is withheld from the solver, so that every reading is wrong.

**No reading in the wrong kind of spelling is trusted any more, and no complete reading is
lost. All targets are met, but the dangerous case is rare: the new test decided 5 of
159 cases.**

| target | 0.19 | 0.20 | met |
|---|---|---|---|
| true kind withheld: at most a quarter as many claims | 108 claims in 3 of 54 cases | 0 | yes |
| at least 97% of claims through a relative right | 1,362/1,462 (93.2%) | 1,339/1,367 (98.0%) | yes |
| at most one complete reading lost | 57/94 | 57/94 | yes |
| no control claims a sign | 11/11 | 11/11 | yes |

How the two columns were obtained: 0.20 was run on all 159 cases (commit 36ba7f1). The new
test is the last one before the verdict and changes nothing else, so the versions can differ only
where it refuses a reading. 0.19 was run on those 5 cases and on every 16th case of
the set; the 10 cases of that sample came out identical in every reported figure. The 0.19
figures for the other cases are taken from the run of 0.20.

### The five refused readings

| case | true kind | read as | signs read right | claims in 0.19 (right) | own sign | fixed |
|---|---|---|---|---|---|---|
| withheld, descendant, syllabic, 1,000 | syllabic | consonants only | 0% | 39 (0) | 0% | 90% |
| withheld, descendant, syllabic_short, 1,000 | syllabic | consonants only | 0% | 31 (0) | 0% | 83% |
| withheld, right language, syllabic_short, 2,000 | syllabic | consonants only | 0% | 38 (0) | 0% | 95% |
| sister, syllabic_rich_short, 2,000 | syllabic | consonants only | 0% | 66 (0) | 0% | 96% |
| distant, syllabic_short, interchangeable signs, 2,000 | syllabic | syllabic | 62% | 29 (23) | 14% | 39% |

*own sign*: share of the text in sounds with a single sign; *fixed*: share of it where the
surroundings fix which sign of a sound is used.

### What the numbers say

- **It happens without being provoked.** In the fourth case all kinds of spelling were
  open to the solver, and it still chose the wrong one. Its 66 claims would have been two
  thirds of all wrong claims through a relative.
- **The fifth refusal is for another reason.** The kind of spelling is right there, but 38% of
  the signs are misread. 23 right claims are lost along with 6 wrong ones; the reading was not complete.
- **Interchangeable signs are not mistaken for it.** None of the 9 complete readings of such
  scripts is refused. In the most extreme one, 13% of the text has a sound with a sign of
  its own, and the choice is fixed in none of it.
- **The other tests already stop most of these readings.** Of the 54 cases with the true kind
  withheld, 0.19 refused 51. A wrong kind of spelling passes them only if the consonants
  come out right.
- **The margin was thin once.** A right reading (97%, sister language) had 21% of its text in
  sounds with a sign of their own, where the limit is 20%, and a fixed choice in 79%, probably
  because the relative has lost distinctions that the cipher keeps. With a relative that has lost
  still more, a right reading would be refused.
- **What remains.** 28 of the 1,367 claims through a relative are wrong, 7 of them in a
  consonantal script with interchangeable signs that is half misread. In 29 of the 70 cases with
  a relative fewer than 80% of the signs are read right.

The run was interrupted once and resumed; the cases then in progress were started again.
This set is now spent.

## Accepting a reading if either test passes (related-languages-v4): 0.18 and 0.19

```bash
python benchmarks/requirements.py run related-languages-v4 out/related --stages read related controls   # about 8 hours on 2 cores
```

Two changes: a reading through a relative is trusted if the test of shared words
passes, or if the older reading test passes and at least 70% of the signs are
settled; and every claim made through the model of related languages needs a
probability of 0.9999 (see "Either reading test" in ARCHITECTURE.md). The set
(`benchmarks/frozen/related-languages-v4.json`, commit c0dc511) was drawn and
registered before the decoder was changed, and run once before and once after
(commit 070ce95). It has 90 cases with a relative, 14 with the right language and
19 controls; seeds 916000 and up. The signs are read alike in all 123 cases by both
versions; only what is trusted and claimed differs.

**More readings are complete and fewer right ones stay silent. The target for
claims is missed by a little, because of one case.**

| target | 0.18 | 0.19 | met |
|---|---|---|---|
| more complete readings through a relative | 37/90 | 45/90 | yes |
| fewer readings at least 80% right that claim nothing | 9/49 | 3/49 | yes |
| at least 97% of claims through a relative right | 1,427/1,484 (96.2%) | 1,690/1,744 (96.9%) | **no** |
| no fewer complete readings with the right language | 13/14 | 14/14 | yes |
| no control claims a sign | 19/19 | 19/19 | yes |

### With a relative, before (0.18)

Cell: seeds passing the *complete* rule; median share of sound signs read
right; claimed signs (share right).

| family | 1,000 | 2,000 | needs |
|---|---|---|---|
| descendant, syllabic | 1/3; 0.86; 40 (1.00) | 0/3; 0.94; 29 (0.86) | not reached |
| descendant, syllabic_short | 1/3; 0.17; 57 (0.98) | 2/3; 0.90; 102 (0.98) | not reached |
| descendant, syllabic_rich_short | 0/3; 0.09; 33 (0.97) | 2/3; 0.93; 200 (0.97) | not reached |
| descendant, consonantal_rich_short | 2/3; 1.00; 39 (1.00) | 2/3; 1.00; 33 (1.00) | not reached |
| descendant, alphabetic_short | 3/3; 0.95; 58 (0.98) | 3/3; 1.00; 48 (1.00) | 1,000 |
| distant, syllabic | 1/3; 0.80; 109 (0.96) | 0/3; 0.74; 0 (n/a) | not reached |
| distant, syllabic_short | 0/3; 0.55; 47 (0.94) | 0/3; 0.50; 34 (0.94) | not reached |
| distant, syllabic_rich_short | 0/3; 0.62; 46 (0.98) | 2/3; 0.82; 132 (0.99) | not reached |
| distant, consonantal_rich_short | 1/3; 0.60; 19 (1.00) | 2/3; 1.00; 34 (1.00) | not reached |
| distant, alphabetic_short | 2/3; 1.00; 36 (1.00) | 2/3; 0.95; 39 (0.97) | not reached |
| sister, syllabic | 1/3; 0.93; 48 (1.00) | 1/3; 0.68; 73 (1.00) | not reached |
| sister, syllabic_short | 0/3; 0.50; 45 (0.38) | 1/3; 0.73; 25 (1.00) | not reached |
| sister, syllabic_rich_short | 0/3; 0.80; 0 (n/a) | 0/3; 0.72; 0 (n/a) | not reached |
| sister, consonantal_rich_short | 2/3; 1.00; 53 (0.96) | 2/3; 1.00; 36 (1.00) | not reached |
| sister, alphabetic_short | 2/3; 1.00; 36 (1.00) | 2/3; 1.00; 33 (1.00) | not reached |

### With a relative, after (0.19)

| family | 1,000 | 2,000 | needs |
|---|---|---|---|
| descendant, syllabic | 2/3; 0.86; 87 (1.00) | 2/3; 0.94; 103 (0.96) | not reached |
| descendant, syllabic_short | 1/3; 0.17; 57 (0.98) | 2/3; 0.90; 95 (1.00) | not reached |
| descendant, syllabic_rich_short | 0/3; 0.09; 30 (1.00) | 2/3; 0.93; 189 (0.97) | not reached |
| descendant, consonantal_rich_short | 2/3; 1.00; 39 (1.00) | 2/3; 1.00; 33 (1.00) | not reached |
| descendant, alphabetic_short | 3/3; 0.95; 58 (0.98) | 3/3; 1.00; 48 (1.00) | 1,000 |
| distant, syllabic | 1/3; 0.80; 101 (0.97) | 0/3; 0.74; 0 (n/a) | not reached |
| distant, syllabic_short | 1/3; 0.55; 43 (0.95) | 1/3; 0.50; 32 (0.97) | not reached |
| distant, syllabic_rich_short | 0/3; 0.62; 43 (1.00) | 2/3; 0.82; 128 (0.99) | not reached |
| distant, consonantal_rich_short | 1/3; 0.60; 19 (1.00) | 2/3; 1.00; 34 (1.00) | not reached |
| distant, alphabetic_short | 2/3; 1.00; 36 (1.00) | 2/3; 0.95; 39 (0.97) | not reached |
| sister, syllabic | 2/3; 0.93; 73 (1.00) | 1/3; 0.68; 71 (1.00) | not reached |
| sister, syllabic_short | 0/3; 0.50; 42 (0.36) | 1/3; 0.73; 66 (0.95) | not reached |
| sister, syllabic_rich_short | 0/3; 0.80; 0 (n/a) | 1/3; 0.72; 106 (0.97) | not reached |
| sister, consonantal_rich_short | 2/3; 1.00; 53 (0.96) | 3/3; 1.00; 50 (1.00) | 2,000 |
| sister, alphabetic_short | 2/3; 1.00; 36 (1.00) | 2/3; 1.00; 33 (1.00) | not reached |

### What the numbers say

- **Eight readings are newly accepted, and none is lost.** Six of the eight are
  complete. The other two are 72% and 73% right, with 94% and 93% of their claims
  right. Together the eight make 319 claims, 313 of them right.
- **The higher probability costs little.** In the 49 cases that claimed signs before,
  the claims go from 1,484 to 1,425 and the wrong ones from 57 to 48. Two of these
  cases become complete.
- **Half of the wrong claims come from one case that the change does not reach.** In
  one syllabary (sister language, 1,000 tokens) the wrong kind of spelling is chosen,
  one without vowels, and all 27 claims are wrong. Under that spelling most of its words
  look like words of the reference and the older test passes, so it is not handled as
  a reading through a relative: neither the test of shared words nor the higher
  probability is applied. Both versions make the same 27 claims. Without this case
  98.4% of the claims are right, but it belongs to the set, and the target is missed.
- **Three right readings still claim nothing.** In one no kind of spelling was found
  to fit, in one fewer than two restarts agreed, and one failed the test of shared
  words.
- **Most of what is not complete is not read.** In 41 of the 90 cases fewer than 80%
  of the sound signs are right. In 8 the wrong kind of spelling or none was chosen.
- **The figures used to choose the rule were a little too kind:** 47 of 90 and 97.8% of
  claims right on the cases of related-languages-v3.

Both runs were interrupted once and resumed; the cases then in progress were started
again. This set is now spent.

## Trusting a reading through a related language (related-languages-v3): 0.17 and 0.18

```bash
python benchmarks/requirements.py run related-languages-v3 out/related --stages read related controls   # about 8 hours on 2 cores
```

One change: when many of the cipher's words look new, or the older reading
test finds too little, a reading is now trusted only if the reference's words
occur in texts held out from it (see "Trusting a reading through a relative" in
ARCHITECTURE.md). The set (`benchmarks/frozen/related-languages-v3.json`, commit
6f10049) was drawn and registered before the decoder was changed, and run once
before and once after (commit 85e935a). It has 90 cases with a relative, 14 with
the right language and 19 controls; seeds 915000 and up. The signs are read
alike in all 123 cases by both versions; only what is trusted differs.

**No more readings are complete than before, so the change misses its goal.** It
exchanges some right readings for others, and makes half as many wrong claims.

| target | 0.17 | 0.18 | met |
|---|---|---|---|
| more complete readings through a relative | 38/90 | 38/90 | **no** |
| fewer readings at least 80% right that claim nothing | 13/57 | 13/57 | **no** |
| at least 97% of claims through a relative right | 1,686/1,757 (96.0%) | 1,377/1,413 (97.5%) | yes |
| no fewer complete readings with the right language | 14/14 | 13/14 | **no** |
| no control claims a sign | 19/19 | 19/19 | yes |

### With a relative, before (0.17)

Cell: seeds passing the *complete* rule; median share of sound signs read
right; claimed signs (share right).

| family | 1,000 | 2,000 | needs |
|---|---|---|---|
| descendant, syllabic | 1/3; 0.84; 59 (0.98) | 2/3; 0.96; 117 (0.95) | not reached |
| descendant, syllabic_short | 2/3; 0.86; 81 (0.99) | 1/3; 0.80; 96 (0.84) | not reached |
| descendant, syllabic_rich_short | 1/3; 0.72; 55 (1.00) | 2/3; 0.93; 155 (1.00) | not reached |
| descendant, consonantal_rich_short | 2/3; 1.00; 36 (1.00) | 1/3; 0.67; 44 (0.82) | not reached |
| descendant, alphabetic_short | 3/3; 1.00; 47 (1.00) | 3/3; 1.00; 46 (1.00) | 1,000 |
| distant, syllabic | 1/3; 0.69; 27 (0.96) | 2/3; 0.93; 82 (1.00) | not reached |
| distant, syllabic_short | 0/3; 0.75; 88 (0.93) | 0/3; 0.79; 0 (n/a) | not reached |
| distant, syllabic_rich_short | 0/3; 0.61; 40 (0.95) | 0/3; 0.35; 40 (0.93) | not reached |
| distant, consonantal_rich_short | 2/3; 1.00; 31 (1.00) | 1/3; 0.81; 35 (0.91) | not reached |
| distant, alphabetic_short | 1/3; 1.00; 21 (1.00) | 3/3; 1.00; 63 (1.00) | 2,000 |
| sister, syllabic | 2/3; 0.88; 148 (0.95) | 0/3; 0.79; 34 (0.94) | not reached |
| sister, syllabic_short | 1/3; 0.92; 82 (0.90) | 1/3; 0.85; 63 (0.97) | not reached |
| sister, syllabic_rich_short | 0/3; 0.75; 112 (0.96) | 0/3; 0.54; 0 (n/a) | not reached |
| sister, consonantal_rich_short | 1/3; 0.93; 48 (0.98) | 2/3; 0.95; 49 (0.98) | not reached |
| sister, alphabetic_short | 2/3; 1.00; 40 (1.00) | 1/3; 0.92; 18 (1.00) | not reached |

### With a relative, after (0.18)

| family | 1,000 | 2,000 | needs |
|---|---|---|---|
| descendant, syllabic | 1/3; 0.84; 34 (1.00) | 2/3; 0.96; 117 (0.95) | not reached |
| descendant, syllabic_short | 2/3; 0.86; 81 (0.99) | 1/3; 0.80; 62 (0.98) | not reached |
| descendant, syllabic_rich_short | 0/3; 0.72; 0 (n/a) | 2/3; 0.93; 155 (1.00) | not reached |
| descendant, consonantal_rich_short | 3/3; 1.00; 53 (1.00) | 1/3; 0.67; 20 (1.00) | not reached |
| descendant, alphabetic_short | 3/3; 1.00; 47 (1.00) | 3/3; 1.00; 46 (1.00) | 1,000 |
| distant, syllabic | 1/3; 0.69; 48 (0.94) | 2/3; 0.93; 82 (1.00) | not reached |
| distant, syllabic_short | 0/3; 0.75; 29 (0.90) | 0/3; 0.79; 0 (n/a) | not reached |
| distant, syllabic_rich_short | 0/3; 0.61; 0 (n/a) | 0/3; 0.35; 40 (0.93) | not reached |
| distant, consonantal_rich_short | 2/3; 1.00; 31 (1.00) | 1/3; 0.81; 35 (0.91) | not reached |
| distant, alphabetic_short | 2/3; 1.00; 44 (1.00) | 3/3; 1.00; 63 (1.00) | 2,000 |
| sister, syllabic | 2/3; 0.88; 148 (0.95) | 0/3; 0.79; 34 (0.94) | not reached |
| sister, syllabic_short | 0/3; 0.92; 28 (0.93) | 1/3; 0.85; 63 (0.97) | not reached |
| sister, syllabic_rich_short | 0/3; 0.75; 0 (n/a) | 0/3; 0.54; 0 (n/a) | not reached |
| sister, consonantal_rich_short | 1/3; 0.93; 34 (0.97) | 2/3; 0.95; 49 (0.98) | not reached |
| sister, alphabetic_short | 2/3; 1.00; 40 (1.00) | 1/3; 0.92; 30 (0.97) | not reached |

### What the numbers say

- **The fault it was made for is gone.** The older test refused three readings
  that were 100%, 100% and 93% right. All three are now accepted, and 66 of
  their 68 claims are right. Two of the three are complete.
- **But it refuses others.** Twelve cases claimed signs before and claim none now.
  Eight of them read fewer than 80% of the signs right. The other four were 85%
  to 92% right, two of them complete. One reading with the right language, 84%
  right with 63 claims, is lost in the same way.
- **What was lost was less reliable.** Of the 445 claims in those twelve cases 91%
  were right, against 97.5% of the claims that remain or are new. Wrong claims fall from 71
  to 36.
- **Lifting the limit on new words mattered little.** Two readings with more than 80%
  new words now claim signs (30 of 33 right).
- **Why right readings fail.** The test counts only words of the reference that turn
  up in held-out text. If few do, a reading can be mostly right through sound
  patterns alone, and the test cannot tell it from a wrong one. With a quarter of
  a small corpus held out, the key is also fitted on less text.
- **Development was too kind.** On 39 development cases (seeds 321000 and up) the
  test accepted all 13 readings that were at least 80% right and none of the 20 that
  were less than 50% right; the older test accepted 12 and 6. The other tests of the
  verdict were left out there, and they already stop most wrong readings.
- **Accepting a reading if either test does** would have given 40 complete readings
  of 90, 14 of 14 with the right language, and 95.9% of claims right. That was
  worked out afterwards from the two runs, so it is an idea for a new set, not a
  result.

The last cases of the second run were spread over two processes to save time. Seven
controls were run twice that way, with identical results. After the run only one
undefined value was removed that no reading or verdict uses.

This set is now spent.

## Reading through a related language, second set (related-languages-v2): 0.16 and 0.17

```bash
python benchmarks/requirements.py run related-languages-v2 out/related --stages read related controls   # about 2.5 hours on 4 cores
```

Two changes, both prompted by the first set (next section): the kind of
spelling is chosen by how probable it makes the whole text under the model of
related languages, and a sound change must make the cipher as a whole more
probable (see "Choosing the spelling with a relative in mind" in
ARCHITECTURE.md). The new set (`benchmarks/frozen/related-languages-v2.json`,
commit 7ad31ab) was drawn and registered before the decoder was changed, and
run once before and once after (commit f426419). It has 60 cases with a
relative, drawn as in the first set, 14 with the right language and 11
controls; seeds 914000 and up.

**No more readings are complete than before, so the change misses its goal.**
The targets were fixed with the set:

| target | 0.16 | 0.17 | met |
|---|---|---|---|
| fewer cases with the wrong kind of spelling | 3/60 | 2/60 | barely; within chance |
| at least 97% of claims through a relative right | 1,318/1,345 (98.0%) | 1,329/1,361 (97.6%) | yes, and before too |
| more complete readings through a relative | 27/60 | 27/60 | **no** |
| no fewer complete readings with the right language | 12/14 | 12/14 | yes |
| no control claims a sign | 11/11 | 11/11 | yes |

Sound signs read right through a relative: 1,914 of 2,591 (74%), before 1,829
(71%). Nearly all of the gain comes from the two syllabaries no longer taken
for consonant-only scripts. With the right language all claims are right in
both versions (645 and 644).

### With a relative, before (0.16)

Cell: seeds passing the *complete* rule; median share of sound signs read
right; claimed signs (share right).

| family | 1,000 | 2,000 | needs |
|---|---|---|---|
| descendant, syllabic | 1/2; 0.80; 90 (0.97) | 2/2; 0.95; 91 (0.98) | 2,000 |
| descendant, syllabic_short | 2/2; 0.87; 85 (0.96) | 2/2; 0.88; 107 (0.98) | 1,000 |
| descendant, syllabic_rich_short | 0/2; 0.72; 67 (1.00) | 2/2; 0.92; 152 (0.99) | 2,000 |
| descendant, consonantal_rich_short | 2/2; 0.97; 33 (1.00) | 0/2; 0.87; 14 (0.86) | not reached |
| descendant, alphabetic_short | 1/2; 0.97; 38 (0.97) | 2/2; 1.00; 37 (1.00) | 2,000 |
| distant, syllabic | 0/2; 0.77; 0 (n/a) | 1/2; 0.69; 27 (0.96) | not reached |
| distant, syllabic_short | 0/2; 0.63; 31 (0.97) | 1/2; 0.82; 107 (0.96) | not reached |
| distant, syllabic_rich_short | 0/2; 0.54; 32 (0.97) | 0/2; 0.01; 0 (n/a) | not reached |
| distant, consonantal_rich_short | 0/2; 0.45; 6 (1.00) | 1/2; 0.95; 38 (0.95) | not reached |
| distant, alphabetic_short | 0/2; 1.00; 0 (n/a) | 2/2; 1.00; 31 (1.00) | 2,000 |
| sister, syllabic | 0/2; 0.82; 0 (n/a) | 0/2; 0.89; 41 (0.98) | not reached |
| sister, syllabic_short | 0/2; 0.00; 0 (n/a) | 1/2; 0.48; 58 (1.00) | not reached |
| sister, syllabic_rich_short | 0/2; 0.61; 0 (n/a) | 2/2; 0.93; 145 (1.00) | 2,000 |
| sister, consonantal_rich_short | 1/2; 0.94; 35 (0.94) | 2/2; 0.97; 36 (1.00) | 2,000 |
| sister, alphabetic_short | 1/2; 0.88; 23 (1.00) | 1/2; 0.73; 21 (1.00) | not reached |

### With a relative, after (0.17)

| family | 1,000 | 2,000 | needs |
|---|---|---|---|
| descendant, syllabic | 1/2; 0.80; 90 (0.97) | 2/2; 0.95; 91 (0.98) | 2,000 |
| descendant, syllabic_short | 2/2; 0.88; 84 (0.98) | 2/2; 0.89; 107 (0.98) | 1,000 |
| descendant, syllabic_rich_short | 0/2; 0.71; 76 (0.97) | 2/2; 0.92; 152 (0.99) | 2,000 |
| descendant, consonantal_rich_short | 2/2; 0.97; 33 (1.00) | 0/2; 0.87; 14 (0.86) | not reached |
| descendant, alphabetic_short | 1/2; 0.97; 38 (0.97) | 2/2; 1.00; 37 (1.00) | 2,000 |
| distant, syllabic | 0/2; 0.78; 0 (n/a) | 1/2; 0.48; 27 (0.96) | not reached |
| distant, syllabic_short | 0/2; 0.70; 32 (0.97) | 1/2; 0.85; 114 (0.93) | not reached |
| distant, syllabic_rich_short | 0/2; 0.55; 33 (0.97) | 0/2; 0.28; 0 (n/a) | not reached |
| distant, consonantal_rich_short | 0/2; 0.42; 6 (1.00) | 1/2; 0.95; 38 (0.95) | not reached |
| distant, alphabetic_short | 0/2; 1.00; 0 (n/a) | 2/2; 1.00; 31 (1.00) | 2,000 |
| sister, syllabic | 0/2; 0.82; 0 (n/a) | 0/2; 0.89; 41 (0.98) | not reached |
| sister, syllabic_short | 0/2; 0.15; 0 (n/a) | 1/2; 0.95; 58 (1.00) | not reached |
| sister, syllabic_rich_short | 0/2; 0.59; 0 (n/a) | 2/2; 0.93; 144 (1.00) | 2,000 |
| sister, consonantal_rich_short | 1/2; 0.94; 35 (0.94) | 2/2; 0.97; 36 (1.00) | 2,000 |
| sister, alphabetic_short | 1/2; 0.88; 23 (1.00) | 1/2; 0.75; 21 (1.00) | not reached |

### What the numbers say

- **The first set was unlucky.** There, 0.16 made 76 wrong claims under the
  wrong kind of spelling. Here the same version chose the wrong kind three
  times and claimed nothing in any of them. This set therefore says little
  about whether the new choice prevents wrong claims. The three cases that
  change: two syllabaries are now recognised, one is newly taken for a
  consonant-only script. A fourth moves from one kind of syllabary to the
  other, the right one, with 54 of 61 claims right (before 51 of 54).
- **On development cases the choice is clearly better.** Of 111 cases (seeds
  310000 and up) 0.16 gets the kind of spelling wrong in 9, 0.17 in 2. Those
  cases guided the design, so that figure is too kind.
- **The check on sound changes makes little difference.** In 28 development
  cases read through a relative, claims were 98.1% right with it, 97.7% without
  it and 97.7% without any sound changes.
- **What now stands in the way.** Of the 33 readings through a relative that are
  not complete, 22 read fewer than 80% of the signs right. Seven others are at
  least 86% right but claim nothing: five because the reading test finds too
  little information in them, two because more than 80% of the words look new.
  That test still uses the older model, which takes the reference for the
  cipher's own language. The last four claim signs, but fewer than 95% of them
  are right.

This set is now spent. The next step, judged on a new one: let the reading test
use the model of related languages too.

## Reading through a related language (related-languages-v1): 0.15 and 0.16

```bash
python benchmarks/requirements.py run related-languages-v1 out/related --stages read related controls   # about 2 hours on 4 cores
```

The question: when only a relative of the cipher's language is known, how many
readings are complete, and are the claims right? The set
(`benchmarks/frozen/related-languages-v1.json`, commit d68e191) was drawn and
registered before the decoder was changed, and run once before and once after
(commit 8d448d3). It has 60 cases with a relative (three kinds: *descendant*,
one step of change; *distant*, a larger step; *sister*, both languages changed
from a common ancestor by their own regular sound changes, some of them only
in certain places, with some words replaced), 10 with the right language and
10 controls; 1,000 and 2,000 sign tokens; spelling withheld; seeds 913000 and
up. A value counts as right if it is a regular counterpart of the true one.

**The change missed its main targets.** They were fixed with the set:

| target | 0.15 | 0.16 | met |
|---|---|---|---|
| more complete readings through a relative | 30/60 | 29/60 | **no** |
| at least 97% of claims through a relative right | 1,259/1,422 (88.5%) | 1,365/1,484 (92.0%) | **no** |
| no fewer complete readings with the right language | 10/10 | 10/10 | yes |
| no control claims a sign | 10/10 | 10/10 | yes |

Claims did improve: 106 more right ones and 44 fewer wrong ones (119, before
163). Sound signs read right through a relative: 1,929 of 2,657 (73%), before
1,890 (71%). With the right language, claims are 495 of 497 right (before 423
of 424).

### With a relative, before (0.15)

Cell: seeds passing the *complete* rule; median share of sound signs read
right; claimed signs (share right).

| family | 1,000 | 2,000 | needs |
|---|---|---|---|
| descendant, syllabic | 1/2; 0.90; 75 (0.95) | 1/2; 0.68; 63 (0.83) | not reached |
| descendant, syllabic_short | 2/2; 0.88; 52 (0.96) | 1/2; 0.78; 60 (0.92) | not reached |
| descendant, syllabic_rich_short | 2/2; 0.83; 78 (0.97) | 1/2; 0.82; 73 (0.97) | not reached |
| descendant, consonantal_rich_short | 1/2; 1.00; 17 (1.00) | 1/2; 0.97; 36 (0.97) | not reached |
| descendant, alphabetic_short | 1/2; 1.00; 18 (1.00) | 2/2; 0.98; 44 (0.98) | 2,000 |
| distant, syllabic | 0/2; 0.67; 36 (0.94) | 0/2; 0.24; 37 (0.24) | not reached |
| distant, syllabic_short | 0/2; 0.68; 12 (0.92) | 2/2; 0.88; 46 (0.96) | 2,000 |
| distant, syllabic_rich_short | 0/2; 0.35; 33 (0.67) | 2/2; 0.85; 86 (0.95) | 2,000 |
| distant, consonantal_rich_short | 2/2; 0.97; 38 (1.00) | 1/2; 0.94; 28 (0.96) | not reached |
| distant, alphabetic_short | 1/2; 0.91; 21 (1.00) | 1/2; 0.82; 13 (1.00) | not reached |
| sister, syllabic | 1/2; 0.78; 90 (0.93) | 2/2; 0.97; 154 (0.99) | 2,000 |
| sister, syllabic_short | 0/2; 0.30; 51 (0.41) | 1/2; 0.47; 87 (0.53) | not reached |
| sister, syllabic_rich_short | 1/2; 0.64; 29 (1.00) | 0/2; 0.73; 58 (0.97) | not reached |
| sister, consonantal_rich_short | 1/2; 0.97; 35 (0.97) | 0/2; 0.78; 31 (0.84) | not reached |
| sister, alphabetic_short | 1/2; 0.70; 12 (1.00) | 1/2; 0.97; 9 (1.00) | not reached |

### With a relative, after (0.16)

| family | 1,000 | 2,000 | needs |
|---|---|---|---|
| descendant, syllabic | 1/2; 0.94; 93 (0.97) | 1/2; 0.71; 40 (1.00) | not reached |
| descendant, syllabic_short | 2/2; 0.89; 87 (0.98) | 1/2; 0.93; 48 (1.00) | not reached |
| descendant, syllabic_rich_short | 0/2; 0.81; 108 (0.96) | 2/2; 0.85; 139 (0.99) | 2,000 |
| descendant, consonantal_rich_short | 1/2; 1.00; 17 (1.00) | 2/2; 0.97; 35 (1.00) | 2,000 |
| descendant, alphabetic_short | 1/2; 1.00; 18 (1.00) | 2/2; 1.00; 44 (1.00) | 2,000 |
| distant, syllabic | 0/2; 0.68; 44 (0.95) | 0/2; 0.33; 44 (0.50) | not reached |
| distant, syllabic_short | 1/2; 0.72; 19 (1.00) | 2/2; 0.90; 58 (0.97) | 2,000 |
| distant, syllabic_rich_short | 0/2; 0.34; 0 (n/a) | 1/2; 0.85; 141 (0.95) | not reached |
| distant, consonantal_rich_short | 2/2; 0.97; 38 (1.00) | 1/2; 0.84; 31 (0.84) | not reached |
| distant, alphabetic_short | 1/2; 0.91; 21 (1.00) | 1/2; 0.82; 13 (1.00) | not reached |
| sister, syllabic | 1/2; 0.84; 86 (0.99) | 2/2; 0.98; 152 (1.00) | 2,000 |
| sister, syllabic_short | 0/2; 0.28; 41 (0.44) | 0/2; 0.47; 39 (0.00) | not reached |
| sister, syllabic_rich_short | 1/2; 0.66; 53 (0.98) | 0/2; 0.76; 0 (n/a) | not reached |
| sister, consonantal_rich_short | 2/2; 1.00; 34 (1.00) | 0/2; 0.45; 21 (0.71) | not reached |
| sister, alphabetic_short | 1/2; 0.72; 20 (1.00) | 0/2; 0.97; 0 (n/a) | not reached |

### Verdicts, after (0.16)

| family | runs | complete | read | consistent | partial | inconclusive | claimed signs (right) |
|---|---|---|---|---|---|---|---|
| descendant, syllabic | 4 | 2 | 2 | 4 | 0 | 0 | 133 (130) |
| descendant, syllabic_short | 4 | 3 | 4 | 4 | 0 | 0 | 135 (133) |
| descendant, syllabic_rich_short | 4 | 2 | 2 | 4 | 0 | 0 | 247 (241) |
| descendant, consonantal_rich_short | 4 | 3 | 4 | 3 | 1 | 0 | 52 (52) |
| descendant, alphabetic_short | 4 | 3 | 3 | 3 | 0 | 1 | 62 (62) |
| distant, syllabic | 4 | 0 | 0 | 4 | 0 | 0 | 88 (64) |
| distant, syllabic_short | 4 | 3 | 3 | 3 | 1 | 0 | 77 (75) |
| distant, syllabic_rich_short | 4 | 1 | 1 | 4 | 0 | 0 | 141 (134) |
| distant, consonantal_rich_short | 4 | 3 | 3 | 4 | 0 | 0 | 69 (64) |
| distant, alphabetic_short | 4 | 2 | 2 | 2 | 0 | 2 | 34 (34) |
| sister, syllabic | 4 | 3 | 3 | 4 | 0 | 0 | 238 (237) |
| sister, syllabic_short | 4 | 0 | 1 | 4 | 0 | 0 | 80 (18) |
| sister, syllabic_rich_short | 4 | 1 | 2 | 3 | 1 | 0 | 53 (52) |
| sister, consonantal_rich_short | 4 | 2 | 2 | 4 | 0 | 0 | 55 (49) |
| sister, alphabetic_short | 4 | 1 | 2 | 2 | 1 | 1 | 20 (20) |
| syllabic | 2 | 2 | 2 | 2 | 0 | 0 | 116 (116) |
| syllabic_short | 2 | 2 | 2 | 2 | 0 | 0 | 139 (138) |
| consonantal_rich_short | 2 | 2 | 2 | 2 | 0 | 0 | 39 (39) |
| syllabic_rich_short | 2 | 2 | 2 | 2 | 0 | 0 | 171 (170) |
| alphabetic_short | 2 | 2 | 2 | 2 | 0 | 0 | 32 (32) |

### What the numbers say

- **Four cases gained, five lost.** Of the lost ones, two are read 94% and
  100% right but claim nothing, because the model held more than 80% of the
  words for new; two claim more signs than before, just under 95% of them
  right (55 of 58, 68 of 73); one reads 76% of its signs right (before 81%).
- **The wrong kind of spelling causes most wrong claims.** In four cases a
  syllabary is taken for a consonant-only script. No sign can be right then,
  yet three of the four make claims: 76 of all 119 wrong ones (before, all
  four: 98 of 163). The new model comes after that choice and cannot mend it.
  In the 52 cases with the right spelling, 1,365 of 1,408 claims are right
  (96.9%; before 1,259 of 1,324, 95.1%). Four more cases, all alphabetic, were
  answered "none of these" and claim nothing.
- **Sound changes can pile up.** In a few cases the search for sound changes
  turned several sounds into the same one. One consonant-only case fell from
  80% to 15% of signs right that way (seven claims, four wrong), another from
  88% to 69%. Each step passes its test, but together they erase the
  differences between words. The changes listed in the output are therefore
  hints only.
- **Development was too kind.** On development cases (72 with a relative)
  the model raised complete readings from 40 to 50 (47 with the 80% limit). Those cases were given the
  spelling and ran without the tests behind the verdict, so they could not
  show the first problem, and they showed little of the second.

This set is now spent. The next step, judged on a new one: choose the kind of
spelling with a relative in mind, and limit how far sound changes may merge
the reference's sounds.

## Signs seen once or twice (rare-signs-v1): 0.14 and 0.15

```bash
python benchmarks/requirements.py run rare-signs-v1 out/rare --stages read related controls   # about 2 hours on 4 cores
```

The question: from 500 to 2,000 sign tokens, with the spelling withheld, how
many of the signs seen only once or twice are read right, and are the claims
made for them right? The set (`benchmarks/frozen/rare-signs-v1.json`, commit
e7bab7d) was drawn and registered before the decoder was changed, and run once
before and once after (commit 7d65668). Its main measure is the share of sound
signs with one or two tokens in the text the solver reads (dev and val) that
are read right, over all 61 cases with the right language. The pass rule
*complete* is that of small-corpora-v1. There is no stopping rule, so both runs
cover the same signs. Two groups test assumptions that would suit only the
generator: syllabaries in which 30% of the syllables have two or three
interchangeable signs, and a close relative as reference. Seeds are held out
(912000 and up).

### Sound signs by how often they are seen

Signs read right / signs; in brackets, claimed signs that are right / claimed
signs. *related*: the reference is a close relative (divergence 0.3).

Before (0.14):

| stage | family | 1-2 tokens | 3-5 tokens | 6+ tokens |
|---|---|---|---|---|
| read | syllabic | 69/110 = 63% (3/3) | 89/95 = 94% (35/35) | 199/204 = 98% (174/174) |
| read | syllabic_short | 83/113 = 73% (7/8) | 77/85 = 91% (32/32) | 220/223 = 99% (186/186) |
| read | syllabic_rich | 184/240 = 77% (22/22) | 189/194 = 97% (86/87) | 305/307 = 99% (229/229) |
| read | syllabic_rich_short | 116/194 = 60% (12/12) | 123/155 = 79% (45/45) | 319/326 = 98% (242/242) |
| read | syllabic_homophones | 93/158 = 59% (4/4) | 110/126 = 87% (40/40) | 224/233 = 96% (168/168) |
| read | consonantal_rich_short | 1/4 = 25% (1/1) | 8/8 = 100% (4/4) | 96/98 = 98% (82/82) |
| read | logosyllabic_short | 29/51 = 57% (3/3) | 77/84 = 92% (24/24) | 161/164 = 98% (118/118) |
| read | alphabetic_short | 4/5 = 80% (0/0) | 5/5 = 100% (0/0) | 80/80 = 100% (76/76) |
| read | **all** | 579/875 = 66% (52/53) | 678/752 = 90% (266/267) | 1604/1635 = 98% (1275/1275) |
| related | syllabic | 8/33 = 24% (0/0) | 29/41 = 71% (7/7) | 127/141 = 90% (89/92) |
| related | syllabic_rich_short | 47/67 = 70% (4/4) | 57/71 = 80% (16/17) | 139/156 = 89% (118/123) |
| related | **all** | 55/100 = 55% (4/4) | 86/112 = 77% (23/24) | 266/297 = 90% (207/215) |

After (0.15):

| stage | family | 1-2 tokens | 3-5 tokens | 6+ tokens |
|---|---|---|---|---|
| read | syllabic | 83/110 = 75% (54/54) | 94/95 = 99% (88/88) | 204/204 = 100% (198/198) |
| read | syllabic_short | 100/113 = 88% (84/84) | 85/85 = 100% (80/80) | 221/223 = 99% (216/216) |
| read | syllabic_rich | 205/240 = 85% (120/120) | 191/194 = 98% (144/145) | 307/307 = 100% (256/256) |
| read | syllabic_rich_short | 158/194 = 81% (88/88) | 149/155 = 96% (116/116) | 326/326 = 100% (296/296) |
| read | syllabic_homophones | 114/158 = 72% (51/51) | 117/126 = 93% (84/84) | 228/233 = 98% (212/212) |
| read | logosyllabic_short | 45/51 = 88% (33/33) | 84/84 = 100% (80/80) | 164/164 = 100% (164/164) |
| read | consonantal_rich_short | 4/4 = 100% (3/3) | 8/8 = 100% (8/8) | 98/98 = 100% (98/98) |
| read | alphabetic_short | 5/5 = 100% (5/5) | 5/5 = 100% (5/5) | 80/80 = 100% (80/80) |
| read | **all** | 714/875 = 82% (438/438) | 733/752 = 97% (605/606) | 1628/1635 = 100% (1520/1520) |
| related | syllabic | 10/33 = 30% (0/0) | 31/41 = 76% (9/10) | 128/141 = 91% (94/98) |
| related | syllabic_rich_short | 55/67 = 82% (31/31) | 65/71 = 92% (35/36) | 143/156 = 92% (125/130) |
| related | **all** | 65/100 = 65% (31/31) | 96/112 = 86% (44/46) | 271/297 = 91% (219/228) |

### Cases passing the *complete* rule

*Cell*: seeds passing; median share of sound signs read right; claimed signs,
word-signs included (share right, sound signs only).

Before (0.14):

| family | 500 | 1,000 | 2,000 | needs |
|---|---|---|---|---|
| syllabic | 1/3; 0.79; 56 (1.00) | 2/3; 0.98; 95 (1.00) | 2/2; 0.98; 61 (1.00) | 2,000 |
| syllabic_short | 2/3; 0.89; 66 (0.98) | 2/3; 0.87; 67 (1.00) | 2/2; 0.96; 93 (1.00) | 2,000 |
| syllabic_rich | 2/4; 0.83; 95 (0.99) | 3/4; 0.96; 133 (1.00) | 2/2; 0.96; 110 (1.00) | 2,000 |
| syllabic_rich_short | 2/4; 0.72; 52 (1.00) | 2/4; 0.81; 115 (1.00) | 2/2; 0.98; 132 (1.00) | 2,000 |
| syllabic_homophones | 1/3; 0.70; 43 (1.00) | 3/3; 0.90; 109 (1.00) | 2/2; 0.97; 60 (1.00) | 1,000 |
| consonantal_rich_short | 3/3; 1.00; 45 (1.00) | 2/2; 0.91; 22 (1.00) | 1/1; 0.95; 20 (1.00) | 500 |
| logosyllabic_short | 1/2; 0.87; 25 (1.00) | 2/2; 0.93; 37 (1.00) | 2/2; 0.91; 89 (1.00) | 1,000 |
| alphabetic_short | 2/2; 0.97; 24 (1.00) | 2/2; 1.00; 34 (1.00) | 1/1; 1.00; 18 (1.00) | 500 |

After (0.15):

| family | 500 | 1,000 | 2,000 | needs |
|---|---|---|---|---|
| syllabic | 3/3; 0.83; 109 (1.00) | 3/3; 1.00; 151 (1.00) | 2/2; 1.00; 80 (1.00) | 500 |
| syllabic_short | 3/3; 0.98; 130 (1.00) | 3/3; 0.94; 137 (1.00) | 2/2; 1.00; 113 (1.00) | 500 |
| syllabic_rich | 4/4; 0.88; 146 (0.99) | 3/4; 0.98; 216 (1.00) | 2/2; 0.97; 159 (1.00) | 2,000 |
| syllabic_rich_short | 2/4; 0.90; 94 (1.00) | 4/4; 0.94; 226 (1.00) | 2/2; 1.00; 180 (1.00) | 1,000 |
| syllabic_homophones | 1/3; 0.75; 64 (1.00) | 3/3; 0.98; 196 (1.00) | 2/2; 0.99; 87 (1.00) | 1,000 |
| logosyllabic_short | 2/2; 0.97; 80 (1.00) | 2/2; 0.98; 106 (1.00) | 2/2; 0.99; 144 (1.00) | 500 |
| consonantal_rich_short | 3/3; 1.00; 52 (1.00) | 2/2; 1.00; 37 (1.00) | 1/1; 1.00; 20 (1.00) | 500 |
| alphabetic_short | 2/2; 1.00; 35 (1.00) | 2/2; 1.00; 35 (1.00) | 1/1; 1.00; 20 (1.00) | 500 |

With a close relative, before (0.14):

| family | 1,000 | 2,000 | needs |
|---|---|---|---|
| syllabic | 1/2; 0.89; 53 (0.96) | 0/2; 0.65; 46 (0.98) | not reached |
| syllabic_rich_short | 1/2; 0.78; 59 (1.00) | 0/2; 0.86; 85 (0.93) | not reached |

With a close relative, after (0.15):

| family | 1,000 | 2,000 | needs |
|---|---|---|---|
| syllabic | 0/2; 0.88; 62 (0.94) | 0/2; 0.71; 46 (0.98) | not reached |
| syllabic_rich_short | 2/2; 0.91; 114 (0.98) | 2/2; 0.88; 83 (0.95) | 1,000 |

### Controls (must claim nothing)

Before (0.14):

| case | tokens | signs | verdict | signs claimed | passed |
|---|---|---|---|---|---|
| control_chain_random | 500 | 73 | inconclusive | 0 | yes |
| control_chain_random | 1,000 | 97 | partial | 0 | yes |
| control_chain_random | 2,000 | 139 | inconclusive | 0 | yes |
| control_iid_powerlaw | 500 | 56 | partial | 0 | yes |
| control_iid_powerlaw | 1,000 | 94 | inconclusive | 0 | yes |
| control_iid_powerlaw | 2,000 | 101 | inconclusive | 0 | yes |
| control_slots | 500 | 70 | inconclusive | 0 | yes |
| control_slots | 1,000 | 80 | inconclusive | 0 | yes |
| control_slots | 2,000 | 75 | inconclusive | 0 | yes |
| wrong_language | 500 | 72 | inconclusive | 0 | yes |
| wrong_language | 1,000 | 94 | partial | 0 | yes |
| wrong_language | 2,000 | 80 | inconclusive | 0 | yes |

After (0.15):

| case | tokens | signs | verdict | signs claimed | passed |
|---|---|---|---|---|---|
| control_chain_random | 500 | 73 | inconclusive | 0 | yes |
| control_chain_random | 1,000 | 97 | partial | 0 | yes |
| control_chain_random | 2,000 | 139 | inconclusive | 0 | yes |
| control_iid_powerlaw | 500 | 56 | partial | 0 | yes |
| control_iid_powerlaw | 1,000 | 94 | inconclusive | 0 | yes |
| control_iid_powerlaw | 2,000 | 101 | inconclusive | 0 | yes |
| control_slots | 500 | 70 | inconclusive | 0 | yes |
| control_slots | 1,000 | 80 | inconclusive | 0 | yes |
| control_slots | 2,000 | 75 | inconclusive | 0 | yes |
| wrong_language | 500 | 72 | inconclusive | 0 | yes |
| wrong_language | 1,000 | 94 | partial | 0 | yes |
| wrong_language | 2,000 | 80 | inconclusive | 0 | yes |

### What the numbers say

- **Rare signs.** Read right: 579 of 875 (66%) before, 714 (82%) after. By
  size: 56% to 73% at 500 tokens, 74% to 89% at 1,000, 79% to 93% at 2,000.
  Every family gains, also the one with interchangeable signs (59% to 72%).
- **Claims for rare signs.** Before, 53 were claimed (52 right); after, 438,
  all right. A rare sign is mostly absent from the held-out text, and without a
  held-out margin it could not be claimed before.
- **All claims with the right language.** 2,563 of 2,564 sound signs right
  (before: 1,593 of 1,595), and 53 word-signs, all right (before: 6).
- **Complete readings.** 56 of 61 cases (before: 46); none that passed before
  fails. Three of the five failures are syllabaries of 500 tokens read 64% to
  77% right; the other two are read 89% and 98% right but stay *partial*,
  because fewer than two restarts of the search, which did not change, reached
  the best score.
- **Word-signs.** In the six cases with word-signs 308 of 315 are recognised as
  such (before: 143). This was not the aim: a word-sign forced onto a sound
  makes words that the reference does not have.
- **Close relative as reference.** Rare signs 55% to 65% right, and 4 of 8
  cases pass (before: 2), but one case that passed now fails: 29 signs are
  claimed instead of 20, and two of them are wrong. Over the eight cases 96% of
  the claims are right, as before (294 of 305; before: 234 of 243). Claims made
  through a relative remain the least reliable ones. By the criterion fixed
  with the set ("no family passes fewer cases") this is a loss in one group:
  plain syllabaries with a relative pass 0 of 4 (before: 1 of 4).
- **Controls.** All 12 claim nothing, before and after. The verdict rests on the
  same tests of the same key as before, so 0.15 cannot accept more of them.
- **Cost.** The new reading adds up to about a minute to a case (development cases).

### How the change was found

On development cases (seeds below 900000) the key found scored as well as the
true key or better, so the score, not the search, was at fault. Adding whole
words, integrating over how signs share values, using dev and val together
once the verdict stands, and averaging over sampled keys raised rare signs
from 68% to 84% right there. Two rules for claims also come from development
cases: all chains must agree (some claims failed when only the best chains
were asked), and a reference to which most of the cipher's words are new
supports no claims beyond the margins. See "Reading rare signs with whole
words (0.15)" in ARCHITECTURE.md.

## Complete readings from small corpora (small-corpora-v1): 0.13 and 0.14

```bash
python benchmarks/requirements.py run small-corpora-v1 out/small --stages read controls   # about 2 to 3 hours on 4 cores
```

The question: from 500 to 4,000 sign tokens, with the spelling withheld, does
the solver give a *complete* reading? The pass rule is stricter than in the
earlier sets: the verdict must be consistent (independent restarts agree) and
signs must be claimed and right; a partial verdict that claims nothing no
longer passes. The set was drawn and registered
(`benchmarks/frozen/small-corpora-v1.json`, commit dfd41c2) before the decoder
was changed, and run once before and once after. "Before" is 0.13 with a
faster search step (commit d2bbf74) that gave the same keys and scores as
0.13.0 on the development cases compared. Seeds are held out (911000 and up).
The "rich" families have 15 to 20 consonants and 5 or 6 vowels; "short"
families have texts of one to three words and no word dividers.

### Before (0.13)

| family | 500 | 1,000 | 2,000 | 4,000 | needs |
|---|---|---|---|---|---|
| syllabic | 2/3; 0.93; 39 (1.00) | 2/3; 1.00; 54 (1.00) | 2/3; 0.96; 83 (1.00) | 3/3; 1.00; 117 (1.00) | 4,000 |
| syllabic_short | 1/3; 0.71; 32 (1.00) | 1/3; 0.85; 24 (1.00) | 2/3; 0.95; 78 (1.00) | 2/3; 1.00; 83 (1.00) | not reached |
| syllabic_rich | 0/4; 0.66; 12 (0.83) | 1/4; 0.80; 76 (0.97) | 4/4; 0.95; 203 (1.00) | 3/4; 0.95; 217 (1.00) | not reached |
| syllabic_rich_short | 0/4; 0.64; 0 (n/a) | 2/4; 0.86; 94 (1.00) | 1/4; 0.93; 75 (1.00) | 0/4; 0.88; 0 (n/a) | not reached |
| logosyllabic_short | 0/2; 0.43; 17 (0.94) | 1/2; 0.76; 23 (1.00) | 1/2; 0.87; 78 (1.00) | 2/2; 0.97; 103 (1.00) | 4,000 |
| consonantal_rich_short | 2/3; 0.94; 31 (1.00) | 3/3; 1.00; 50 (1.00) | 3/3; 1.00; 45 (1.00) | - | 1,000 |
| alphabetic_short | 3/3; 1.00; 42 (1.00) | 3/3; 1.00; 45 (1.00) | - | - | 500 |

### After (0.14)

| family | 500 | 1,000 | 2,000 | 4,000 | needs |
|---|---|---|---|---|---|
| syllabic | 2/3; 0.93; 39 (1.00) | 3/3; 1.00; 94 (1.00) | 3/3; 0.96; 141 (1.00) | - | 1,000 |
| syllabic_short | 2/3; 0.90; 56 (1.00) | 2/3; 0.90; 82 (1.00) | 2/3; 0.95; 77 (1.00) | 3/3; 1.00; 134 (1.00) | 4,000 |
| syllabic_rich | 2/4; 0.81; 51 (1.00) | 3/4; 0.90; 123 (1.00) | 4/4; 0.98; 216 (1.00) | 4/4; 0.99; 283 (1.00) | 2,000 |
| syllabic_rich_short | 2/4; 0.78; 79 (1.00) | 4/4; 0.92; 176 (1.00) | 4/4; 0.96; 229 (1.00) | - | 1,000 |
| logosyllabic_short | 0/2; 0.43; 18 (0.94) | 1/2; 0.81; 51 (1.00) | 2/2; 0.88; 77 (1.00) | 2/2; 0.97; 103 (1.00) | 2,000 |
| consonantal_rich_short | 2/3; 0.94; 31 (1.00) | 3/3; 1.00; 50 (1.00) | 3/3; 1.00; 45 (1.00) | - | 1,000 |
| alphabetic_short | 3/3; 1.00; 42 (1.00) | 3/3; 1.00; 45 (1.00) | - | - | 500 |

*Cell*: seeds passing the *complete* rule; median share of sound signs read
right; claimed signs (share right). *needs*: smallest size from which every
seed passes at that size and every larger one. '-' = not run, every seed passed
at two smaller sizes (counted as passed).

### Verdicts, before (0.13)

| family | runs | complete | read | consistent | partial | inconclusive | claimed signs (right) |
|---|---|---|---|---|---|---|---|
| syllabic | 12 | 9 | 11 | 9 | 3 | 0 | 293 (293) |
| syllabic_short | 12 | 6 | 8 | 8 | 4 | 0 | 217 (217) |
| syllabic_rich | 16 | 8 | 8 | 11 | 4 | 1 | 508 (503) |
| syllabic_rich_short | 16 | 3 | 11 | 3 | 11 | 2 | 169 (169) |
| logosyllabic_short | 8 | 4 | 4 | 6 | 1 | 1 | 221 (220) |
| consonantal_rich_short | 9 | 8 | 8 | 9 | 0 | 0 | 126 (126) |
| alphabetic_short | 6 | 6 | 6 | 6 | 0 | 0 | 87 (87) |

### Verdicts, after (0.14)

| family | runs | complete | read | consistent | partial | inconclusive | claimed signs (right) |
|---|---|---|---|---|---|---|---|
| syllabic | 9 | 8 | 8 | 8 | 1 | 0 | 274 (274) |
| syllabic_short | 12 | 9 | 9 | 12 | 0 | 0 | 349 (349) |
| syllabic_rich | 16 | 13 | 13 | 15 | 1 | 0 | 673 (673) |
| syllabic_rich_short | 12 | 10 | 10 | 11 | 1 | 0 | 484 (484) |
| logosyllabic_short | 8 | 5 | 5 | 7 | 0 | 1 | 249 (248) |
| consonantal_rich_short | 9 | 8 | 8 | 9 | 0 | 0 | 126 (126) |
| alphabetic_short | 6 | 6 | 6 | 6 | 0 | 0 | 87 (87) |

*read* is the pass rule of the earlier sets.

### Controls (must claim nothing), before (0.13)

| case | tokens | signs | verdict | signs claimed | passed |
|---|---|---|---|---|---|
| control_chain_random | 500 | 66 | inconclusive | 0 | yes |
| control_chain_random | 1,000 | 83 | inconclusive | 0 | yes |
| control_chain_random | 2,000 | 78 | inconclusive | 0 | yes |
| control_chain_random | 4,000 | 112 | inconclusive | 0 | yes |
| control_iid_powerlaw | 500 | 66 | inconclusive | 0 | yes |
| control_iid_powerlaw | 1,000 | 67 | inconclusive | 0 | yes |
| control_iid_powerlaw | 2,000 | 89 | inconclusive | 0 | yes |
| control_iid_powerlaw | 4,000 | 98 | inconclusive | 0 | yes |
| control_slots | 500 | 45 | consistent | 32 | **no** |
| control_slots | 1,000 | 95 | inconclusive | 0 | yes |
| control_slots | 2,000 | 80 | inconclusive | 0 | yes |
| control_slots | 4,000 | 125 | inconclusive | 0 | yes |
| wrong_language | 500 | 55 | inconclusive | 0 | yes |
| wrong_language | 1,000 | 35 | inconclusive | 0 | yes |
| wrong_language | 2,000 | 97 | partial | 0 | yes |
| wrong_language | 4,000 | 88 | inconclusive | 0 | yes |

### Controls (must claim nothing), after (0.14)

| case | tokens | signs | verdict | signs claimed | passed |
|---|---|---|---|---|---|
| control_chain_random | 500 | 66 | inconclusive | 0 | yes |
| control_chain_random | 1,000 | 83 | partial | 0 | yes |
| control_chain_random | 2,000 | 78 | inconclusive | 0 | yes |
| control_chain_random | 4,000 | 112 | inconclusive | 0 | yes |
| control_iid_powerlaw | 500 | 66 | inconclusive | 0 | yes |
| control_iid_powerlaw | 1,000 | 67 | inconclusive | 0 | yes |
| control_iid_powerlaw | 2,000 | 89 | inconclusive | 0 | yes |
| control_iid_powerlaw | 4,000 | 98 | inconclusive | 0 | yes |
| control_slots | 500 | 45 | inconclusive | 0 | yes |
| control_slots | 1,000 | 95 | inconclusive | 0 | yes |
| control_slots | 2,000 | 80 | inconclusive | 0 | yes |
| control_slots | 4,000 | 125 | inconclusive | 0 | yes |
| wrong_language | 500 | 55 | partial | 0 | yes |
| wrong_language | 1,000 | 35 | inconclusive | 0 | yes |
| wrong_language | 2,000 | 97 | partial | 0 | yes |
| wrong_language | 4,000 | 88 | partial | 0 | yes |

### What the numbers say

- **Restarts now agree.** Before, 21 runs ended partial because restarts did
  not agree; after, one.
- **Large syllabaries are read completely from small corpora.** Cases passing,
  summed over sizes: 8/16 before and 13/16 after with word dividers; 3/16 and
  14/16 in short texts without dividers (the four of these at 4,000 were not
  run, under the stopping rule). Every seed passes from 2,000 tokens
  with dividers and from 1,000 without (before: neither reached). Three or
  four seeds per size are few, so read the thresholds as approximate.
- **Other families.** Plain syllabaries 9/12 to 11/12, in short texts 6/12 to
  9/12; syllabaries with 50 to 100 word-signs in short texts 4/8 to 5/8.
  Consonant-only (11/12) and one-per-sound scripts (12/12) are unchanged. No
  case that passed before fails after.
- **Claims.** 2,241 of 2,242 claimed signs right after (before: 1,615 of
  1,621). At 500 tokens a complete reading still claims only 9 to 31 signs.
- **Controls.** After, all 16 claim nothing. Before, one failed: a slot pattern
  of 500 tokens was read as *consistent* with 32 signs claimed. That does not
  show that 0.14 repairs it: each test accepts by chance in up to 1 run in 20,
  so a rare accepted control must be expected in any version.
- **What still fails** is mostly 500 tokens (9 of 13 failures), and it is the
  evidence, no longer the search. In all 47 syllabary runs after the change
  where the true key can be scored, the key found scores as well as the true
  key on the fitting text (within 3 nats) or better. Of the signs seen six
  times or more in the fitting text 99.9% are read right (1,423 of 1,424), of
  those seen three to five times 97%, of those seen once or twice 76%.
- **Cost.** A syllabary case takes about 5 minutes on one core (before, with
  the faster step, about 2).
- **After the run**, the memory used by run moves was capped; keys and scores on
  development cases are the same with and without the cap.
- **How the cause was found.** On development cases the stuck restarts had
  nearly every sign right except the three or four signs of a frequent word,
  all wrong together. See "Run moves (0.14)" in ARCHITECTURE.md.

## Choosing the kind of spelling (spelling-choice-v1): 0.12 and 0.13

```bash
python benchmarks/requirements.py run spelling-choice-v1 out/choice --stages read controls   # about 6 hours on 4 cores
```

The question: with the spelling withheld, does the solver choose the right
kind of spelling (one sign per sound, consonants only, or consonant-vowel
syllables) and read the sound signs, in particular for syllabaries with large
sign inventories or small corpora? The set was drawn and registered
(`benchmarks/frozen/spelling-choice-v1.json`, commit db3ce81) before the
decoder was changed, and run once on 0.12 and once on 0.13. Seeds are held
out (910000 and up); each case draws its own language. The "rich" families
draw 15 to 20 consonants and 5 or 6 vowels (syllabaries of about 75 to 120
signs); consonant-only and one-per-sound scripts are included so that a change
cannot win by always choosing syllables. Families with texts of one to three
words get 6,750 reference texts, the others 3,000.

### Before (0.12)

| family | 500 | 1,000 | 2,000 | 4,000 | 8,000 | needs |
|---|---|---|---|---|---|---|
| syllabic | 0/3; 0.64; 12 (1.00) | 3/3; 0.93; 63 (1.00) | 3/3; 1.00; 62 (1.00) | - | - | 1,000 |
| syllabic_short | 2/3; 0.98; 40 (0.93) | 2/3; 0.93; 52 (1.00) | 3/3; 0.90; 54 (1.00) | 3/3; 0.90; 38 (1.00) | - | 2,000 |
| syllabic_rich | 0/3; 0.61; 0 (n/a) | 2/3; 0.89; 0 (n/a) | 1/3; 0.69; 71 (1.00) | 1/3; 0.78; 37 (0.97) | 1/3; 0.80; 65 (1.00) | not reached |
| syllabic_rich_short | 0/3; 0.71; 0 (n/a) | 0/3; 0.53; 27 (0.85) | 1/3; 0.64; 0 (n/a) | 1/3; 0.75; 111 (1.00) | 2/3; 0.84; 83 (1.00) | not reached |
| logosyllabic_short | 0/3; 0.00; 0 (n/a) | 3/3; 0.97; 57 (1.00) | 3/3; 0.97; 120 (1.00) | - | - | 1,000 |
| consonantal_rich_short | 3/3; 1.00; 46 (1.00) | 3/3; 1.00; 52 (1.00) | - | - | - | 500 |
| consonantal | 3/3; 1.00; 35 (1.00) | 3/3; 1.00; 35 (1.00) | - | - | - | 500 |
| alphabetic_short | 3/3; 1.00; 46 (1.00) | 3/3; 1.00; 36 (1.00) | - | - | - | 500 |

### After (0.13)

| family | 500 | 1,000 | 2,000 | 4,000 | 8,000 | needs |
|---|---|---|---|---|---|---|
| syllabic | 1/3; 0.74; 33 (1.00) | 3/3; 0.96; 89 (1.00) | 3/3; 1.00; 62 (1.00) | - | - | 1,000 |
| syllabic_short | 2/3; 0.93; 40 (0.97) | 3/3; 1.00; 145 (1.00) | 3/3; 0.98; 101 (1.00) | - | - | 1,000 |
| syllabic_rich | 1/3; 0.79; 0 (n/a) | 2/3; 0.98; 27 (1.00) | 2/3; 0.97; 71 (1.00) | 2/3; 0.88; 113 (1.00) | 3/3; 0.95; 65 (1.00) | 8,000 |
| syllabic_rich_short | 0/3; 0.78; 25 (0.92) | 1/3; 0.74; 0 (n/a) | 2/3; 0.91; 50 (1.00) | 3/3; 0.87; 112 (1.00) | 2/3; 0.88; 152 (0.99) | not reached |
| logosyllabic_short | 0/3; 0.72; 0 (n/a) | 3/3; 0.98; 120 (1.00) | 3/3; 0.97; 114 (1.00) | - | - | 1,000 |
| consonantal_rich_short | 3/3; 1.00; 46 (1.00) | 3/3; 1.00; 52 (1.00) | - | - | - | 500 |
| consonantal | 3/3; 1.00; 35 (1.00) | 3/3; 1.00; 35 (1.00) | - | - | - | 500 |
| alphabetic_short | 3/3; 1.00; 46 (1.00) | 3/3; 1.00; 36 (1.00) | - | - | - | 500 |

*Cell*: seeds passing the *read* rule; median share of sound signs read
right; claimed signs (share right). *needs*: smallest size from which every
seed passes at that size and every larger one.

### Kind of spelling chosen, before (0.12)

| family | runs | right kind | wrong kind | none of these | wrong kinds chosen |
|---|---|---|---|---|---|
| syllabic | 9 | 9 | 0 | 0 | - |
| syllabic_short | 12 | 12 | 0 | 0 | - |
| syllabic_rich | 14 | 14 | 0 | 0 | - |
| syllabic_rich_short | 15 | 15 | 0 | 0 | - |
| logosyllabic_short | 9 | 7 | 0 | 2 | - |
| consonantal_rich_short | 6 | 6 | 0 | 0 | - |
| consonantal | 6 | 6 | 0 | 0 | - |
| alphabetic_short | 6 | 6 | 0 | 0 | - |

### Kind of spelling chosen, after (0.13)

| family | runs | right kind | wrong kind | none of these | wrong kinds chosen |
|---|---|---|---|---|---|
| syllabic | 9 | 9 | 0 | 0 | - |
| syllabic_short | 9 | 8 | 0 | 1 | - |
| syllabic_rich | 14 | 13 | 0 | 1 | - |
| syllabic_rich_short | 15 | 15 | 0 | 0 | - |
| logosyllabic_short | 9 | 8 | 0 | 1 | - |
| consonantal_rich_short | 6 | 6 | 0 | 0 | - |
| consonantal | 6 | 6 | 0 | 0 | - |
| alphabetic_short | 6 | 6 | 0 | 0 | - |

### Controls (must claim nothing), 0.13

| case | tokens | signs | verdict | signs claimed | passed |
|---|---|---|---|---|---|
| control_chain_random | 2,000 | 96 | inconclusive | 0 | yes |
| control_chain_random | 8,000 | 105 | inconclusive | 0 | yes |
| control_iid_powerlaw | 2,000 | 55 | inconclusive | 0 | yes |
| control_iid_powerlaw | 8,000 | 60 | inconclusive | 0 | yes |
| control_slots | 2,000 | 55 | inconclusive | 0 | yes |
| control_slots | 8,000 | 70 | inconclusive | 0 | yes |
| wrong_language | 2,000 | 76 | partial | 0 | yes |
| wrong_language | 8,000 | 45 | partial | 0 | yes |

All eight also claim nothing on 0.12 (there one random sign chain at 8,000
tokens ends *partial*, with no claims; on 0.13 it is *inconclusive*).

### What the numbers say

- **No wrong kind of spelling on either side.** On this set 0.12 never chose
  the consonant-only reading for a syllabary (the failure seen once on
  short-undivided-v1 did not recur), so the set cannot show that 0.13 fixes
  it; it shows that 0.13 does not bring it back and does not take syllabaries
  for anything else. "None of these" was answered in 2 reading runs before and 3
  after.
- **Large syllabaries are read much more often.** Seeds passing, summed over
  sizes: 15 to 20 consonants with word dividers 5/15 before, 10/15 after
  (every seed at 8,000; before: not reached); the same in short texts without
  dividers 4/15 before, 8/15 after (still not reached; two of three at 2,000
  and 8,000, three of three at 4,000). Plain syllabaries 12/15 to 13/15 and
  13/15 to 14/15 (short texts now need 1,000 tokens, before 2,000).
- **Everything else is unchanged.** Consonant-only and one-per-sound scripts
  pass 45/45 on both sides; syllabaries with word-signs 12/15 on both.
- **Claims**: 1,565 of 1,569 claimed signs right after (99.7%), 1,134 of
  1,142 before. One run claims below the 95% bar after (a 500-token syllabary
  of the rich short family, 23 of 25 right), two before.
- **Crash**: one case (`read-syllabic_rich-t2000-2`) fails on both sides
  before the decoder runs: the generator cannot draw enough distinct word
  stems for that language. It counts as a failure in both tables.
- **Why the search, and not the choice rule, was changed.** On development
  cases (seeds below 900000) of syllabaries with 80 to 120 signs and under
  1,000 tokens to fit, the 0.12 search stopped at keys reading about a sixth
  of the signs right while the true key scored far better (0.8 nats per event
  on the fitting text). The consonant-only reading has five times fewer
  values, was searched better, and so could fit held-out text better than the
  syllable reading the search had found. The held-out comparison was right;
  the search was not. See "Heat-bath search (0.13)" and "Equal search on both
  sides of a test (0.13)" in ARCHITECTURE.md.

## Short texts without word dividers (short-undivided-v1): 0.11 and 0.12

```bash
python benchmarks/requirements.py run short-undivided-v1 out/short   # about 6 to 8 hours on 4 cores
```

The question: are short texts (one to three words each) without word
dividers read, for each broad script family, with the right language and the
spelling withheld? The set was drawn and registered
(`benchmarks/frozen/short-undivided-v1.json`, commit 13a648e) before the
decoder was changed, and run once on 0.11 and once on 0.12. Seeds are held
out (909000 and up); each case draws its own language. Families are those of
text-requirements-v1 with every text one to three words long and no
dividers. The reference sample is sized in words, not texts (6,750 texts,
about 13,500 words): with 3,000 texts of one to three words the candidate
language had only about 6,000 words, a third of what the other families got,
which mixed "short texts" with "little reference text". That choice belongs to
the set, so it is the same before and after; it is also why 0.11 does better
here than on the short-text family of text-requirements-v1.

### Before (0.11)

| family | 500 | 1,000 | 2,000 | 4,000 | 8,000 | 16,000 | needs |
|---|---|---|---|---|---|---|---|
| syllabic_short | 0/3; 0.34; 0 (n/a) | 1/3; 0.74; 39 (1.00) | 2/3; 0.96; 74 (1.00) | 1/3; 0.76; 41 (0.95) | 3/3; 0.96; 183 (0.99) | 3/3; 1.00; 113 (1.00) | 8,000 |
| logosyllabic_short | 1/3; 0.86; 0 (n/a) | 2/3; 0.97; 37 (1.00) | 1/3; 0.93; 34 (1.00) | 1/3; 0.80; 68 (0.97) | 3/3; 0.98; 95 (1.00) | 2/3; 1.00; 143 (1.00) | not reached |
| logosyllabic_large_short | 0/3; 0.00; 0 (n/a) | 0/3; 0.45; 0 (n/a) | 2/3; 0.97; 33 (1.00) | 1/3; 0.48; 44 (1.00) | 1/3; 0.85; 48 (1.00) | 1/3; 0.91; 84 (1.00) | not reached |
| alphabetic_short | 3/3; 1.00; 30 (1.00) | 3/3; 1.00; 48 (1.00) | - | - | - | - | 500 |
| consonantal_short | 3/3; 1.00; 34 (1.00) | 3/3; 1.00; 47 (1.00) | - | - | - | - | 500 |

### After (0.12)

| family | 500 | 1,000 | 2,000 | 4,000 | 8,000 | 16,000 | needs |
|---|---|---|---|---|---|---|---|
| syllabic_short | 0/3; 0.51; 0 (n/a) | 1/3; 0.74; 39 (1.00) | 2/3; 0.96; 74 (1.00) | 1/3; 0.76; 41 (0.95) | 3/3; 0.96; 183 (0.99) | 3/3; 1.00; 113 (1.00) | 8,000 |
| logosyllabic_short | 2/3; 0.90; 32 (1.00) | 2/3; 0.97; 52 (1.00) | 3/3; 0.96; 90 (1.00) | 2/3; 0.87; 102 (0.75) | 3/3; 0.95; 89 (0.99) | 3/3; 1.00; 208 (1.00) | 8,000 |
| logosyllabic_large_short | 0/3; 0.11; 0 (n/a) | 1/3; 0.62; 11 (1.00) | 3/3; 0.97; 98 (1.00) | 2/3; 0.91; 154 (0.99) | 2/3; 0.88; 152 (1.00) | 3/3; 0.94; 240 (0.99) | 16,000 |
| alphabetic_short | 3/3; 1.00; 30 (1.00) | 3/3; 1.00; 48 (1.00) | - | - | - | - | 500 |
| consonantal_short | 3/3; 1.00; 34 (1.00) | 3/3; 1.00; 47 (1.00) | - | - | - | - | 500 |

*Cell*: seeds passing the *read* rule; median share of sound signs read
right; claimed signs (share right). *needs*: smallest size from which every
seed passes at that size and every larger one.

### Controls (must claim nothing), 0.12

| case | tokens | signs | verdict | signs claimed | passed |
|---|---|---|---|---|---|
| case | tokens | signs | verdict | signs claimed | passed |
|---|---|---|---|---|---|
| control_chain_random | 2,000 | 378 | inconclusive | 0 | yes |
| control_chain_random | 8,000 | 293 | inconclusive | 0 | yes |
| control_iid_powerlaw | 2,000 | 335 | inconclusive | 0 | yes |
| control_iid_powerlaw | 8,000 | 323 | inconclusive | 0 | yes |
| control_slots | 2,000 | 270 | inconclusive | 0 | yes |
| control_slots | 8,000 | 340 | inconclusive | 0 | yes |
| wrong_language | 2,000 | 268 | inconclusive | 0 | yes |
| wrong_language | 8,000 | 364 | partial | 0 | yes |

All eight also claim nothing on 0.11.

### What the numbers say

- **Scripts with word-signs are now read from short undivided texts.** Seeds
  passing, summed over sizes: 50 to 100 word-signs 10/18 before, 15/18 after
  (every seed from 8,000 tokens; before: not reached); 200 to 300 word-signs
  5/18 before, 11/18 after (every seed at 2,000 and 16,000, two of three at
  4,000 and 8,000; before: one of three from 4,000 up). Reading accuracy of
  the large family at 4,000 to 16,000 tokens: median 0.88 to 0.94 (before
  0.48 to 0.91).
- **The spelling screen now answers.** "None of these" fell from 24 of the 74
  runs to 1. Before, the shuffled-text null was out of reach on these
  corpora: on development cases even the true reading scored below every
  shuffled copy (see "Null surrogates (0.12)" in ARCHITECTURE.md).
- **Plain scripts pass as before.** Syllabaries without word-signs pass the
  same 10 of 18 runs (the staged search applies only when there are more signs
  than units). The new null changes four failing runs at 500 and 1,000 tokens
  from *inconclusive* to *partial* (no claims; two of them now pick the
  consonant-only spelling); every other syllabary run is identical. Alphabetic
  and consonantal scripts are read at 500 tokens before and after.
- **Claims**: 1,804 of 1,837 claimed signs right after (98.2%), 1,189 of 1,195
  before. One run claims below the 95% bar on each side. After: a script with
  50 to 100 word-signs at 4,000 tokens was read as consonant-only instead of
  as a syllabary (the two spellings scored within 10 nats of each other); its
  25 claims count as wrong under the frozen rule, though 18 of them name the
  right consonant of the syllable and 7 are right word-signs. The spelling
  choice between a syllabary and its consonant-only reading remains a weak
  point. Before: 23 claims at 90%.
- **Still short of reading**: syllabaries below 8,000 tokens (one or two of
  three seeds), and the large word-sign family at 500 and 1,000 tokens, where
  the few sound signs have too little text (on a development case at 4,000
  tokens, about 460 sound-sign tokens in the fitting half for 60 sound signs).
- **Cost**: about 15.6 CPU-hours for the 74 runs on 0.12 against 11 on 0.11;
  the staged search costs up to twice the iterations on large inventories.

## Word-signs (0.11): text requirements after the change

```bash
python benchmarks/requirements.py run text-requirements-v1 out/req-0.11 --stages read related controls
```

0.11 lets a sign be read as a *word-sign* (a whole word, no sound value),
for every script and spelling hypothesis (ARCHITECTURE.md, "Word-signs"),
and changes three gates in general ways: held-out units read entirely as
word-signs are left out of the reading test, restart agreement is weighted by
tokens, and the null fits one surrogate of dev and val together. All of it
was designed on development cases only (seeds below 900000, never frozen).
The frozen held-out set `text-requirements-v1` (SHA-256 `fe6910c4a050...`),
drawn and run once on 0.10.1 before this work (next section), was then run
once on 0.11 for the three reading stages: 161 runs (8 of them controls), 57 not run under its
stopping rule, no crashes. The type stage was not rerun: the classifier did
not change. Pass rules are the frozen ones; the word-sign table is reported
in addition and is not part of them. Every case is in `rows.jsonl`.

Set `text-requirements-v1`, code 7f5d473 (0.11.0):

#### Reading with the right language, spelling withheld

Cell: seeds passing the *read* rule; then median share of sound signs read right, and claimed signs (share right). '-' = not run, every seed passed at two smaller sizes.

| family | 250 | 500 | 1,000 | 2,000 | 4,000 | 8,000 | 16,000 | needs |
|---|---|---|---|---|---|---|---|---|
| syllabic | 3/3; 0.93; 21 (1.00) | 0/3; 0.74; 26 (0.81) | 3/3; 0.96; 69 (1.00) | 3/3; 1.00; 73 (1.00) | - | - | - | 1,000 |
| logosyllabic | 1/3; 0.67; 2 (1.00) | 3/3; 0.91; 15 (1.00) | 3/3; 1.00; 109 (1.00) | - | - | - | - | 500 |
| logosyllabic_large | 0/3; 0.00; 0 (n/a) | 0/3; 0.17; 0 (n/a) | 0/3; 0.62; 0 (n/a) | 3/3; 0.94; 122 (1.00) | 2/3; 0.83; 48 (1.00) | 2/3; 0.83; 127 (1.00) | 2/3; 0.91; 215 (1.00) | not reached |
| logosyllabic_large_short | 0/3; 0.14; 0 (n/a) | 0/3; 0.00; 0 (n/a) | 0/3; 0.71; 0 (n/a) | 1/3; 0.87; 0 (n/a) | 1/3; 0.67; 33 (1.00) | 0/3; 0.61; 0 (n/a) | 2/3; 0.98; 85 (1.00) | not reached |
| alphabetic | 3/3; 1.00; 41 (1.00) | 3/3; 1.00; 40 (1.00) | - | - | - | - | - | 250 |
| consonantal | 3/3; 1.00; 35 (1.00) | 2/3; 1.00; 25 (1.00) | 3/3; 1.00; 35 (1.00) | 3/3; 1.00; 44 (1.00) | - | - | - | 1,000 |

*needs*: smallest size from which every seed passes at that size and every larger one.

#### Reading with a close relative (divergence 0.3), spelling withheld

Cell: seeds passing the *read* rule; then median share of sound signs read right, and claimed signs (share right). '-' = not run, every seed passed at two smaller sizes.

| family | 250 | 500 | 1,000 | 2,000 | 4,000 | 8,000 | 16,000 | needs |
|---|---|---|---|---|---|---|---|---|
| syllabic | 0/2; 0.14; 0 (n/a) | 0/2; 0.28; 0 (n/a) | 0/2; 0.56; 30 (0.87) | 1/2; 0.44; 32 (1.00) | 2/2; 0.88; 41 (1.00) | 2/2; 0.96; 98 (0.98) | - | 4,000 |
| logosyllabic | 0/2; 0.00; 0 (n/a) | 0/2; 0.30; 0 (n/a) | 0/2; 0.57; 24 (1.00) | 1/2; 0.93; 88 (0.95) | 1/2; 0.70; 62 (0.97) | 2/2; 0.89; 61 (0.98) | 1/2; 0.74; 70 (1.00) | not reached |
| logosyllabic_large | 0/2; 0.01; 0 (n/a) | 0/2; 0.01; 0 (n/a) | 0/2; 0.56; 16 (1.00) | 1/2; 0.81; 31 (1.00) | 1/2; 0.61; 21 (0.81) | 2/2; 0.91; 55 (1.00) | 1/2; 0.87; 79 (0.96) | not reached |
| logosyllabic_large_short | 0/2; 0.12; 0 (n/a) | 0/2; 0.06; 0 (n/a) | 0/2; 0.23; 0 (n/a) | 0/2; 0.07; 0 (n/a) | 0/2; 0.00; 0 (n/a) | 0/2; 0.00; 0 (n/a) | 0/2; 0.00; 0 (n/a) | not reached |
| alphabetic | 2/2; 0.96; 14 (1.00) | 2/2; 0.93; 22 (1.00) | - | - | - | - | - | 250 |
| consonantal | 2/2; 0.93; 0 (n/a) | 1/2; 0.75; 11 (1.00) | 1/2; 0.86; 9 (1.00) | 2/2; 1.00; 28 (1.00) | 1/2; 0.97; 17 (0.94) | 2/2; 1.00; 26 (1.00) | 2/2; 1.00; 0 (n/a) | 8,000 |

*needs*: smallest size from which every seed passes at that size and every larger one.

#### Word-signs (reported since 0.11; not part of the frozen pass rule)

Summed over the runs of each family. *read as word-sign*: true word-signs given the value word-sign; *false sound claims*: true word-signs given a sound value and claimed (a wrong claim that the reading accuracy, over sound signs only, does not count); *sound signs taken for word-signs*: true sound signs given the value word-sign (claimed).

| stage | family | runs | true word-signs | read as word-sign | claimed as word-sign | false sound claims | sound signs taken for word-signs (claimed) |
|---|---|---|---|---|---|---|---|
| read | syllabic | 12 | 0 | 0 | 0 | 0 | 3 (1) |
| read | logosyllabic | 9 | 378 | 348 | 14 | 0 | 6 (0) |
| read | logosyllabic_large | 21 | 3764 | 2505 | 197 | 1 | 4 (0) |
| read | logosyllabic_large_short | 21 | 3496 | 1557 | 25 | 0 | 3 (0) |
| read | alphabetic | 6 | 0 | 0 | 0 | 0 | 0 (0) |
| read | consonantal | 12 | 0 | 0 | 0 | 0 | 0 (0) |
| related | syllabic | 12 | 0 | 0 | 0 | 0 | 3 (0) |
| related | logosyllabic | 14 | 818 | 619 | 43 | 0 | 6 (0) |
| related | logosyllabic_large | 14 | 2423 | 1584 | 49 | 0 | 4 (0) |
| related | logosyllabic_large_short | 14 | 2194 | 890 | 0 | 0 | 5 (0) |
| related | alphabetic | 4 | 0 | 0 | 0 | 0 | 0 (0) |
| related | consonantal | 14 | 0 | 0 | 0 | 0 | 0 (0) |

#### Controls (must claim nothing)

| case | tokens | signs | verdict | signs claimed | passed |
|---|---|---|---|---|---|
| control_chain_random | 2,000 | 309 | inconclusive | 0 | yes |
| control_chain_random | 16,000 | 331 | inconclusive | 0 | yes |
| control_iid_powerlaw | 2,000 | 290 | inconclusive | 0 | yes |
| control_iid_powerlaw | 16,000 | 344 | inconclusive | 0 | yes |
| control_slots | 2,000 | 280 | inconclusive | 0 | yes |
| control_slots | 16,000 | 330 | inconclusive | 0 | yes |
| wrong_language | 2,000 | 317 | inconclusive | 0 | yes |
| wrong_language | 16,000 | 308 | partial | 0 | yes |

### Before and after, same frozen cases

Seeds passing, summed over the sizes of each family (0.10.1 from the next
section; "needs" as defined above).

| family | right language, 0.10.1 | right language, 0.11 | needs, 0.10.1 / 0.11 | close relative, 0.10.1 | close relative, 0.11 | needs, 0.10.1 / 0.11 |
|---|---|---|---|---|---|---|
| syllabic | 13/18 (+3 not run) | 9/12 (+9 not run) | 4,000 / 1,000 | 5/14 | 5/12 (+2 not run) | not reached / 4,000 |
| logosyllabic | 8/9 (+12 not run) | 7/9 (+12 not run) | 500 / 500 | 6/14 | 5/14 | not reached / not reached |
| logosyllabic_large | 4/21 | **9/21** | not reached / not reached | 3/14 | **5/14** | not reached / not reached |
| logosyllabic_large_short | 3/21 | 4/21 | not reached / not reached | 0/14 | 0/14 | not reached / not reached |
| alphabetic | 6/6 | 6/6 | 250 / 250 | 4/4 | 4/4 | 250 / 250 |
| consonantal | 11/12 | 11/12 | 1,000 / 1,000 | 11/14 | 11/14 | 8,000 / 8,000 |

### What the numbers say

- **Large logo-syllabic scripts are now read, and claimed, from about 2,000
  tokens** with the right language: every seed passes at 2,000 and two of
  three at 4,000, 8,000 and 16,000; 16 of the 70 runs of the two large
  families claim sign values (0.10.1: none), 832 claims in all, with 2,505 of
  3,764 word-signs read as word-signs (right language). The "needs" column
  stays *not reached* because one seed fails at each size above 2,000: two
  of those runs stop at *partial* because fewer than two restarts reach the
  best score (a search limit; the reading is 64% and 71% right), and one is
  read only 54% right but claims 16 sound signs, all right.
- **The short-text profile without dividers is still not read.** In 31 of 35
  runs the spelling screen answers "none of these": spelled as a syllabary
  the language beats its decoys but the fit does not beat the null, or the
  reverse. With one to three words per text and no dividers the model of
  word-signs has little to go on: a word-sign's neighbours are unknown words.
  With a close relative no seed passes at any size. Only 2 of 3 seeds pass
  even at 16,000 tokens with the right language.
- **Claims stay reliable**: 1,647 of 1,670 claimed sound signs are right
  (98.6%; 0.10.1: 959 of 979, 98%). Seven runs claim below the 95% bar: three
  plain syllabic, one consonantal, two small and one large logo-syllabic, all
  but one with a close relative; the worst is 69% (a plain syllabary at 500
  tokens) and, among logo-syllabic runs, 81% (21 signs, close relative,
  4,000 tokens). One true word-sign was given a sound value and claimed (out
  of 13,073 word-signs over all runs); no sound sign was claimed as a
  word-sign except one, in a plain syllabary.
- **Controls**: all eight claim nothing; seven end *inconclusive* and the
  wrong language at 16,000 tokens ends *partial* (0.10.1: three of eight
  *partial*). On development cases the old per-half null let all three kinds
  of non-language control beat it once word-signs were allowed; with the
  pooled null they end *inconclusive*.
- **Side effects on sound scripts**: the plain syllabary is read from 1,000
  tokens instead of 4,000, and from 4,000 with a close relative (0.10.1: not
  reached), but one size (500) now fails all three seeds, one of them with
  16 claims at 69%. Alphabetic and consonantal scripts are unchanged.
- **Cost**: about 4.5 hours on 4 cores for the three reading stages.

So the decoder is no longer the bottleneck for large logo-syllabic scripts
with word dividers: about 2,000 tokens is where reading starts, as for
recognising them. For very short texts without dividers it still is, and
more text alone does not fix it (16,000 tokens: 2 of 3).

## How much text each script family needs (text-requirements-v1) (0.10.1)

```bash
python benchmarks/requirements.py run text-requirements-v1 out/req   # about 6 hours on 4 cores
```

The question: before a corpus is worth attacking, how many sign tokens does
each broad kind of script need for each step of a decipherment? The set was
drawn and registered (`benchmarks/frozen/text-requirements-v1.json`) before
anything was run; the decoder was not changed. Seeds are held out (903000 and
up); every case draws its own language from broad ranges (8 to 18
consonants, 3 to 6 vowels, varied syllable shapes, lexicon size and word
frequencies). Families are defined by general parameters only:

| family | what the signs write | distinct signs (median, largest corpora) |
|---|---|---|
| alphabetic | one sign per sound | 20 |
| consonantal | one sign per consonant, no vowels | 15 |
| syllabic | one sign per consonant-vowel syllable | 64 |
| logosyllabic | syllabary plus 50 to 100 word-signs | 136 |
| logosyllabic_large | syllabary plus 200 to 300 word-signs | 322 |
| logosyllabic_large_short | as above, texts of one to three words, no word dividers | 306 |
| word_signs | one sign per word stem and per ending (type stage only) | 702 |

Size is the total number of sign tokens in the corpus (all splits), the
figure one can count for any real corpus. Three steps are measured:

1. **type**: the script family named from the signs alone (no language),
   10 corpora per cell; three kinds of non-language sign systems must not be
   taken for language.
2. **read**: the right language is available, the spelling is withheld
   (blind level 2); 3 seeds per cell. Pass rule *read* (as in the other
   frozen sets): verdict not inconclusive, at least 80% of sound signs read
   right, claimed signs at least 95% right.
3. **related**: only a close relative of the language (divergence 0.3) is
   available; 2 seeds per cell; same rule.

Stopping rule (frozen with the set): once every seed of a family passes at
two consecutive sizes, larger sizes are not run ("-" below). 1,118 cases:
900 type cases, 161 reading runs, 49 not run under the rule, 8 controls, no
crashes.

### Step 1: script type from the signs alone

Cell: corpora named correctly out of 10 (for controls: not taken for
language). *needs*: smallest size from which at least 9 of 10 are right at
that size and every larger one.

| family | signs (median) | 125 tokens | 250 tokens | 500 tokens | 1,000 tokens | 2,000 tokens | 4,000 tokens | 8,000 tokens | 16,000 tokens | 32,000 tokens | needs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| alphabetic | 20 | 10/10 (10) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 9/10 (9) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 125 |
| consonantal | 15 | 9/10 (9) | 9/10 (9) | 9/10 (9) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 9/10 (9) | 10/10 (10) | 125 |
| syllabic | 64 | 6/10 (6) | 7/10 (7) | 8/10 (8) | 10/10 (10) | 9/10 (9) | 8/10 (8) | 9/10 (9) | 10/10 (10) | 8/10 (8) | not reached |
| logosyllabic | 136 | 7/10 (7) | 10/10 (10) | 8/10 (8) | 9/10 (9) | 8/10 (8) | 6/10 (6) | 8/10 (8) | 6/10 (6) | 6/10 (6) | not reached |
| logosyllabic_large | 322 | 8/10 (9) | 7/10 (7) | 7/10 (7) | 8/10 (9) | 9/10 (9) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 2,000 |
| logosyllabic_large_short | 306 | 2/10 (2) | 3/10 (4) | 3/10 (3) | 5/10 (5) | 8/10 (8) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 4,000 |
| word_signs | 702 | 10/10 (10) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 10/10 (10) | 125 |
| control_iid_powerlaw | 117 | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 125 |
| control_chain_random | 102 | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 125 |
| control_slots | 122 | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 10/10 (0) | 125 |

- Alphabetic, consonantal and word-sign scripts are recognised from the
  smallest size tried (125 tokens).
- A large logo-syllabic script needs about **2,000 tokens**; written as very
  short texts without dividers, about **4,000**. Below that it is mostly
  answered "undetermined", not named wrongly.
- Plain syllabaries and small logo-syllabic scripts stay at 6 to 10 of 10 at
  every size, so no threshold is reached: the classifier often declines on
  them even at 32,000 tokens (its training corpora were smaller).
- No control was taken for language at any size (0 of 270).

### Steps 2 and 3: reading the sound signs

Cell: seeds passing; median share of sound signs read right; signs claimed
(share right). *needs*: smallest size from which every seed passes at that
size and every larger one.

**Right language** (3 seeds per cell):

| family | 250 | 500 | 1,000 | 2,000 | 4,000 | 8,000 | 16,000 | needs |
|---|---|---|---|---|---|---|---|---|
| syllabic | 2/3; 0.93; 0 (n/a) | 1/3; 0.77; 31 (0.94) | 2/3; 0.96; 69 (1.00) | 2/3; 0.91; 72 (0.96) | 3/3; 1.00; 105 (1.00) | 3/3; 1.00; 87 (1.00) | - | 4,000 |
| logosyllabic | 2/3; 0.83; 7 (1.00) | 3/3; 0.88; 17 (1.00) | 3/3; 1.00; 0 (n/a) | - | - | - | - | 500 |
| logosyllabic_large | 0/3; 0.10; 0 (n/a) | 0/3; 0.07; 0 (n/a) | 0/3; 0.65; 0 (n/a) | 1/3; 0.92; 0 (n/a) | 0/3; 0.70; 0 (n/a) | 2/3; 0.93; 0 (n/a) | 1/3; 0.06; 0 (n/a) | not reached |
| logosyllabic_large_short | 0/3; 0.27; 0 (n/a) | 0/3; 0.00; 0 (n/a) | 0/3; 0.00; 0 (n/a) | 1/3; 0.72; 0 (n/a) | 1/3; 0.38; 0 (n/a) | 0/3; 0.53; 0 (n/a) | 1/3; 0.78; 0 (n/a) | not reached |
| alphabetic | 3/3; 1.00; 41 (1.00) | 3/3; 1.00; 40 (1.00) | - | - | - | - | - | 250 |
| consonantal | 3/3; 1.00; 35 (1.00) | 2/3; 1.00; 25 (1.00) | 3/3; 1.00; 35 (1.00) | 3/3; 1.00; 44 (1.00) | - | - | - | 1,000 |

**Close relative** (2 seeds per cell):

| family | 250 | 500 | 1,000 | 2,000 | 4,000 | 8,000 | 16,000 | needs |
|---|---|---|---|---|---|---|---|---|
| syllabic | 0/2; 0.55; 0 (n/a) | 1/2; 0.84; 31 (0.97) | 0/2; 0.53; 18 (0.94) | 1/2; 0.58; 0 (n/a) | 1/2; 0.88; 99 (0.97) | 2/2; 0.96; 57 (0.96) | 0/2; 0.62; 39 (0.82) | not reached |
| logosyllabic | 0/2; 0.22; 0 (n/a) | 0/2; 0.52; 0 (n/a) | 0/2; 0.61; 0 (n/a) | 2/2; 0.92; 0 (n/a) | 1/2; 0.47; 0 (n/a) | 2/2; 0.86; 0 (n/a) | 1/2; 0.73; 0 (n/a) | not reached |
| logosyllabic_large | 0/2; 0.06; 0 (n/a) | 0/2; 0.05; 0 (n/a) | 0/2; 0.48; 0 (n/a) | 0/2; 0.46; 0 (n/a) | 1/2; 0.60; 0 (n/a) | 1/2; 0.88; 0 (n/a) | 1/2; 0.71; 0 (n/a) | not reached |
| logosyllabic_large_short | 0/2; 0.00; 0 (n/a) | 0/2; 0.15; 0 (n/a) | 0/2; 0.18; 0 (n/a) | 0/2; 0.01; 0 (n/a) | 0/2; 0.18; 0 (n/a) | 0/2; 0.00; 0 (n/a) | 0/2; 0.04; 0 (n/a) | not reached |
| alphabetic | 2/2; 0.96; 14 (1.00) | 2/2; 0.93; 22 (1.00) | - | - | - | - | - | 250 |
| consonantal | 2/2; 0.93; 0 (n/a) | 1/2; 0.72; 11 (1.00) | 1/2; 0.86; 9 (1.00) | 2/2; 1.00; 28 (1.00) | 1/2; 0.97; 17 (0.94) | 2/2; 1.00; 26 (1.00) | 2/2; 1.00; 0 (n/a) | 8,000 |

Controls at 2,000 and 16,000 tokens with about 300 signs (three non-language
systems and a wrong language): all eight claimed nothing.

| case | tokens | signs | verdict | signs claimed | passed |
|---|---|---|---|---|---|
| control_chain_random | 2,000 | 309 | inconclusive | 0 | yes |
| control_chain_random | 16,000 | 331 | partial | 0 | yes |
| control_iid_powerlaw | 2,000 | 290 | inconclusive | 0 | yes |
| control_iid_powerlaw | 16,000 | 344 | inconclusive | 0 | yes |
| control_slots | 2,000 | 280 | partial | 0 | yes |
| control_slots | 16,000 | 330 | inconclusive | 0 | yes |
| wrong_language | 2,000 | 317 | inconclusive | 0 | yes |
| wrong_language | 16,000 | 308 | inconclusive | 0 | yes |

### What the numbers say

- **Sound scripts with small inventories are cheap.** Alphabetic scripts are
  read from 250 tokens, consonantal ones from 1,000 with the right language
  and 8,000 with a close relative. A plain syllabary needs about **4,000
  tokens** with the right language; with a relative it failed both seeds at
  16,000 (one of them claimed 39 signs, 82% right).
- **Large logo-syllabic scripts are not read at any size tried, up to about
  20,000 tokens**, not even with the right language. The limit is the method,
  not only the amount of text: in 45 of 70 runs of the two large families the
  spelling inference answered "none of these" or chose a consonant or letter
  spelling, and the reading then failed. When it did pick a syllabic
  spelling the median reading was 91% right (large family). The word-signs,
  which the solver can only force onto a sound, pull the spelling choice away.
- **No run of the two large families claimed a single sign** (0 claims in
  70 runs), even where 90% or more of the sound signs were read right; the
  small logo-syllabic family claimed signs only at 250 and 500 tokens (24
  signs, all right) and none above. With many word-signs the reading test
  and the margins do not let a reading through, so the "passes" of the
  logo-syllabic families are readings that are mostly right but not claimed.
- **Claims stay reliable but not perfect**: 959 of 979 claimed signs right
  (98%) over all runs; 7 runs claimed signs below the 95% bar, all in the
  plain syllabic and consonantal families, the worst at 82%.
- **A target corpus of short texts with a few hundred signs** (the
  logosyllabic_large_short profile) is recognised as logo-syllabic from about
  4,000 tokens, but the current decoder cannot read such a script at any size
  measured, so more text alone would not help it. The next decoder work has
  to model word-signs (signs left out of the sound key, or mixture keys with
  a cost per word-sign) before a size requirement for reading such a script
  can be measured.

## Fixes after the held-out failure (0.10.1)

After the archaic syllabary failed (section below), four general changes were
made, designed on development cases only: the chain of spelling changes is
judged as a whole on development units the search never saw; a spelling must
still write at least half as many reference word types apart as the named
convention of its kind (lowest share among 180 random development spellings:
0.64); decoy languages are built from the candidate's phonemes before
respelling; and a *partial* verdict never keeps sign claims. A new set,
`spelling-families-v2` (SHA-256 `ddec7146a00c...`, 20 cases, new held-out
seeds, three wrong-language cases, one on 2,000 inscriptions), was frozen
before the changes and run once on 0.10.0 and once on 0.10.1.

**Before 17 of 20, after 17 of 20. The fixes did not solve the problem.**

| case | 0.10.0: verdict, accuracy, claims (right) | 0.10.1: verdict, accuracy, claims (right) | pass before / after |
|---|---|---|---|
| P-alphabetic | consistent, 1.00, 17 (1.00) | consistent, 1.00, 17 (1.00) | yes / yes |
| P-abjad | consistent, 1.00, 13 (1.00) | consistent, 1.00, 13 (1.00) | yes / yes |
| P-syllabic-drop | partial, 0.97, 0 | consistent, 0.91, 51 (0.98) | yes / yes |
| P-syllabic-echo | partial, 1.00, 0 | partial, 1.00, 0 | yes / yes |
| F1 | consistent, 0.60, 44 (**0.59**) | consistent, 0.60, 44 (**0.59**) | **no** / **no** |
| F2 | consistent, 0.88, 40 (**0.88**) | consistent, 0.50, 40 (**0.50**) | **no** / **no** |
| F3 | consistent, 1.00, 40 (1.00) | consistent, 1.00, 40 (1.00) | yes / yes |
| F4 | consistent, 1.00, 53 (1.00) | consistent, 1.00, 53 (1.00) | yes / yes |
| F5 | partial, 0.90, 0 | partial, **0.56**, 0 | yes / **no** |
| F6 | partial, 0.98, 0 | partial, 0.97, 0 | yes / yes |
| F7 | partial, **0.68**, 0 | partial, 0.83, 0 | **no** / yes |
| F-alphabetic | consistent, 1.00, 13 (1.00) | consistent, 1.00, 13 (1.00) | yes / yes |
| F-abjad | consistent, 1.00, 11 (1.00) | consistent, 1.00, 11 (1.00) | yes / yes |
| N-unrelated-1 | partial, 0 | inconclusive, 0 | yes / yes |
| N-unrelated-2 | partial, 0 | inconclusive, 0 | yes / yes |
| N-unrelated-3 (2,000 inscriptions) | partial, 0 | partial, 0 | yes / yes |
| N-control (independent signs) | inconclusive | inconclusive | yes / yes |
| N-control (random chain) | partial, 0 | partial, 0 | yes / yes |
| N-control (slot patterns) | inconclusive | inconclusive | yes / yes |
| N-word-signs | inconclusive | inconclusive | yes / yes |

Archaic syllabary (same held-out manifest, run once on 0.10.1; the corpus had
already been seen once, so this is weaker evidence than a fresh held-out
test): partial, **0 signs claimed** (0.10.0: 39 claimed, all wrong). The
spelling is still wrong (alphabetic with five vowels lost and two mergers),
the candidate still beats its decoys (p 0.05) and the reading weight is 0.21.
Only the new rule (no claims under a partial verdict, triggered by restart
agreement of 0.77 against 0.8) stopped the claims, which is a thin margin.

What this shows:

- **Wrong languages are rejected more firmly**: two of three now end
  *inconclusive* (beaten by decoys built before respelling) instead of
  *partial*.
- **Wrong readings are still claimed with confidence.** In F1 and F2 the
  search settles on a spelling with wrong mergers, the evidence tests pass,
  and 40 to 44 signs are claimed at 50% to 59% accuracy. The held-out margins
  that should protect sign claims are measured under the solver's own
  spelling, so they cannot see a wrong merger.
- **The collapse guard is too weak for real text**: on the long words of the
  real reference, losing every vowel still leaves more than half the word
  types distinct.
- The spelling search is therefore not safe as a default. It should stay off
  until sign claims are tested against spelling uncertainty (for example,
  margins taken over the competing spellings as well as the competing values).

## Held-out evaluation of the spelling search (0.10.0)

Protocol: [EVALUATION.md](EVALUATION.md). Why: [AUDIT.md](AUDIT.md). The
test set below was drawn from held-out seeds and its hash committed before
any decoder change; it was then run once on the 0.9.0 decoder ("before") and
once on 0.10.0 ("after"). Every case is shown.

```bash
python benchmarks/frozen.py run spelling-families-v1 OUT --label after
```

Set `spelling-families-v1` (SHA-256 `2bdfb1a4cc1f...`): 600 inscriptions,
spelling withheld (the solver receives the candidate language as phonemes),
4 restarts, 19 null runs, 19 decoys. "P" cases use a named convention, "F"
cases a random point of the general family (per-consonant coda handling,
finals, doubled consonants, vowel sequences, glides, mergers and lost
sounds), "N" cases must end with no sign claimed. Reading accuracy expands
each value through each side's sound changes; over-merging counts as wrong.

**Before 13 of 17, after 16 of 17.**

| case | true spelling | before: verdict, accuracy, claims (right) | after: spelling found | after: verdict, accuracy, claims (right) | pass before / after |
|---|---|---|---|---|---|
| P-alphabetic | alphabetic | consistent, 1.00, 17 (1.00) | alphabetic | consistent, 1.00, 17 (1.00) | yes / yes |
| P-abjad | consonant-only | consistent, 1.00, 13 (1.00) | consonant-only | consistent, 1.00, 13 (1.00) | yes / yes |
| P-syllabic-drop | syllabary, codas dropped | partial, 0.86, 0 | codas dropped, with three wrong mergers | partial, **0.42**, 0 | yes / **no** |
| P-syllabic-echo | syllabary, codas echoed | consistent, 1.00, 54 (1.00) | codas echoed | consistent, 1.00, 54 (1.00) | yes / yes |
| F1 | mixed codas, 1 offglide, 1 glide | partial, 0.83, 0 | coda set exact, wrong offglide vowel, no glide | partial, 0.85, 0 | yes / yes |
| F2 | mixed codas, 1 glide, 1 merger, 1 loss | consistent, 0.89, 25 (**0.92**) | 1 coda consonant missed, an extra glide, merger and loss right | consistent, 1.00, 26 (1.00) | **no** / yes |
| F3 | mixed codas, 1 merger | partial, 0.91, 0 | exact up to one coda consonant | consistent, 1.00, 51 (1.00) | yes / yes |
| F4 | mixed codas, 1 offglide, 1 glide | consistent, 0.81, 31 (**0.94**) | offglide and glide right, 4 coda consonants missed | consistent, 0.94, 33 (1.00) | **no** / yes |
| F5 | mixed codas, doubles once, 3 mergers | partial, **0.78**, 0 | all 3 mergers right, 1 coda consonant missed | consistent, 1.00, 50 (1.00) | **no** / yes |
| F6 | mixed codas, 1 merger | partial, 0.93, 0 | merger right, 2 coda consonants missed | consistent, 1.00, 52 (1.00) | yes / yes |
| F7 | mixed codas, 1 glide, 1 merger | partial, 0.92, 0 | exact except the glide | consistent, 1.00, 58 (1.00) | yes / yes |
| F-alphabetic | alphabetic, 1 merger | consistent, 1.00, 16 (1.00) | merger right | consistent, 1.00, 16 (1.00) | yes / yes |
| F-abjad | consonant-only, 2 mergers | partial, **0.64**, 0 | both mergers right | consistent, 1.00, 10 (1.00) | **no** / yes |
| N-unrelated | unrelated language | partial, 0 claims | consonant-only with 5 changes | partial, 0 claims | yes / yes |
| N-control (independent signs) | not language | inconclusive | | inconclusive | yes / yes |
| N-control (slot patterns) | not language | inconclusive | | inconclusive | yes / yes |
| N-word-signs | word signs | inconclusive | | inconclusive | yes / yes |

What this shows:

- **Unknown spellings are now read.** Of the nine random spellings, the
  0.9.0 decoder reached a consistent reading in 3 and claimed wrong values in
  2; 0.10.0 reaches a consistent reading in 8, and all 296 signs it claims are
  right. The mergers it finds are the true ones in every F case.
- **No false positives.** The wrong language, both controls and the word-sign
  script still end with no sign claimed, although the search is free to
  reshape the spelling for them too.
- **One regression, reported as such.** On the plain syllabary with codas
  dropped, the search merged sounds that the script keeps apart (two
  consonants into a third, one vowel into another); accuracy fell from 0.86
  to 0.42. No sign was claimed, so the gates held, but the reading is worse.
  Merging can raise held-out likelihood when the key is still partly wrong,
  because it hides the errors. A stricter test for mergers is open work.
- **Cost.** About 15 minutes a case on one core, against 3 before.
- Coda sets are often found only in part (a consonant rarely seen before
  another consonant gives the search little evidence); this costs little
  accuracy.

Development checks (seeds 100 to 106, never frozen) were used to set the
search budget: in one of five the search ran out of changes at 8, which was
raised to 12 before the frozen run.

### Held-out real corpus: the archaic syllabary (local data, neutral labels)

Manifest `real-heldout-v1` (hash registered before the change): the whole
corpus (5,226 texts, 73 sound signs; word signs, numerals and unread signs set
aside before blinding), about 315,000 words of classical-period prose as the
reference (phonemes; two reading options describing the reference's own
pronunciation, fixed in advance), spelling inferred, 6 restarts, 19 null runs,
19 decoys. Run once on each version.

| version | spelling chosen | verdict | p null / p decoy | reading weight | signs claimed | right |
|---|---|---|---|---|---|---|
| 0.9.0 | consonant-only | partial (restarts disagree) | 0.05 / 0.05 | 0.16 to 0.17 | 39 | **0** |
| 0.10.0 | alphabetic with 11 sound changes (four vowels and three consonants lost, four mergers): 9 units left | **consistent** | 0.05 / 0.05 | 0.20 | 39 | **0** |

**Both versions fail this test, and 0.10.0 fails worse.** Neither finds the
syllabic spelling, and both claim 39 sign values that are all wrong; 0.10.0
also calls the result consistent. Two causes, both general and both open:

1. **The spelling search can collapse the reference.** From every starting
   convention it merged or dropped sounds until a handful of units remained
   (9 from the alphabetic start). With 73 signs and few units, many readings
   fit equally well, and the held-out likelihood still rose. This is the same
   failure as the plain-syllabary regression in the synthetic set, at a larger
   scale. Each change is tested against the current spelling, but nothing
   tests a long chain of changes as a whole, or against the evidence it needs
   to name every merger.
2. **The evidence tests do not catch it.** The decoy languages are built from
   the reference *after* it is respelled, so a collapsed reference gives
   equally collapsed decoys, and the candidate still beats them. And since
   0.8.0 a *partial* verdict from disagreeing restarts keeps sign claims; the
   0.9.0 run claimed 39 wrong values that way.

The synthetic held-out set did not show either problem at this strength (16
of 17), which is why a real held-out test matters. Fixes must be designed on
development cases and judged on new frozen sets, not on this corpus.

## Summary

| Situation | Runs | Verdicts | Sign claims |
|---|---|---|---|
| Right language, sizes 10 to 320, four script types | 72 | 55 consistent, all at least 91% right | |
| Same or close relative (d 0 to 0.3) | 18 | 16 consistent (all 100% right), 2 partial | |
| Distant relatives (d 0.5 to 1.0) | 18 | 1 consistent (94% right), 14 partial, 3 inconclusive | 25 signs claimed in 2 runs, all right |
| Unrelated language | 6 | 0 positive | none |
| Non-linguistic controls | 27 | 0 positive | none |
| **All 141 sweep runs** | | no "consistent" verdict below 91% | 99.7% of claimed signs correct in the distance sweep |

The rows above were produced with the 0.4.0 gates. With the 0.8.0 reading
test the distance sweep and controls were re-run (section "Reading test and
search budget"): unrelated languages 0 of 6 and controls 0 of 27 accepted, as
before; same and close relatives 18 of 18 consistent; moderately distant
relatives (d 0.5 and 0.75) now get sign claims, 116 of 122 right; the most
distant (d 1.0) still none. Overall 409 of 417 claimed signs right (98.1%),
against 99.7% before; "consistent" verdicts now occur down to 71% sign
accuracy for distant relatives, so the per-sign claims, not the verdict, are
what to read.

Script-type detection (sections at the end, 0.7.0): from signs alone, 83% right
on a stress set of conditions never seen in training, 94% when it answers,
with stated confidence close to observed accuracy (0.6.0: 68%, 76%, badly
overconfident). It declines more often than before (about 30%). With a candidate language, the spelling convention was answered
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

## Reading test and search budget (0.8.0)

**Why it changed.** A control on real text showed the 0.4.0 reading test
turning against a right answer. Half of a long real text was spelled in a CV
syllabary and deciphered against the other half as reference. At about 1,300
lines the reading was 92% right by sign type, 99.8% by token, and the reading
test passed. At the full 9,256 lines the reading was as good (93% / 99.8%),
but the test failed (reading worse than a model of the signs by 0.10 nats per
event, 95% interval 0.098 to 0.114), so every sign value was withheld. A
model of the signs fitted on the corpus itself learns that corpus's own
vocabulary (names, recurring phrases), which a reference from other text
cannot know; on real text this in-corpus advantage grows with size.
Synthetic texts, drawn from one model, do not show it.

**New test.** The reading must add information to the signs-only model: their
mixture, with the weight cross-fitted on halves of the held-out units, must
beat the signs-only model (95% bootstrap interval above zero). A scrambled
key gets weight near zero and no gain; a right key gains even when it loses
head to head.

**Search budget.** When fewer than two restarts reach the best score, more
independent restarts are run (up to three times the configured number)
before the verdict. Agreement is still required. Null and decoy fits do not
get extra restarts (which keeps those tests as they were).

**Re-run sweeps** (same settings as the 0.4.0 sweeps above):

| Reference language | Runs | Verdicts (consistent / partial / inconclusive) | Signs claimed | Claimed and right |
|---|---|---|---|---|
| same (d 0) | 6 | 6 / 0 / 0 | 99 | 99 |
| close (d 0.15) | 6 | 6 / 0 / 0 | 98 | 98 |
| close (d 0.3) | 6 | 6 / 0 / 0 | 98 | 96 |
| distant (d 0.5) | 6 | 5 / 1 / 0 | 72 | 69 |
| distant (d 0.75) | 6 | 4 / 2 / 0 | 50 | 47 |
| very distant (d 1.0) | 6 | 0 / 4 / 2 | 0 | 0 |
| unrelated | 6 | 0 / 0 / 6 | 0 | 0 |
| non-linguistic controls | 27 | 0 / 0 / 27 | 0 | 0 |

0.4.0 on the same grid: d 0 to 0.3, 16 consistent and 2 partial; d 0.5 to
1.0, 1 consistent and 25 signs claimed, all right; unrelated and controls
nothing. So the new gate is more permissive with distant relatives: 6 of 122
claims there are wrong (all with held-out margins of at least 3 nats), and
the lowest whole-reading accuracy under a "consistent" verdict is 71%.

Large synthetic corpora, right language (4 restarts, adaptive budget up to 12):

| Script | Inscriptions | Verdict | Sign accuracy | Signs claimed | Old head-to-head interval | New gain interval |
|---|---|---|---|---|---|---|
| alphabetic | 1000 | consistent | 1.00 | 17 | 0.027 to 0.053 | 0.030 to 0.054 |
| alphabetic | 3000 | consistent | 1.00 | 17 | 0.015 to 0.029 | 0.020 to 0.032 |
| syllabic | 1000 | consistent | 1.00 | 59 | 0.121 to 0.192 | 0.125 to 0.195 |
| syllabic | 3000 | partial (one restart at the best score after 12) | 0.985 | 0 (withdrawn, see below) | 0.024 to 0.049 | 0.034 to 0.056 |

On synthetic text the two intervals agree; the difference only shows on
real text.

**Two safeguards added after a real false acceptance.** With only the
interval test, a real archaic syllabic corpus read against a much later stage
of its language (spelling convention given) passed the reading gate on a
negligible gain (mixture weight 0.01 to 0.03) and the margins then claimed
30 to 36 signs, about 90% of them wrong (verdict partial: only one restart at
the best score). Two rules now apply:

- the reading's mean cross-fitted mixture weight must be at least 0.1. In the
  synthetic sweeps, right and close readings sit at 0.23 or more, distant
  ones mostly at 0.1 to 0.5, and the very distant and unrelated mostly below
  0.15; the floor changes no claim in the sweeps above;
- no sign is claimed unless at least two independent restarts reach the best
  score (after the extra restarts). One search result cannot show that a
  reading is reproducible. This withdraws the 64 (98% right) claims of the
  large syllabic run above, which is the price of the rule.

The floor of 0.1 was chosen after seeing the real failure, so it is not an
independent test of that case; it is reported as such.

**Real corpora after both changes** (local data, neutral labels; all signs
counted, "claimed" = held-out margin of at least 3 nats):

| Run | Verdict | Sign accuracy (type / token) | Signs claimed | Claimed and right | Mixture weight | Restarts at best |
|---|---|---|---|---|---|---|
| syllabary control, full size | consistent | 0.933 / 0.998 | 83 | 83 | 0.24 | 2 |
| syllabary control, small size | consistent | 0.955 / 0.999 | 82 | 82 | 0.54 | 3 |
| alphabetic text vs same language | consistent | 0.955 / 1.000 | 21 | 21 | 0.59 | 6 |
| archaic syllabary vs late language stage (codas dropped) | partial | 0.031 / 0.124 | 0 | 0 | 0.03 | 1 |
| same (echo vowels) | partial | 0.031 / 0.154 | 0 | 0 | 0.02 | 1 |

0.7.0 claimed nothing on the first three; the head-to-head-only 0.8.0 gate
claimed 30 to 36 signs on the last two, about 90% wrong. The full-size
control passes with two restarts at the best score and weight 0.24, close to
both thresholds.

## Mixed cluster spelling and an older reference stage (0.9.0)

*Superseded in 0.10.0: the rule and merges below were set by hand from the
known spelling of the corpus they were tested on. See [AUDIT.md](AUDIT.md);
the corpus is now a held-out test (section above).*

**Why.** The real archaic syllabary above was read against a much later stage
of its language, spelled with closing consonants either all dropped or all
echoed. Neither matches how that syllabary actually writes: it leaves out
continuant codas (l, r, m, n, s) before a consonant, writes stop clusters with
the next vowel, leaves out final consonants, writes doubled consonants once,
leaves out the second part of i-diphthongs, writes a glide in hiatus after i
and u, and does not separate l from r or voiced and aspirated stops from plain
ones.

**What changed.**

- `syllabic_cv/cluster`: a new coda rule in `glyphognosis.spelling.to_units`
  with the options `cluster_drop`, `offglides` and `glides` (see
  ARCHITECTURE.md). It is used only when the convention is given; inference
  still tries the four earlier conventions.
- `greek_phonemes` options: `long_digraphs` (the two digraphs that write long
  monophthongs in classical spelling become single vowels), `split_doubles`
  (the two double-consonant letters become two phonemes) and `merge`
  (phoneme to phoneme, for distinctions the target spelling does not make).
- The real-corpus harness passes `options` for a reference and `spelling` for
  a given convention.

**Runs** (local data, neutral labels; word signs, numerals and unread signs
set apart before blinding; all 73 remaining sound signs counted; the
reference is about 260,000 words of classical-period prose, much closer in
date to the corpus than the earlier reference):

| Run | Verdict | Sign accuracy (type / token) | Consonant right (tokens) | Vowel right (tokens) | Signs claimed | Mixture weight | Restarts at best |
|---|---|---|---|---|---|---|---|
| control: classical prose spelled with the cluster rule vs the other half (41,000 sign tokens) | consistent | 1.00 / 1.00 | 1.00 | 1.00 | 54 (all right) | 0.36 | 6 |
| archaic syllabary vs classical stage, codas dropped, nothing merged | partial | 0.07 / 0.14 | 0.25 | 0.37 | 0 | 0.03 to 0.04 | 2 |
| same, cluster rule and merges | partial | 0.08 / 0.16 | 0.36 | 0.40 | 0 | 0.04 to 0.05 | 1 |

Frequency baseline: 0.01 by type. The earlier, later-stage reference gave
0.07 / 0.14 with codas dropped.

**Ceiling check (evaluator side only).** Spelling the reference with the true
key's conventions, 26% of the corpus's fully legible word tokens (15.5% of
word types) have a matching reference word under the cluster rule, against
20% (12%) with codas dropped. Most matches are short words that can match by
chance; the corpus is mostly names, places and commodity lists, which prose of
a later period rarely contains.

**Reading.** The spelling model is right (the control is read perfectly, with
the same rule on both sides) and it brings the reference measurably closer
(word matches up by about a quarter, consonants right 25% to 36%), but the
reading still adds too little to clear the weight floor of 0.1, so no sign is
claimed. That is the right answer for a reading that is 8% right. The limit
is now the content and the sound changes between the stages (sounds lost in
the later stage, labiovelars split three ways, a long vowel shifted), not the
spelling rule or the search.

## Script type from signs alone (0.7.0)

`python benchmarks/train_script_classifier.py OUT --train 12000 --test 1000 --compare OLD_MODEL.json --install`

No candidate language. Six classes: alphabetic, consonant-only (abjad),
syllabic, mixed logo-syllabic, logographic, non-linguistic control. Every
corpus is freshly generated with random language parameters, script
parameters, damage and size (about 20 to 600 inscriptions). Training,
calibration and test sets use disjoint seed ranges, so every test corpus is
in a language the classifier has never seen. The classifier answers
*undetermined* when its top probability is below 0.8 or when the corpus is
unlike every calibration corpus.

### What changed in 0.7.0 and how it was tested

- **Training data** ("robust2"): the 0.6.0 wide ranges plus, each present
  part of the time, formulaic texts, copying errors (up to 8%), loss (up to
  25%), flagged damage, one-word texts, steep word-frequency curves,
  interchangeable signs (up to 80% of sounds, up to 4 extra signs each), signs
  with two values, number tallies, and reversed storage order.
- **Features**: signs confined to word starts or ends (word signs followed by
  endings), short-unit share, inventory per position; the start and end
  features are now direction-free (larger and smaller of the two), so a
  corpus stored in reverse gives the same values. Two features still depend
  on direction slightly (type growth and the conditional entropy estimate).
- **Model**: an average of five small neural networks (one hidden layer of 48
  units), each trained on a bootstrap resample, then one temperature
  (1.33, fitted on 3000 separate calibration corpora). On validation corpora
  this was better calibrated under unfamiliar conditions than one network or
  a linear model.
- **Familiarity check**: a distance from the calibration corpora in feature
  space; beyond the 99.5th percentile the classifier declines. It flags only
  1% to 2% of test corpora, so it is a backstop, not the main safeguard.

The test was done in two rounds, and both are reported. A stress set
("unseen": heavy interchangeable signs, signs with two values, number
tallies, reversed order) was fixed before tuning. The first 0.7.0 model,
trained without those conditions, failed it: **55% right, 67% when
answering, and badly overconfident** (corpora it called 97%+ certain were
right 76% of the time). Interchangeable signs inflate the sign inventory,
so alphabets looked like syllabaries and word-sign scripts like mixed ones;
reversed order broke the start/end features. Those conditions were then added
to training, which made "unseen" a development set. A second stress set
("unseen2": vowel-heavy syllables, many word classes, rich inflection, 5 to 6
interchangeable signs per sound, near-total word-sign use in mixed scripts)
was fixed before the final model was trained and evaluated once.

### Results (1000 corpora per set; "0.6.0" is the previous model on the same corpora)

| Test set | Model | Accuracy | Declines | Accuracy when it answers | Calibration error | Word-sign scripts right |
|---|---|---|---|---|---|---|
| **unseen2 (clean test)** | **0.7.0** | **0.830** | 29.6% | **0.940** | **0.036** | **0.91** |
| unseen2 (clean test) | 0.6.0 | 0.684 | 25.6% | 0.761 | 0.197 | 0.45 |
| unseen (development) | 0.7.0 | 0.816 | 34.8% | 0.937 | 0.024 | 0.85 |
| unseen (development) | 0.6.0 | 0.536 | 26.6% | 0.605 | 0.342 | 0.03 |
| novel (0.6.0 stress set) | 0.7.0 | 0.815 | 38.5% | 0.941 | 0.008 | 0.65 |
| novel (0.6.0 stress set) | 0.6.0 | 0.776 | 29.1% | 0.877 | 0.084 | 0.44 |
| robust (training ranges) | 0.7.0 | 0.882 | 26.4% | 0.971 | 0.012 | 0.92 |
| robust (training ranges) | 0.6.0 | 0.873 | 20.9% | 0.949 | 0.025 | 0.86 |
| wide (0.6.0 training ranges) | 0.7.0 | 0.916 | 22.4% | 0.979 | 0.023 | 0.91 |
| wide (0.6.0 training ranges) | 0.6.0 | 0.897 | 18.5% | 0.962 | 0.008 | 0.94 |
| shifted (0.5.0 test) | 0.7.0 | 0.953 | 16.3% | 0.986 | 0.030 | 0.98 |
| shifted (0.5.0 test) | 0.6.0 | 0.925 | 16.3% | 0.971 | 0.009 | 0.98 |

Calibration error: the gap between stated confidence and observed accuracy,
averaged over confidence bins weighted by corpus count. "Word-sign scripts
right": accuracy on the logographic corpora only. (0.6.0 here is scored with
its own 0.8 threshold and no familiarity check.)

Calibration of the top probability, 0.7.0:

| stated | novel: n, observed | unseen2: n, observed |
|---|---|---|
| below 0.50 | 78, 0.44 | 46, 0.52 |
| 0.50 to 0.80 | 293, 0.65 | 245, 0.58 |
| 0.80 to 0.90 | 122, 0.84 | 118, 0.82 |
| 0.90 to 0.97 | 142, 0.92 | 163, 0.90 |
| 0.97 to 1.00 | 365, 0.99 | 428, 0.99 |

0.6.0 on the novel set for comparison: 0.65 observed at 0.80 to 0.90, 0.87 at
0.90 to 0.97.

Confusion, unseen2 (rows true, columns predicted, always answering):

| true \ predicted | alphabetic | abjad | syllabic | logosyllabic | logographic | non-linguistic |
|---|---|---|---|---|---|---|
| alphabetic | 0.93 | 0.04 | 0.03 | 0.01 | 0.00 | 0.00 |
| abjad | 0.03 | 0.81 | 0.15 | 0.00 | 0.01 | 0.01 |
| syllabic | 0.03 | 0.10 | 0.79 | 0.07 | 0.01 | 0.01 |
| logosyllabic | 0.00 | 0.00 | 0.01 | 0.52 | 0.47 | 0.00 |
| logographic | 0.01 | 0.01 | 0.04 | 0.04 | 0.91 | 0.00 |
| non-linguistic | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

Confusion, novel:

| true \ predicted | alphabetic | abjad | syllabic | logosyllabic | logographic | non-linguistic |
|---|---|---|---|---|---|---|
| alphabetic | 0.96 | 0.03 | 0.02 | 0.00 | 0.00 | 0.00 |
| abjad | 0.08 | 0.84 | 0.07 | 0.00 | 0.01 | 0.00 |
| syllabic | 0.10 | 0.10 | 0.69 | 0.07 | 0.03 | 0.00 |
| logosyllabic | 0.00 | 0.01 | 0.18 | 0.71 | 0.11 | 0.00 |
| logographic | 0.00 | 0.01 | 0.25 | 0.09 | 0.65 | 0.00 |
| non-linguistic | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.99 |

Novel set by corpus size: 70% right below 300 sign tokens (89% when it
answers; it declines 59% of these), 82% at 300 to 1000, 91% at 1000 to
3000, 97% above.

Reading:
- Under conditions never seen in training the stated probabilities are now
  close to honest, slightly high (about 0.82 to 0.84 observed at 0.80 to 0.90,
  0.90 to 0.92 at 0.90 to 0.97). Below 0.80 it declines, as intended.
- The price is caution: it declines on 22% to 39% of corpora away from the
  easiest settings, and on most very small ones.
- Word-sign scripts of very short texts: taken for syllabaries 25% of the time
  (was 40%), and the classifier now mostly declines on them instead.
- Mixed scripts that write nearly every frequent word with a word sign are
  called logographic about half the time. Arguably both answers are partly
  right; treat "logosyllabic vs logographic" as a soft boundary.
- Interchangeable signs remain the main confound for sound-based scripts:
  with many of them, an alphabet or consonant script has a syllabary-sized
  inventory.
- Controls are recognised 99% to 100% of the time in the stress sets, but controls are not
  degraded in any set; a damaged non-linguistic corpus has not been tested.
- All of this is synthetic; no real corpus has been used to check calibration.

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

- **0.21.0: a second look after a refusal.** A syllabary taken for a consonant-only script was
  refused and left unread. It is now read again in the other kinds of spelling, with the same tests:
  16 of 21 such readings on the held-out set are complete. Starting that search from the refused
  reading's consonants was tried first and did not help (ARCHITECTURE.md).
- **0.20.0: a reading in the wrong kind of spelling is refused.** A syllabary read as
  consonants only finds the reference's words and passed every test. Its signs for one
  sound are not interchangeable, though, and that is now tested. On the held-out set the claims
  that rest on a wrong kind of spelling fall from 174 to 0, and no complete reading is lost.
- **0.19.0: a reading through a relative is trusted if either reading test
  passes.** The test of 0.18 refused right readings that the older one accepted. The
  older test now counts only if most signs are settled, and claims need a higher
  probability. More complete readings on the held-out set (37 to 45 of 90) and
  slightly fewer wrong claims, just short of the target.
- **0.18.0: a reading through a relative is trusted if the reference's words occur
  in held-out text.** The older test took the reference for the cipher's own
  language. Half as many wrong claims on the held-out set, but no more complete
  readings: about as many right readings are newly refused as newly accepted.
- **0.16.0: a model of its own for related languages.** A frequent word that
  the relative has replaced forced its signs into wrong values. Words are now
  coined once, and regular sound changes are looked for. Fewer wrong claims,
  but no more complete readings on the held-out set.
- **0.15.0: rare signs read with whole words.** The trigram score could not
  tell the values of a sign seen once or twice apart. After the verdict, all
  signs are read again with the reference's words, averaged over keys; signs
  absent from the held-out text can be claimed on their probability.
- **0.8.0: reading test asks whether the reading adds information.** The
  head-to-head test withheld a 99.8%-correct reading on a large real corpus.
  More restarts are run when fewer than two agree.
- **0.7.0: hardened script-type classifier.** A first attempt failed a stress
  set fixed in advance (55% right, overconfident); training on those
  conditions, direction-free features and an averaged ensemble brought a
  second, fresh stress set to 83% (94% when answering) with honest confidence.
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

1. **Relatives are read half of the time.** With only a relative known, 36 of 70
   held-out cases are read completely (0.20). Most of the others read too few signs
   right. A wrong kind of spelling is refused, and since 0.21 the others are tried
   again. Signs that are interchangeable but used by habit, one in each word, would be
   taken for a wrong kind of spelling.
2. **Rare signs in small corpora.** Since 0.15 signs seen once or twice are
   read right in 82% of cases (0.14: 66%) and about half of them are claimed.
   At 500 tokens it is 73%; many of the rest stand in a single short word that
   fits several words of the reference. The search and the tests behind the
   verdict still use the trigram score, so a good reading can stay *partial*.
3. **Polyvalence is not modelled.**
4. **Script type: synthetic only.** Detection works on synthetic scripts
   (sections above). It declines often on small or unusual corpora, many
   interchangeable signs still make sound scripts look syllabic, controls have
   not been tested with damage, and nothing has been checked on a real corpus.
   Only four spelling conventions are tried (a fifth, the mixed cluster rule,
   can be given but is not inferred).
5. **Word-signs.** Since 0.11 a sign may be read as a word-sign, and scripts
   with a few hundred word-signs and word dividers are read and claimed from
   about 2,000 tokens (section "Word-signs (0.11)"). Still open: which word a
   word-sign writes is not inferred; very short texts without dividers are not
   read at any size measured; one seed in three fails above 2,000 tokens,
   mostly because the search does not converge; decoys can be beaten by an
   unrelated language with similar word structure, leaving the reading test as
   the last gate in such cases.
6. **Cost.** Each run now fits the reading 1 + 19 + 19 times; a syllabic run
   takes about 10 minutes on one core.
