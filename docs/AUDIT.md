# Audit: what in the decoder was fitted to one known script

Glyphognosis has to work on scripts nobody can read. Every rule that was
written because it helps on a script we already understand makes the results
on that script look better and tells us less about unsolved ones. This audit
(0.10) lists every such element found in the code, what it was, and what was
done about it.

"The archaic syllabary" below is the real, already-deciphered syllabary used
in the local tests (data not included; neutral label as elsewhere).

## Elements fitted to the archaic syllabary

| # | Element | Where | Why it was script-specific | Status in 0.10 |
|---|---|---|---|---|
| 1 | The `cluster` coda rule: continuants l, r, m, n, s left out before a consonant, other clusters written with the next vowel, finals left out, doubles once, i-offglides left out, glides after i and u | `spelling.py` (0.9), harness manifest | Each setting was read off how that syllabary is known to spell | **Replaced** by the general family (`Spelling`); none of these values is set by hand any more. The solver searches every consonant, vowel and glide (`decipher/spelling_search.py`). `coda="cluster"` survives only as a named shorthand for old manifests. |
| 2 | Sound mergers given per run (l into r, aspirate into plain stop) | `greek_phonemes(merge=...)`, manifest | Chosen because the syllabary does not write those distinctions | **Replaced** by inferred mergers and lost sounds (`Spelling.sound_map`). A `merge` option is refused for held-out corpora. |
| 3 | Reference-reading options `long_digraphs`, `split_doubles` | `greek_phonemes` | Added while working on the syllabary, though both describe the reference language's own pronunciation (two digraphs that write long vowels; two letters that write two consonants) | **Kept, as reference phonology only.** They may be set from knowledge of the reference language alone, before any run, and are fixed in the frozen manifest. |
| 4 | Giving the convention instead of inferring it (`"convention": "syllabic_cv/cluster"`) | `real_scripts.py` | Tells the solver the answer to half the problem | **Development corpora only.** Refused for held-out corpora. |
| 5 | Reading-weight floor 0.1 | `solver_phase.py` (`min_reading_weight`) | Set after a run on the archaic syllabary (weights 0.01 to 0.03, most claims wrong); synthetic right readings sit at 0.23 or more | **Flagged, unchanged.** It is a gate tuned with one real case in view. It now has to hold on frozen sets it was not tuned on; re-deriving it from synthetic wrong-reading cases is open work. |
| 6 | Evaluator equivalences (`consonant_equivalents`, e.g. r stands for r and l) | `experiments/real.py` | Knowledge of the true readings | **Kept: evaluator side only.** They score answers; the solver never sees them. They are fixed in the frozen manifest. |
| 7 | Setting word signs, numerals and unread signs aside before blinding (`drop_readings`) | `real_scripts.py` | Uses the true readings to choose which signs to drop | **Kept and reported.** A reader would separate these by form; the step is a simplification of the test, not a decoding rule. Inferring sign classes is M6 work. |

## Elements checked and found general

- The four named conventions (alphabetic, consonant-only, syllabary with
  closing consonants dropped or echoed) were chosen at the start from the
  typology of writing systems, before any real script was tried. They are now
  the starting points of the family search.
- The decoy-language test, the surrogate null, the reading test, adaptive
  restarts and the script-type classifier were designed and calibrated on
  synthetic data (the classifier on synthetic data only).
- The Greek letter-to-phoneme table is a description of the reference
  language, not of any cipher.
- The evaluator's vowel pattern (`[aeiou]`) in `_acceptable` is evaluator-side.

## What changed in method

1. **General families instead of rules.** A spelling is now a point in one
   parameterised family (`glyphognosis.spelling.Spelling`): sound changes
   (mergers, lost sounds), and for syllabaries, per consonant, whether it is
   written before another consonant, whether final consonants are written,
   whether doubled consonants are written once, which vowels are left out
   after another vowel, and which glides are written in hiatus. The solver
   infers the point from the cipher, starting from each named convention.
2. **Held-out tests.** Frozen sets (`benchmarks/frozen/`) are drawn from seeds
   that development never uses, registered by SHA-256 *before* the change they
   judge, and run once. Real held-out corpora are marked `"role": "heldout"` in
   the local manifest and can only be run through a registered manifest.
3. **The archaic syllabary is now a held-out test.** It is no longer used to
   shape rules. Its result is reported, right or wrong, in
   [BENCHMARKS.md](BENCHMARKS.md).

See [EVALUATION.md](EVALUATION.md) for the protocol.

## Status after two frozen sets (0.10.1)

The general family stays: no script-specific rule is back. The search over
it is **off by default** (`spelling_search=False`): on the second frozen set
it still let two synthetic cases claim readings that were 50% to 59% right,
and on the archaic syllabary it still chose a wrong spelling (it claimed
nothing only because restarts disagreed). Turning it on again needs sign
claims that hold up under spelling uncertainty, tested on a new frozen set.
