"""Spelling conventions: phoneme strings -> written units.

The same functions serve two roles:

* the generator uses the *true* convention to write the synthetic corpus;
* a solver may apply a *hypothesised* convention to reference text in a
  candidate language to obtain units for its language model.

Neither role uses sign identities, so no ground truth crosses here.
"""

from __future__ import annotations

from typing import Callable, Sequence

ORTHOGRAPHIES = ("alphabetic", "abjad", "syllabic_cv")  # sound-based; "logographic" is handled in synth.script


def to_units(phonemes: Sequence[str], kind: str, is_vowel: Callable[[str], bool], coda: str = "drop",
             dead_vowel: str | None = None) -> list[str]:
    if kind == "alphabetic":
        return list(phonemes)
    if kind == "abjad":
        out = [p for p in phonemes if not is_vowel(p)]
        if not out and phonemes:  # all-vowel word: write a glottal-stop carrier, as many abjads do
            out = ["'"]
        return out
    if kind == "syllabic_cv":
        out: list[str] = []
        i = 0
        n = len(phonemes)
        while i < n:
            p = phonemes[i]
            if is_vowel(p):
                out.append(p)
                i += 1
            elif i + 1 < n and is_vowel(phonemes[i + 1]):
                out.append(p + phonemes[i + 1])
                i += 2
            else:  # consonant without following vowel (coda or cluster)
                if coda == "echo":
                    nxt = next((q for q in phonemes[i + 1:] if is_vowel(q)), None)
                    v = nxt or dead_vowel or next((q for q in reversed(phonemes[:i]) if is_vowel(q)), "a")
                    out.append(p + v)
                elif coda == "drop":
                    pass
                else:
                    raise ValueError(f"unknown coda rule {coda!r}")
                i += 1
        return out
    raise ValueError(f"unknown orthography {kind!r}; choose from {ORTHOGRAPHIES}")
