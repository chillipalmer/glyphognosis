"""Spelling conventions: phoneme strings -> written units.

The same functions serve two roles:

* the generator uses the *true* convention to write the synthetic corpus;
* a solver may apply a *hypothesised* convention to reference text in a
  candidate language to obtain units for its language model.

Neither role uses sign identities, so no ground truth crosses here.
"""

from __future__ import annotations

from typing import Callable, Collection, Mapping, Sequence

ORTHOGRAPHIES = ("alphabetic", "abjad", "syllabic_cv")  # sound-based; "logographic" is handled in synth.script


CODA_RULES = ("drop", "echo", "cluster")


def to_units(phonemes: Sequence[str], kind: str, is_vowel: Callable[[str], bool], coda: str = "drop",
             dead_vowel: str | None = None, cluster_drop: Collection[str] = (),
             offglides: Collection[str] = (), glides: Mapping[str, str] | None = None) -> list[str]:
    """Write one word in a spelling convention.

    Syllabic (``syllabic_cv``) coda rules for a consonant not followed by a vowel:

    * ``drop``: never written;
    * ``echo``: written with the next vowel of the word (or the previous one at the end);
    * ``cluster``: a mixed rule, common in early syllabaries. Before another consonant,
      consonants in ``cluster_drop`` are left out and the others are written with the
      next vowel; word-final consonants are left out; a doubled consonant is written once.
      Two optional refinements apply only here: a vowel in ``glides`` (e.g. ``{"i": "j"}``)
      followed by another vowel gets that glide inserted before it, and a vowel in
      ``offglides`` that follows another vowel (the second part of a diphthong) and is not
      followed by one is left out.
    """
    if kind == "syllabic_cv" and coda == "cluster":
        return _cluster_units(list(phonemes), is_vowel, set(cluster_drop), set(offglides), dict(glides or {}))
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
                    raise ValueError(f"unknown coda rule {coda!r}; choose from {CODA_RULES}")
                i += 1
        return out
    raise ValueError(f"unknown orthography {kind!r}; choose from {ORTHOGRAPHIES}")


def _cluster_units(ph: list[str], is_vowel: Callable[[str], bool], drop: set[str], offglides: set[str],
                   glides: dict[str, str]) -> list[str]:
    # a doubled consonant is written once
    ph = [p for i, p in enumerate(ph) if is_vowel(p) or i + 1 >= len(ph) or ph[i + 1] != p]
    if glides:  # glide between a vowel and a following vowel
        g: list[str] = []
        for i, p in enumerate(ph):
            g.append(p)
            if p in glides and i + 1 < len(ph) and is_vowel(ph[i + 1]):
                g.append(glides[p])
        ph = g
    if offglides:  # second part of a diphthong
        ph = [p for i, p in enumerate(ph)
              if not (p in offglides and i > 0 and is_vowel(ph[i - 1]) and not (i + 1 < len(ph) and is_vowel(ph[i + 1])))]
    out: list[str] = []
    n = len(ph)
    for i, p in enumerate(ph):
        if is_vowel(p):
            if not (i > 0 and not is_vowel(ph[i - 1])):  # vowel not already written with its consonant
                out.append(p)
            continue
        if i + 1 < n and is_vowel(ph[i + 1]):
            out.append(p + ph[i + 1])
        elif i + 1 < n and p not in drop:  # consonant before a consonant: write with the next vowel
            nxt = next((q for q in ph[i + 1:] if is_vowel(q)), None)
            if nxt is not None:
                out.append(p + nxt)
        # word-final consonants (and dropped cluster consonants) are not written
    return out
