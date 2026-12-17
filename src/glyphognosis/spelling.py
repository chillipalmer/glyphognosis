"""Spelling conventions: phoneme strings -> written units.

The same functions serve two roles:

* the generator uses the *true* convention to write the synthetic corpus;
* a solver may apply a *hypothesised* convention to reference text in a
  candidate language to obtain units for its language model.

Neither role uses sign identities, so no ground truth crosses here.

Since 0.10 every convention is a point in one general, parameterised family
(``Spelling``). Nothing in the family is tied to a particular script: each
dimension is a choice that writing systems in general make, and the solver
infers the values from the cipher (``glyphognosis.decipher.spelling_search``)
instead of being told them.

* ``kind``: one unit per phoneme (alphabetic), consonants only (abjad), or one
  unit per vowel or consonant-plus-vowel (syllabic_cv).
* ``sound_map``: differences between the stage of the language in the
  reference text and the stage written in the script, as phoneme -> phoneme
  replacements (a merger, or a distinction the script does not write) or
  phoneme -> "" (a sound lost or not written). Applied first, all at once.
* Syllabic only, for a consonant with no vowel of its own:
  ``drop_before_consonant`` (consonants left out before another consonant;
  the others are written with the next vowel; ``None`` means all are left out),
  ``final`` (a word-final consonant is left out, ``drop``, or written with the
  previous vowel, ``echo``), ``geminate_once`` (a doubled consonant is written
  once), ``drop_offglides`` (vowels left out as the second part of a vowel
  sequence) and ``hiatus_glides`` (vowel -> consonant inserted between that
  vowel and a following vowel).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence

ORTHOGRAPHIES = ("alphabetic", "abjad", "syllabic_cv")  # sound-based; "logographic" is handled in synth.script

CODA_RULES = ("drop", "echo", "cluster")
FINAL_RULES = ("drop", "echo")


@dataclass(frozen=True)
class Spelling:
    kind: str = "alphabetic"
    sound_map: tuple[tuple[str, str], ...] = ()
    drop_before_consonant: frozenset[str] | None = None
    final: str = "drop"
    geminate_once: bool = False
    drop_offglides: frozenset[str] = field(default_factory=frozenset)
    hiatus_glides: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ORTHOGRAPHIES:
            raise ValueError(f"unknown orthography {self.kind!r}; choose from {ORTHOGRAPHIES}")
        if self.final not in FINAL_RULES:
            raise ValueError(f"unknown final rule {self.final!r}; choose from {FINAL_RULES}")
        object.__setattr__(self, "sound_map", tuple(sorted({a: b for a, b in self.sound_map if a != b}.items())))
        object.__setattr__(self, "hiatus_glides", tuple(sorted(dict(self.hiatus_glides).items())))
        object.__setattr__(self, "drop_offglides", frozenset(self.drop_offglides))
        if self.drop_before_consonant is not None:
            object.__setattr__(self, "drop_before_consonant", frozenset(self.drop_before_consonant))
        if self.kind != "syllabic_cv":  # syllabic options mean nothing elsewhere; keep one canonical form
            object.__setattr__(self, "drop_before_consonant", None)
            object.__setattr__(self, "final", "drop")
            object.__setattr__(self, "geminate_once", False)
            object.__setattr__(self, "drop_offglides", frozenset())
            object.__setattr__(self, "hiatus_glides", ())

    # ------------------------------------------------------------------
    @classmethod
    def preset(cls, name: str) -> "Spelling":
        """The four named conventions tried before 0.10: alphabetic, abjad,
        syllabic_cv/drop (no closing consonant written), syllabic_cv/echo (every
        closing consonant written with a neighbouring vowel)."""
        kind, _, coda = name.partition("/")
        if kind != "syllabic_cv":
            return cls(kind=kind)
        if coda in ("", "drop"):
            return cls(kind=kind, drop_before_consonant=None, final="drop")
        if coda == "echo":
            return cls(kind=kind, drop_before_consonant=frozenset(), final="echo")
        raise ValueError(f"no preset {name!r}")

    def with_changes(self, **kw: Any) -> "Spelling":
        return replace(self, **kw)

    def map_phonemes(self, phonemes: Sequence[str]) -> list[str]:
        m = dict(self.sound_map)
        return [m.get(p, p) for p in phonemes if m.get(p, p) != ""]

    def spell(self, phonemes: Sequence[str], is_vowel: Callable[[str], bool]) -> list[str]:
        ph = self.map_phonemes(phonemes)
        if self.kind == "alphabetic":
            return ph
        if self.kind == "abjad":
            out = [p for p in ph if not is_vowel(p)]
            if not out and ph:  # all-vowel word: write a glottal-stop carrier, as many abjads do
                out = ["'"]
            return out
        return self._syllabic(ph, is_vowel)

    def _syllabic(self, ph: list[str], is_vowel: Callable[[str], bool]) -> list[str]:
        if self.geminate_once:
            ph = [p for i, p in enumerate(ph) if is_vowel(p) or i + 1 >= len(ph) or ph[i + 1] != p]
        if self.hiatus_glides:
            glides = dict(self.hiatus_glides)
            g: list[str] = []
            for i, p in enumerate(ph):
                g.append(p)
                if p in glides and i + 1 < len(ph) and is_vowel(ph[i + 1]):
                    g.append(glides[p])
            ph = g
        if self.drop_offglides:
            off = self.drop_offglides
            ph = [p for i, p in enumerate(ph)
                  if not (p in off and i > 0 and is_vowel(ph[i - 1]) and not (i + 1 < len(ph) and is_vowel(ph[i + 1])))]
        out: list[str] = []
        n = len(ph)
        drop = self.drop_before_consonant
        for i, p in enumerate(ph):
            if is_vowel(p):
                if not (i > 0 and not is_vowel(ph[i - 1])):  # not already written with its consonant
                    out.append(p)
                continue
            if i + 1 < n and is_vowel(ph[i + 1]):
                out.append(p + ph[i + 1])
                continue
            nxt = next((q for q in ph[i + 1:] if is_vowel(q)), None)
            if nxt is not None:  # before another consonant
                if drop is None or p in drop:
                    continue
                out.append(p + nxt)
            elif self.final == "echo":  # final (or in a final cluster)
                prev = next((q for q in reversed(ph[:i]) if is_vowel(q)), "a")
                out.append(p + prev)
        return out

    # ------------------------------------------------------------------
    def readings(self, unit: str, consonants: Iterable[str], vowels: Iterable[str]) -> set[str]:
        """The reference-stage units that this spelling writes as ``unit``.

        A unit written under a merger stands for every sound that merged into it;
        a vowel unit can also stand for a syllable whose consonant was lost.
        Used to score readings fairly across spellings that merge sounds.
        """
        m = dict(self.sound_map)
        f = lambda p: m.get(p, p)
        cons, vows = list(consonants), list(vowels)
        if self.kind in ("alphabetic", "abjad"):
            return {p for p in cons + vows if f(p) == unit} or ({unit} if unit == "'" else set())
        out = {v for v in vows if f(v) == unit}
        out |= {c + v for c in cons for v in vows if f(c) + f(v) == unit and f(v) != ""}
        return out

    def complexity(self, consonants: Collection[str] | None = None) -> int:
        """Number of departures from the nearest preset (for reporting)."""
        n = len(self.sound_map) + len(self.drop_offglides) + len(self.hiatus_glides) + int(self.geminate_once)
        if self.kind == "syllabic_cv":
            if self.drop_before_consonant is None:
                n += int(self.final != "drop")
            else:
                base = len(self.drop_before_consonant)
                if consonants is not None:
                    base = min(base, len(set(consonants) - self.drop_before_consonant))
                n += base + int(self.final != "echo")
        return n

    def name(self) -> str:
        if self.kind != "syllabic_cv":
            base = self.kind
        elif self.drop_before_consonant is None and self.final == "drop":
            base = "syllabic_cv/drop"
        elif self.drop_before_consonant == frozenset() and self.final == "echo":
            base = "syllabic_cv/echo"
        else:
            base = "syllabic_cv/mixed"
        extras = []
        if self.kind == "syllabic_cv" and base.endswith("mixed"):
            d = self.drop_before_consonant
            extras.append("drop before C: " + ("all" if d is None else ("none" if not d else "".join(sorted(d)))))
            extras.append(f"final {self.final}")
        if self.geminate_once:
            extras.append("doubles once")
        if self.drop_offglides:
            extras.append("offglides dropped: " + "".join(sorted(self.drop_offglides)))
        if self.hiatus_glides:
            extras.append("glides: " + ",".join(f"{a}>{b}" for a, b in self.hiatus_glides))
        if self.sound_map:
            extras.append("sounds: " + ",".join(f"{a}>{b or '0'}" for a, b in self.sound_map))
        return base + (" [" + "; ".join(extras) + "]" if extras else "")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "sound_map": dict(self.sound_map),
                "drop_before_consonant": None if self.drop_before_consonant is None else sorted(self.drop_before_consonant),
                "final": self.final, "geminate_once": self.geminate_once,
                "drop_offglides": sorted(self.drop_offglides), "hiatus_glides": dict(self.hiatus_glides)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Spelling":
        dbc = d.get("drop_before_consonant")
        return cls(kind=d["kind"], sound_map=tuple(dict(d.get("sound_map", {})).items()),
                   drop_before_consonant=None if dbc is None else frozenset(dbc), final=d.get("final", "drop"),
                   geminate_once=bool(d.get("geminate_once", False)),
                   drop_offglides=frozenset(d.get("drop_offglides", ())),
                   hiatus_glides=tuple(dict(d.get("hiatus_glides", {})).items()))


def to_units(phonemes: Sequence[str], kind: str, is_vowel: Callable[[str], bool], coda: str = "drop",
             dead_vowel: str | None = None, cluster_drop: Collection[str] = (),
             offglides: Collection[str] = (), glides: Mapping[str, str] | None = None) -> list[str]:
    """Write one word in a named convention (the interface before 0.10).

    Syllabic coda rules: ``drop`` (closing consonants never written), ``echo``
    (written with the next vowel, or the previous one at the end) and
    ``cluster`` (consonants in ``cluster_drop`` left out before a consonant,
    others written with the next vowel, finals left out, doubles written once,
    with optional ``offglides`` and ``glides``). All three are points of
    ``Spelling``; ``dead_vowel`` (a fixed vowel for echoed finals) is kept for
    the echo rule only.
    """
    if kind != "syllabic_cv":
        return Spelling(kind=kind).spell(phonemes, is_vowel)
    if coda == "cluster":
        sp = Spelling(kind=kind, drop_before_consonant=frozenset(cluster_drop), final="drop", geminate_once=True,
                      drop_offglides=frozenset(offglides), hiatus_glides=tuple(dict(glides or {}).items()))
        return sp.spell(phonemes, is_vowel)
    if coda not in ("drop", "echo"):
        raise ValueError(f"unknown coda rule {coda!r}; choose from {CODA_RULES}")
    if coda == "echo" and dead_vowel is not None:
        return _echo_dead_vowel(list(phonemes), is_vowel, dead_vowel)
    return Spelling.preset(f"syllabic_cv/{coda}").spell(phonemes, is_vowel)


def _echo_dead_vowel(ph: list[str], is_vowel: Callable[[str], bool], dead_vowel: str) -> list[str]:
    out: list[str] = []
    i, n = 0, len(ph)
    while i < n:
        p = ph[i]
        if is_vowel(p):
            out.append(p)
            i += 1
        elif i + 1 < n and is_vowel(ph[i + 1]):
            out.append(p + ph[i + 1])
            i += 2
        else:
            nxt = next((q for q in ph[i + 1:] if is_vowel(q)), None)
            out.append(p + (nxt or dead_vowel))
            i += 1
    return out


def spell_texts(texts: Sequence[Sequence[Sequence[str]]], spelling: Spelling,
                is_vowel: Callable[[str], bool]) -> list[list[list[str]]]:
    """Spell texts of phoneme words; each distinct word is spelled once."""
    cache: dict[tuple[str, ...], list[str]] = {}
    out = []
    for t in texts:
        row = []
        for w in t:
            k = tuple(w)
            if k not in cache:
                cache[k] = spelling.spell(k, is_vowel)
            row.append(cache[k])
        out.append(row)
    return out
