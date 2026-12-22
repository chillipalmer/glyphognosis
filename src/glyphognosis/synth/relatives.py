"""Sister languages: two languages descended from one ancestor by regular sound changes.

``derive_language`` gives the solver a *descendant* of the cipher's language. Each sound of
the cipher then has one counterpart in the reference, so a key that names each sign after
its counterpart absorbs every change. Real relatives are mostly sisters: both have changed
since they parted. Then the cipher's language may have merged sounds that the reference keeps
apart, a sound may have changed only in some surroundings, and a consonant may have been lost
on either side. One sign then corresponds to several units of the reference, depending on the
word, which no key of one value per sign expresses.

Nothing here is modelled on a particular language family: changes are drawn at random from
the general types below.
"""

from __future__ import annotations

import copy
import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Sequence

from ..spelling import Spelling
from .language import CONSONANTS, VOWELS, SyntheticLanguage, Word

CONSONANT_PLACES = ("everywhere", "first", "last", "between vowels", "before a consonant", "before")
VOWEL_PLACES = ("everywhere", "last", "before a consonant")
Tagged = tuple[tuple[str, int], ...]  # (sound, position of its ancestor in the ancestral word)


@dataclass(frozen=True)
class SoundChange:
    source: str
    target: str  # "" = lost
    place: str = "everywhere"
    vowel: str | None = None  # for place "before": the following vowel

    def applies(self, w: Tagged, i: int, vowels: set[str]) -> bool:
        if w[i][0] != self.source:
            return False
        before = w[i - 1][0] if i else None
        after = w[i + 1][0] if i + 1 < len(w) else None
        return {"everywhere": True, "first": before is None, "last": after is None,
                "between vowels": before in vowels and after in vowels,
                "before a consonant": after is not None and after not in vowels,
                "before": after == self.vowel}[self.place]

    def apply(self, w: Tagged, vowels: set[str]) -> Tagged:
        out = tuple((self.target if self.applies(w, i, vowels) else p, k) for i, (p, k) in enumerate(w))
        out = tuple(x for x in out if x[0])
        return out if out else w  # a word never vanishes

    def name(self) -> str:
        where = f"before {self.vowel}" if self.place == "before" else self.place
        return f"{self.source} > {self.target or 'lost'}, {where}"


def draw_changes(consonants: Sequence[str], vowels: Sequence[str], n: int, rng: random.Random) -> list[SoundChange]:
    """``n`` changes, each to a sound the language has, to a new sound, or (consonants) to nothing."""
    cons, vows = list(consonants), list(vowels)
    out: list[SoundChange] = []
    while len(out) < n:
        is_c = rng.random() < 0.65
        group, stock = (cons, CONSONANTS) if is_c else (vows, VOWELS)
        if len(group) < 3:
            continue
        source = rng.choice(group)
        place = rng.choice(CONSONANT_PLACES if is_c else VOWEL_PLACES)
        new = [x for x in stock if x not in group]
        r = rng.random()
        if is_c and r < 0.2:
            target = ""
        elif new and r < 0.4:
            target = rng.choice(new)
            group.append(target)
        else:
            target = rng.choice([x for x in group if x != source])
        if place == "everywhere":
            group.remove(source)
        out.append(SoundChange(source, target, place, rng.choice(vows) if place == "before" else None))
    return out


class ChangedLanguage(SyntheticLanguage):
    """A language whose words are those of ``ancestor`` after ``changes``, applied in order.

    A share ``replaced`` of the stems is new (built like the ancestor's, then changed like the
    rest), and word frequencies are re-weighted by noise of size ``drift``.
    """

    def __init__(self, ancestor: SyntheticLanguage, changes: Sequence[SoundChange], replaced: float, drift: float,
                 name: str):
        self.__dict__.update(copy.deepcopy(ancestor.__dict__))
        rng = random.Random(f"changed-{ancestor.cfg.seed}-{name}")
        self.cfg.seed = f"{ancestor.cfg.seed}-{name}"
        self.changes = list(changes)
        self.old_vowels = set(ancestor.vowels) | {c.target for c in changes if c.source in VOWELS}
        self.new_lemmas: set[int] = set()
        for i, st in enumerate(self.stems):
            if rng.random() < replaced:
                self.new_lemmas.add(i)
                self.stems[i] = tuple(rng.choices(ancestor.vowels, ancestor.v_weights)[0] if p in ancestor.vowels
                                      else rng.choices(ancestor.consonants, ancestor.c_weights)[0] for p in st)
        self.stem_weights = [w * math.exp(rng.gauss(0, drift)) for w in self.stem_weights]
        self._changed: dict[tuple[str, ...], Tagged] = {}
        words = [s + e for s in self.stems for e in [(), *self.suffixes]]
        sounds = {p for w in words for p, _ in self.change(w)}
        self.consonants = sorted(p for p in sounds if p not in VOWELS)
        self.vowels = sorted(p for p in sounds if p in VOWELS)
        self.c_weights, self.v_weights = [1.0] * len(self.consonants), [1.0] * len(self.vowels)

    def change(self, ancestral: tuple[str, ...]) -> Tagged:
        if ancestral not in self._changed:
            w: Tagged = tuple((p, k) for k, p in enumerate(ancestral))
            for c in self.changes:
                w = c.apply(w, self.old_vowels)
            self._changed[ancestral] = w
        return self._changed[ancestral]

    def _word(self, rng: random.Random, cls: int) -> Word:
        w = super()._word(rng, cls)
        return Word(stem=tuple(p for p, _ in self.change(w.stem + w.suffix)), suffix=(), lemma_id=w.lemma_id,
                    suffix_id=w.suffix_id)


def sister_languages(ancestor: SyntheticLanguage, changes: tuple[int, int], replaced: float, drift: float,
                     seed: int) -> tuple[ChangedLanguage, ChangedLanguage]:
    """The cipher's language and the reference: ``changes[0]`` and ``changes[1]`` sound changes away
    from ``ancestor``. Replaced words and frequency noise are all put on the reference's side."""
    rng = random.Random(f"sisters-{ancestor.cfg.seed}-{seed}")
    own = draw_changes(ancestor.consonants, ancestor.vowels, changes[0], rng)
    other = draw_changes(ancestor.consonants, ancestor.vowels, changes[1], rng)
    return (ChangedLanguage(ancestor, own, 0.0, 0.0, "cipher"),
            ChangedLanguage(ancestor, other, replaced, drift, f"reference-{seed}"))


def _tagged_units(word: Tagged, spelling: Spelling) -> list[tuple[str, int | None, int | None]]:
    """Written units of a word, each with the ancestral positions of its consonant and its vowel."""
    toks = [f"{p}|{k};" for p, k in word]
    out = []
    for u in spelling.spell(toks, lambda t: t[0] in VOWELS):
        cons = vow = None
        text = ""
        for part in u.split(";"):
            if part and "|" in part:
                p, k = part.split("|")
                text += p
                if p in VOWELS:
                    vow = int(k)
                else:
                    cons = int(k)
            else:
                text += part
        out.append((text, cons, vow))
    return out


def _regular(c: Counter, min_share: float) -> list[str]:
    return sorted(x for x, n in c.items() if n >= min_share * sum(c.values()))


def unit_correspondence(cipher: ChangedLanguage, reference: ChangedLanguage, spelling: Spelling,
                        min_share: float = 0.2) -> dict[str, list[str]]:
    """For each written unit of the cipher's language, the reference units that regularly stand in its place.

    Counted over the words both languages inherited, in proportion to their frequency in the
    cipher's language. A unit of the reference counts as a counterpart if it stands there in at
    least ``min_share`` of the cases. A unit found in no inherited word gets the units composed of
    its sounds' own regular counterparts. The spelling must be one of the named conventions. This
    is ground truth and must stay on the evaluator side.
    """
    counts: dict[str, Counter] = {}
    sounds: dict[str, Counter] = {}
    ends = list(zip(cipher.suffixes, cipher.suffix_weights))
    total = sum(w for _, w in ends) or 1.0
    written: dict[str, tuple[str, ...]] = {}  # unit -> its sounds
    for i, stem in enumerate(cipher.stems):
        forms = [(e, w / total) for e, w in ends] if cipher.inflecting[i] and ends else [((), 1.0)]
        for e, share in forms:
            mine = cipher.change(stem + e)
            a = _tagged_units(mine, spelling)
            at = {k: p for p, k in mine}
            for u, c, v in a:
                written[u] = tuple(at[k] for k in (c, v) if k is not None)
            if i in reference.new_lemmas:
                continue
            weight = share * cipher.stem_weights[i]
            theirs = reference.change(stem + e)
            other = {k: p for p, k in theirs}
            for p, k in mine:
                sounds.setdefault(p, Counter())[other.get(k, "")] += weight
            b = _tagged_units(theirs, spelling)
            by_cons = {c: u for u, c, _ in b if c is not None}
            for u, c, v in a:
                if c is None and v is None:  # the carrier of a word without consonants
                    got = u
                else:
                    got = by_cons.get(c) if c is not None else None
                if got is None:  # a vowel, or a consonant that the reference lost: the unit that writes the vowel
                    near = [(-1 if x is None else x, t) for t, x, y in b
                            if y == v and v is not None and (x is None or x < v)]
                    got = max(near)[1] if near else None
                if got is not None:
                    counts.setdefault(u, Counter())[got] += weight
    out = {}
    for u, parts in sorted(written.items()):
        if u in counts:
            out[u] = _regular(counts[u], min_share)
        else:
            whole = [""]
            for p in parts:
                whole = [x + y for x in whole for y in _regular(sounds.get(p, Counter({p: 1})), min_share)]
            out[u] = sorted({x for x in whole if x})
    return out
