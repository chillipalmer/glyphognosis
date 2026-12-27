"""Do signs that a reading takes for one sound really stand for one sound? (since 0.20)

A reading in the wrong kind of spelling can be half right. If a syllabary is read as a script that
writes consonants only, the signs for ta, ti and tu all get the value t. Those values are not what the
signs stand for, but they give the right consonants, so words of the reference turn up, also in
held-out text, and no test of words finds anything wrong.

What such a reading leaves unexplained is why there are several signs for each sound. If they were
interchangeable, any of them could stand in any place. If each writes something that this kind of
spelling leaves out, the choice between them follows the word. So every sign is looked at with its
surroundings, that is, with the values before and after it: do places with the same surroundings have
the same sign more often than signs dealt out at random would?

A right reading can have a few such sounds too: the reference may have lost a distinction that the
cipher's language keeps, and some signs are misread. It is the reading as a whole that gives a wrong
kind of spelling away: next to no sound has a sign of its own, and the choice is fixed for many.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

SHUFFLES = 199
MAX_P = 0.01  # share of shuffles that agree as well as the text does
MIN_EXCESS = 0.25  # agreement beyond chance, as a share of the most there could be


@dataclass
class FixedChoice:
    own_sign: float  # share of the sound signs' tokens whose value has no other sign
    fixed: float  # share of the tokens whose value has several signs, the choice fixed by the surroundings
    values: dict[str, dict]  # for every value with several signs

    def mistaken(self, max_own_sign: float, min_fixed: float) -> bool:
        """Do the signs keep apart what this kind of spelling does not write?"""
        return self.own_sign < max_own_sign and self.fixed >= min_fixed

    def to_dict(self) -> dict:
        return {"own_sign": self.own_sign, "fixed": self.fixed, "values": self.values,
                "definition": "shares of the tokens of sound signs: own_sign, those whose value no other sign has; "
                              "fixed, those whose value has several signs, where places with the same values before "
                              "and after have the same sign more often than by chance"}


def _pairs(items: Sequence[str]) -> int:
    return sum(k * (k - 1) // 2 for k in Counter(items).values())


def fixed_choice(units: Sequence[Sequence[str | None]], reading: Mapping[str, str], word_sign: str | None = None,
                 seed: int = 0) -> FixedChoice:
    """``units`` are the cipher's texts (words, with word dividers), ``reading`` gives each sign its value."""
    places: dict[str, dict[tuple, list[str]]] = defaultdict(lambda: defaultdict(list))
    for u in units:
        values = ["#", *(reading.get(s) if s is not None else None for s in u), "#"]
        for i, s in enumerate(u, 1):
            if values[i] is not None and values[i] != word_sign:
                places[values[i]][values[i - 1], values[i + 1]].append(u[i - 1])
    total = own = fixed = 0
    details: dict[str, dict] = {}
    rng = random.Random(f"fixed-choice-{seed}")
    for value in sorted(places):
        signs = [s for x in places[value].values() for s in x]
        n = len(signs)
        total += n
        if len(set(signs)) == 1:
            own += n
            continue
        groups = [x for x in places[value].values() if len(x) > 1]
        pairs = sum(len(x) * (len(x) - 1) // 2 for x in groups)
        same = sum(_pairs(x) for x in groups)
        chance = pairs * _pairs(signs) / (n * (n - 1) // 2)
        excess = (same - chance) / (pairs - chance) if pairs > chance else 0.0
        p = 1.0
        if excess >= MIN_EXCESS:
            as_good = 0
            for _ in range(SHUFFLES):
                rng.shuffle(signs)
                at = agree = 0
                for x in groups:
                    agree += _pairs(signs[at:at + len(x)])
                    at += len(x)
                as_good += agree >= same
            p = (1 + as_good) / (1 + SHUFFLES)
            if p <= MAX_P:
                fixed += n
        details[value] = {"signs": len(set(signs)), "tokens": n, "excess": excess, "p": p}
    return FixedChoice(own / total if total else 1.0, fixed / total if total else 0.0, details)
