"""Infer the spelling from the cipher: search the general spelling family.

The solver is told nothing about how the script spells. It starts from the
best of the named conventions and then makes one change at a time to the
general family (``glyphognosis.spelling.Spelling``): merge two sounds, drop a
sound, write or leave out a given consonant before another consonant, write or
leave out final consonants, write doubled consonants once, leave out a vowel
as the second part of a vowel sequence, or insert a glide in hiatus.

Every change is judged by held-out likelihood of the cipher signs on a part of
the *development* data the key was not fitted on (the validation split, which
the evidence tests use afterwards, is not touched). A change is kept only if

* it beats leaving the spelling as it is, refitted with the same search
  budget (so extra search alone cannot win), with a paired bootstrap 95%
  interval above zero, and
* the gain exceeds the cost of naming it: log(number of changes considered)
  nats, a description-length penalty for choosing one change out of many.

Nothing here knows any script, language or sound inventory: the consonants and
vowels come from the candidate language's own phonemic text.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..spelling import Spelling, spell_texts
from .lm import NgramLM
from .substitution import CipherText, SubstitutionSolver


@dataclass
class SearchBudget:
    screen_iters: int = 3000  # quick local refit for every candidate change
    refit_iters: int = 20000  # careful refit for the shortlisted changes and the status quo
    shortlist: int = 4
    max_changes: int = 12
    screen_words: int = 60000  # reference words used to screen (all are used for the careful refit)
    score_share: float = 0.3  # share of development units held back to judge changes
    t_start: float = 3.0  # nats per 1000 events: a local refit, not a fresh search
    t_end: float = 0.05


def inventory(texts: Sequence[Sequence[Sequence[str]]], vowels: Sequence[str]) -> tuple[list[str], list[str]]:
    freq = Counter(p for t in texts for w in t for p in w)
    vs = [v for v in vowels if v in freq]
    cs = sorted((p for p in freq if p not in set(vowels)), key=lambda p: (-freq[p], p))
    return cs, sorted(vs, key=lambda p: (-freq[p], p))


def candidate_changes(sp: Spelling, consonants: list[str], vowels: list[str]) -> list[tuple[str, Spelling]]:
    """All single changes to ``sp`` within the general family. Mergers point to the more
    frequent sound (lists are ordered by frequency), so units keep the commoner name."""
    out: list[tuple[str, Spelling]] = []
    smap = dict(sp.sound_map)
    for group in (consonants, vowels):
        free = [p for p in group if p not in smap]
        for i, a in enumerate(free):
            for b in free[:i]:  # b is more frequent than a
                out.append((f"merge {a} into {b}", sp.with_changes(sound_map=tuple({**smap, a: b}.items()))))
    for p in consonants + vowels:
        if p not in smap and p not in smap.values():
            out.append((f"lose {p}", sp.with_changes(sound_map=tuple({**smap, p: ""}.items()))))
    for a in list(smap):
        rest = {k: v for k, v in smap.items() if k != a}
        out.append((f"undo {a}>{smap[a] or '0'}", sp.with_changes(sound_map=tuple(rest.items()))))
    if sp.kind == "syllabic_cv":
        drop = set(consonants) if sp.drop_before_consonant is None else set(sp.drop_before_consonant)
        for c in consonants:
            new = drop ^ {c}
            out.append((f"{'write' if c in drop else 'leave out'} {c} before a consonant",
                        sp.with_changes(drop_before_consonant=frozenset(new))))
        out.append((f"final consonants {'echo' if sp.final == 'drop' else 'drop'}",
                    sp.with_changes(final="echo" if sp.final == "drop" else "drop")))
        out.append((f"doubled consonants {'twice' if sp.geminate_once else 'once'}",
                    sp.with_changes(geminate_once=not sp.geminate_once)))
        for v in vowels:
            out.append((f"{'keep' if v in sp.drop_offglides else 'leave out'} {v} after a vowel",
                        sp.with_changes(drop_offglides=sp.drop_offglides ^ {v})))
        glides = dict(sp.hiatus_glides)
        for v in vowels:
            if v in glides:
                out.append((f"no glide after {v}", sp.with_changes(
                    hiatus_glides=tuple((k, g) for k, g in glides.items() if k != v))))
            else:
                for c in consonants:
                    out.append((f"glide {c} after {v}", sp.with_changes(hiatus_glides=tuple({**glides, v: c}.items()))))
    seen, uniq = {sp}, []
    for d, s in out:
        if s not in seen:
            seen.add(s)
            uniq.append((d, s))
    return uniq


def _units(texts, sp: Spelling, is_vowel, dividers: bool) -> list[list[str]]:
    sp_texts = spell_texts(texts, sp, is_vowel)
    if dividers:
        return [w for t in sp_texts for w in t if w]
    return [[u for w in t for u in w] for t in sp_texts]


def _parse(unit: str, phonemes: list[str]) -> list[str] | None:
    out, i = [], 0
    by_len = sorted(phonemes, key=len, reverse=True)
    while i < len(unit):
        p = next((q for q in by_len if unit.startswith(q, i)), None)
        if p is None:
            return None
        out.append(p)
        i += len(p)
    return out


def carry_key(key: np.ndarray, old: SubstitutionSolver, new_lm: NgramLM, new_sp: Spelling, old_sp: Spelling,
              phonemes: list[str], fallback: str) -> np.ndarray:
    del old_sp
    """Carry a key to a changed spelling: each sign keeps its value, rewritten through the
    change of sound map where it applies; values the new spelling never writes fall back."""
    nm = dict(new_sp.sound_map)
    out = np.full(len(key), new_lm.B, dtype=np.int64)
    for i in range(old.S):
        u = old.lm.symbols[key[i]]
        ph = _parse(u, phonemes) if u != "#" else None
        u2 = "".join(nm.get(p, p) for p in ph) if ph is not None else u
        out[i] = new_lm.index.get(u2, new_lm.index.get(u, new_lm.index[fallback]))
    return out


class _Judge:
    """Fits and scores keys for one spelling on a fixed fit/score division of dev."""

    def __init__(self, fit: CipherText, score: CipherText, signs: list[str], order: int, budget: SearchBudget,
                 seed: int):
        self.fit, self.score_ct, self.signs, self.order, self.b, self.seed = fit, score, signs, order, budget, seed

    def evaluate(self, lm: NgramLM, init: np.ndarray, iters: int, tag: str) -> tuple[np.ndarray, np.ndarray, SubstitutionSolver]:
        solver = SubstitutionSolver(lm, self.signs, seed=self.seed)
        nt = solver.table_for(self.fit)
        solver.fit_counts = nt.sign_counts.copy()
        scale = max(nt.events, 1.0) / 1000.0
        rng = random.Random(f"{self.seed}-spelling-{tag}")
        key, _ = solver.anneal(nt, init, rng, iters, self.b.t_start * scale, self.b.t_end * scale)
        per = []
        for u in self.score_ct.units:
            t = solver.table_for(CipherText(units=[u]))
            per.append(solver.score(key, t, held_out=True) if t.events else 0.0)
        return key, np.array(per), solver


def refine_spelling(start: Spelling, start_key_values: dict[str, str], dev: CipherText,
                    phoneme_texts: Sequence[Sequence[Sequence[str]]], vowels: Sequence[str], params: dict,
                    seed: int, budget: SearchBudget | None = None) -> dict[str, Any]:
    """Greedy search of the spelling family from ``start``. Returns the chosen spelling
    and a log of every round (all changes considered are counted, accepted or not)."""
    b = budget or SearchBudget(**params.get("spelling_budget", {}))
    is_vowel = set(vowels).__contains__
    cons, vows = inventory(phoneme_texts, vowels)
    phonemes = cons + vows
    dividers = params["use_dividers"]
    rng = random.Random(f"{seed}-spelling-split")
    idx = list(range(len(dev.units)))
    rng.shuffle(idx)
    k = int(round(len(idx) * b.score_share))
    score_ct = CipherText(units=[dev.units[i] for i in sorted(idx[:k])])
    fit_ct = CipherText(units=[dev.units[i] for i in sorted(idx[k:])])
    judge = _Judge(fit_ct, score_ct, dev.signs(), params["lm_order"], b, seed)
    # screening uses a sample of the reference; careful refits use all of it
    flat = list(phoneme_texts)
    n_words, screen_texts = 0, []
    for t in random.Random(f"{seed}-screen-sample").sample(flat, len(flat)):
        if n_words >= b.screen_words:
            break
        screen_texts.append(t)
        n_words += len(t)

    def lm_for(sp: Spelling, texts) -> NgramLM:
        return NgramLM(_units(texts, sp, is_vowel, dividers), order=params["lm_order"])

    cur = start
    cur_lm = lm_for(cur, phoneme_texts)
    s0 = SubstitutionSolver(cur_lm, dev.signs())
    cur_key = s0.key_array({s: v for s, v in start_key_values.items() if v in cur_lm.index})
    cur_key, cur_scores, cur_solver = judge.evaluate(cur_lm, cur_key, b.refit_iters, "start")
    rounds = []
    for r in range(b.max_changes):
        changes = candidate_changes(cur, cons, vows)
        if not changes:
            break
        screen_cur_lm = lm_for(cur, screen_texts)
        base_key = carry_key(cur_key, cur_solver, screen_cur_lm, cur, cur, phonemes, screen_cur_lm.units[0])
        _, base_scores, _ = judge.evaluate(screen_cur_lm, base_key, b.screen_iters, f"r{r}-stay-screen")
        screened = []
        for j, (desc, sp) in enumerate(changes):
            lm = lm_for(sp, screen_texts)
            if not lm.units:
                continue
            init = carry_key(cur_key, cur_solver, lm, sp, cur, phonemes, lm.units[0])
            _, sc, _ = judge.evaluate(lm, init, b.screen_iters, f"r{r}-c{j}")
            screened.append((float(sc.sum() - base_scores.sum()), desc, sp))
        screened.sort(key=lambda x: -x[0])
        # careful refit: the status quo and the shortlist, same budget each
        stay_key, stay_scores, stay_solver = judge.evaluate(cur_lm, cur_key, b.refit_iters, f"r{r}-stay")
        penalty = math.log(max(2, len(changes)))
        best = None
        tried = []
        for gain_screen, desc, sp in screened[: b.shortlist]:
            lm = lm_for(sp, phoneme_texts)
            init = carry_key(stay_key, stay_solver, lm, sp, cur, phonemes, lm.units[0])
            key, sc, solver = judge.evaluate(lm, init, b.refit_iters, f"r{r}-{desc}")
            d = sc - stay_scores
            boots = np.random.default_rng(seed + r).integers(0, len(d), (1000, len(d)))
            lo = float(np.quantile(d[boots].sum(axis=1), 0.025)) if len(d) else 0.0
            row = {"change": desc, "screen_gain": gain_screen, "gain": float(d.sum()), "ci95_low": lo,
                   "penalty": penalty}
            tried.append(row)
            if lo > 0 and d.sum() > penalty and (best is None or d.sum() > best[0]):
                best = (float(d.sum()), desc, sp, lm, key, sc, solver)
        rounds.append({"round": r + 1, "changes_considered": len(changes), "shortlist": tried,
                       "accepted": best[1] if best else None})
        if best is None:
            cur_key, cur_scores, cur_solver = stay_key, stay_scores, stay_solver
            break
        _, _, cur, cur_lm, cur_key, cur_scores, cur_solver = best
    return {"spelling": cur, "start": start, "rounds": rounds, "final_score": float(cur_scores.sum()),
            "consonants": cons, "vowels": vows,
            "definition": "greedy search of the spelling family; each change judged by held-out log P(cipher) "
                          "on a share of dev units the key was not fitted on, against the unchanged spelling "
                          "refitted with the same budget; kept if the paired-bootstrap 95% lower bound is above 0 "
                          "and the gain exceeds log(number of changes considered)"}
