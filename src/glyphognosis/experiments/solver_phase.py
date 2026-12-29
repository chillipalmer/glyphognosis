"""Solver phase of a blind experiment.

Reads only ``solver_input/`` (blind dev/val corpora, reference text, params).
Must not import ``glyphognosis.experiments.evaluator`` (enforced by tests).
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..corpus.io import load_corpus
from ..decipher.fixed_choice import fixed_choice
from ..decipher.lm import NgramLM
from ..decipher.substitution import WORD_SIGN, CipherText, SubstitutionSolver, converged, sign_margins, stability, to_hypothesis
from ..decipher.related import ReferenceWords, SpellingTrial, read_through_relative
from ..decipher.shared_words import shared_words
from ..decipher.word_model import WordModel, read_rare_signs
from ..decipher.spelling_search import refine_spelling
from ..spelling import Spelling, spell_texts
from ..stats.baselines import surrogate


HYPOTHESES = ("alphabetic", "abjad", "syllabic_cv/drop", "syllabic_cv/echo")  # the spellings tried by default


def _reference_units(ref: list[list[list[str]]], dividers: bool) -> list[list[str]]:
    if dividers:
        return [w for t in ref for w in t if w]
    return [[u for w in t for u in w] for t in ref]


def reference_lm(ref: list[list[list[str]]], params: dict, vocab: list[str] | None = None) -> NgramLM:
    """Language model of the reference (texts -> words -> units) as the cipher is divided.

    With word-signs and no word dividers, the model of whole texts also carries a model
    of single words over the same units (``word_lm``), which scores the word edges
    around a word-sign (see ``word_sign_table``).
    """
    lm = NgramLM(_reference_units(ref, params["use_dividers"]), order=params["lm_order"], vocab=vocab)
    if params.get("word_signs") and not params["use_dividers"]:
        lm.word_lm = NgramLM(_reference_units(ref, True), order=params["lm_order"], vocab=lm.units)
    return lm


def fit_and_score(dev: CipherText, val: CipherText, lm: NgramLM, unit_freq: dict[str, int], params: dict,
                  seed: int) -> dict[str, Any]:
    solver = SubstitutionSolver(lm, dev.signs(), seed=seed, word_signs=params.get("word_signs", False),
                                moves=params.get("moves", "proposals"), run_moves=params.get("run_moves", False))
    # Since 0.13 the first restarts are run as a batch of their own, as many as every null and
    # decoy fit gets (comparison_restarts), and the held-out score of the best of that batch is
    # kept as "val_ll_per_event_matched". The null and decoy tests compare the cipher with that
    # score, so both sides of each comparison get the same search; see run(). The later
    # restarts have the same seeds as before, so the fit itself does not change.
    n_cmp = min(params["restarts"], comparison_restarts(params))
    first = solver.solve(dev, restarts=n_cmp, iters=params["iters"], t_start=params["t_start"],
                         t_end=params["t_end"], unit_freq=unit_freq)
    results = first
    if params["restarts"] > n_cmp:
        results = sorted(first + solver.solve(dev, restarts=params["restarts"] - n_cmp, iters=params["iters"],
                                              t_start=params["t_start"], t_end=params["t_end"],
                                              unit_freq=unit_freq, first_restart=n_cmp), key=lambda kv: -kv[1])
    nt_dev, nt_val = solver.table_for(dev), solver.table_for(val)
    tol = params.get("convergence_tolerance", 0.005)
    min_nats = params.get("convergence_nats", 0.0)
    conv = converged(results, nt_dev.events, tol, min_nats)
    # Adaptive search: if fewer than two independent restarts reach the best score, run
    # more (new seeds, same schedule) up to max_restarts. Agreement is still required;
    # this only spends more search before concluding that the search is unreliable.
    max_r = params.get("max_restarts", 3 * params["restarts"])
    while len(conv) < 2 and len(results) < max_r:
        more = solver.solve(dev, restarts=min(params["restarts"], max_r - len(results)), iters=params["iters"],
                            t_start=params["t_start"], t_end=params["t_end"], unit_freq=unit_freq,
                            first_restart=len(results))
        results = sorted(results + more, key=lambda kv: -kv[1])
        conv = converged(results, nt_dev.events, tol, min_nats)
    best_key, best_dev = results[0]
    freq_key = solver.frequency_key(dev, unit_freq)
    rand_key = solver.random_key(random.Random(f"{seed}-random-baseline"))
    per = lambda sc, nt: sc / nt.events if nt.events else float("nan")
    return {
        "solver": solver,
        "results": results,
        "best_key": best_key,
        "freq_key": freq_key,
        "rand_key": rand_key,
        "scores": {
            "dev_ll_per_event": per(best_dev, nt_dev),
            "val_ll_per_event": per(solver.score(best_key, nt_val, held_out=True), nt_val),
            "val_ll_per_event_matched": per(solver.score(first[0][0], nt_val, held_out=True), nt_val),
            "freq_baseline_val_ll_per_event": per(solver.score(freq_key, nt_val, held_out=True), nt_val),
            "random_baseline_val_ll_per_event": per(solver.score(rand_key, nt_val, held_out=True), nt_val),
            "val_events": nt_val.events,
        },
        "stability": stability(conv, solver.S),
        "events": nt_dev.events,
        "n_converged": len(conv),
    }


def comparison_restarts(params: dict) -> int:
    """Restarts given to every null and decoy fit (no adaptive search for comparison fits)."""
    return max(2, params["restarts"] // 2)


def observed_score(res: dict, params: dict) -> float:
    """The cipher's held-out score as the null and decoy tests compare it.

    Since 0.13 (``matched_search``): the best of the first ``comparison_restarts`` restarts,
    the same search each null and decoy fit gets. Before, the cipher's score was the best of
    up to three times the restarts (adaptive search) against the best of half the restarts
    for each comparison fit. With a search whose restarts end far apart (large sign
    inventories, little text), the extra restarts alone lifted the cipher above every
    comparison: on a development control (a random sign chain, no language) the
    consonant-only reading beat all 19 shuffled copies and all 19 decoy languages by less
    than 0.01 nats per event.
    """
    if params.get("matched_search", False):
        return res["scores"]["val_ll_per_event_matched"]
    return res["scores"]["val_ll_per_event"]


def decoy_reference(ref: list[list[list[str]]], seed: int) -> list[list[list[str]]]:
    """A pseudo-language built from the candidate language's own text.

    Keeps: the unit inventory, word-internal sound patterns up to triples of
    units (a second-order chain with word start and end states, fitted on word
    *types*), the word-frequency distribution, word order and text lengths.
    The chain order matches the trigram language model, so a candidate cannot
    beat its decoys merely through generic sound patterns: it must match the
    cipher in *which* sound sequences are frequent, which comes from its
    vocabulary. (With a first-order decoy chain, unrelated languages beat
    their decoys in 2 of 6 runs.)
    Destroys: which words actually exist. Each real word type is replaced
    by a new pseudo-word, consistently throughout the text.

    If the cipher is in the candidate language (or a relative sharing much of
    its vocabulary), the candidate should fit held-out text better than its
    decoys. If the candidate is wrong, it should not.
    """
    rng = random.Random(f"decoy-{seed}")
    types = sorted({tuple(w) for t in ref for w in t if w})
    start, stop = "\x00start", "\x00end"
    order = 2  # condition on the previous two units: matches the trigram language model
    trans: dict[tuple, Counter] = {}
    for w in types:
        path = [start] * order + list(w) + [stop]
        for i in range(order, len(path)):
            trans.setdefault(tuple(path[i - order:i]), Counter())[path[i]] += 1
    table = {a: (sorted(c), [c[k] for k in sorted(c)]) for a, c in trans.items()}
    max_len = 2 * max(len(w) for w in types)

    def sample() -> tuple[str, ...]:
        hist, out = [start] * order, []
        while len(out) < max_len:
            nxt = rng.choices(*table[tuple(hist[-order:])])[0]
            if nxt == stop:
                break
            out.append(nxt)
            hist.append(nxt)
        return tuple(out)

    used: set[tuple] = set()
    mapping: dict[tuple, list[str]] = {}
    for w in types:
        p = sample()
        tries = 0
        while (not p or p in used) and tries < 500:  # keep word types distinct where possible
            p = sample()
            tries += 1
        p = p or w
        used.add(p)
        mapping[w] = list(p)
    return [[mapping[tuple(w)] if w else [] for w in t] for t in ref]


def decoy_test(dev: CipherText, val: CipherText, ref: list[list[list[str]]], lm: NgramLM, params: dict,
               seed: int, observed: float, early_stop: bool = False, phonemes: list | None = None,
               spelling: Spelling | None = None, vowels: list[str] | None = None) -> dict[str, Any]:
    """Fit the same pipeline with decoy languages in place of the candidate.

    p = (1 + decoys scoring at least the candidate) / (1 + decoys). With
    early_stop, the run stops as soon as the test can no longer pass at
    alpha (with 19 decoys and alpha 0.05: at the first decoy that does as
    well as the candidate), so screening a wrong hypothesis is cheap.
    """
    n = params.get("decoy_runs", 19)
    alpha = params.get("alpha", 0.05)
    vals: list[float] = []
    k = 0
    for j in range(n):
        if phonemes is not None and spelling is not None:
            # Since 0.10.1: decoys are built from the candidate's phonemes and only then respelled,
            # so a spelling that merges away the language's distinctions gives its decoys the same
            # chance (built from already-respelled units, a collapsed spelling had weak decoys).
            dph = decoy_reference(phonemes, seed * 7919 + j)
            dtexts = spell_texts(dph, spelling, set(vowels or []).__contains__)
        else:
            dtexts = decoy_reference(ref, seed * 7919 + j)
        dref = _reference_units(dtexts, params["use_dividers"])
        dlm = reference_lm(dtexts, params, vocab=lm.units)
        dfreq = Counter(u for t in dref for u in t)
        nparams = dict(params, restarts=comparison_restarts(params), max_restarts=0)  # no adaptive search for comparison fits
        r = fit_and_score(dev, val, dlm, dfreq, nparams, seed + 2000 + j)
        vals.append(r["scores"]["val_ll_per_event"])
        k += vals[-1] >= observed
        if early_stop and (k + 1) / (n + 1) > alpha:
            break
    complete = len(vals) == n
    p = (k + 1) / (n + 1)  # with early stopping, a lower bound on the full-run p, already above alpha
    return {"values": vals, "p": p, "complete": complete, "passed": complete and p <= alpha and n > 0}


def null_test(dev: CipherText, val: CipherText, lm: NgramLM, unit_freq: dict[str, int], params: dict, seed: int,
              observed: float, early_stop: bool = False) -> dict[str, Any]:
    """Fit the same pipeline to surrogates of the cipher (see run()); early stopping as in decoy_test."""
    null_kind = params.get("null_kind", "pairs_exact")
    n = params["null_runs"]
    alpha = params.get("alpha", 0.05)
    vals: list[float] = []
    k = 0
    for j in range(n):
        rng = random.Random(f"{seed}-null-{j}")
        if null_kind == "pairs_exact":
            # Since 0.12: each half is shuffled on its own, keeping its sign pairs exactly. The
            # held-out surrogate then has exactly the pairs of the real held-out text, so it is
            # as new to a key fitted on dev as the real text is. Chain samples (pooled or not)
            # make sparse text more repetitive than it is: on short texts with many rare signs,
            # 14% of held-out sign pairs were unseen in dev against 36% in the real text, and
            # even the true reading scored below every surrogate.
            sd = CipherText(units=surrogate(dev.units, null_kind, rng))
            sv = CipherText(units=surrogate(val.units, null_kind, rng))
        elif params.get("null_pooled", True):
            # Since 0.11: one surrogate of the whole cipher, cut back into dev and val, so the
            # two halves share one distribution as the real dev and val do. Fitted on each half
            # separately (before 0.11), the val surrogate followed its own, sparser chain, which
            # a key fitted on dev predicts worse: the null was easier to beat than it should be
            # (seen on non-language controls with a few hundred signs).
            both = surrogate(list(dev.units) + list(val.units), null_kind, rng)
            sd, sv = CipherText(units=both[: len(dev.units)]), CipherText(units=both[len(dev.units):])
        else:
            sd = CipherText(units=surrogate(dev.units, null_kind, rng))
            sv = CipherText(units=surrogate(val.units, null_kind, rng))
        nparams = dict(params, restarts=comparison_restarts(params), max_restarts=0)  # no adaptive search for comparison fits
        r = fit_and_score(sd, sv, lm, unit_freq, nparams, seed + 1000 + j)
        vals.append(r["scores"]["val_ll_per_event"])
        k += vals[-1] >= observed
        if early_stop and (k + 1) / (n + 1) > alpha:
            break
    complete = len(vals) == n
    p = (k + 1) / (n + 1)
    return {"values": vals, "p": p, "complete": complete, "passed": complete and p <= alpha and n > 0}


def _reading_units(solver: SubstitutionSolver, key: np.ndarray, val: CipherText) -> list:
    """Held-out units on which the reading says something about sounds.

    A unit (word, or text without dividers) whose every sign the key reads as a
    word-sign gets no sound reading: the reading and the signs-only model then differ
    only in how they model sign frequencies, which says nothing about the reading.
    Such units are left out of the reading tests (since 0.11). The choice depends on
    the key, fitted on dev, not on how well either model predicts the held-out unit.
    """
    if not solver.word_signs:
        return list(val.units)
    is_w = {s for i, s in enumerate(solver.signs) if key[i] == solver.W}
    return [u for u in val.units if any(x is not None and x not in is_w for x in u)]


def unknown_language_comparison(solver: SubstitutionSolver, key: np.ndarray, dev: CipherText, val: CipherText,
                                order: int, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Does the candidate language explain held-out text better than no language at all?

    The *unknown-language model* is an n-gram model of the signs themselves,
    trained on the dev cipher only. Both models assign probabilities to the
    same held-out sign n-gram events, so their log-likelihoods are directly
    comparable. A real language identification should beat it: the
    reference language brings knowledge the cipher alone does not contain.
    A wrong language can still beat a shuffled cipher (the null above), but
    should not beat this model. Uncertainty: paired bootstrap over held-out
    units (words or inscriptions).
    """
    sign_lm = NgramLM([[s for s in u if s is not None] for u in dev.units], order=order, vocab=solver.signs)
    ident = SubstitutionSolver(sign_lm, solver.signs, channel=False)
    ident_key = ident.key_array({s: s for s in solver.signs})
    diffs, events = [], []
    for u in _reading_units(solver, key, val):
        ct = CipherText(units=[u])
        nt_l, nt_u = solver.table_for(ct), ident.table_for(ct)
        if not nt_l.events:
            continue
        diffs.append(solver.score(key, nt_l, held_out=True) - ident.score(ident_key, nt_u))
        events.append(nt_l.events)
    if not diffs:
        return {"applicable": False}
    d, e = np.array(diffs), np.array(events)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(d), len(d))
        boots.append(d[idx].sum() / e[idx].sum())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"applicable": True, "advantage_per_event": float(d.sum() / e.sum()),
            "ci95": [float(lo), float(hi)], "units": len(d),
            "definition": "held-out log-lik per event under (key + reference language) minus under an "
                          "n-gram model of the signs fitted on dev; > 0 favours the reference language"}


def reading_adds_information(solver: SubstitutionSolver, key: np.ndarray, dev: CipherText, val: CipherText,
                             order: int, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """Does the reading add information to what the cipher already says about itself?

    Two models of each held-out unit (word, or inscription without dividers):
    the reading (key + reference language) and an n-gram model of the signs
    fitted on dev. Their mixture, P = w P_reading + (1 - w) P_signs, is scored
    against the signs model alone. The weight is cross-fitted: chosen on one
    half of the held-out units and scored on the other, then swapped, so the
    gain is honest. A reading that carries no information gets w near 0 and no
    gain; a right reading adds information even when the signs model, fitted
    on the same corpus, predicts its own text better (which happens on large
    real corpora, whose vocabulary is specific to them). This replaced the
    head-to-head comparison as the reading gate in 0.8.0: that comparison
    turned against a 99.8%-correct reading as the corpus grew.
    """
    sign_lm = NgramLM([[x for x in u if x is not None] for u in dev.units], order=order, vocab=solver.signs)
    ident = SubstitutionSolver(sign_lm, solver.signs, channel=False)
    ident_key = ident.key_array({x: x for x in solver.signs})
    a, b, ev = [], [], []
    for u in _reading_units(solver, key, val):
        ct = CipherText(units=[u])
        nt_l, nt_u = solver.table_for(ct), ident.table_for(ct)
        if not nt_l.events:
            continue
        a.append(solver.score(key, nt_l, held_out=True))
        b.append(ident.score(ident_key, nt_u))
        ev.append(nt_l.events)
    if len(a) < 10:
        return {"applicable": False}
    a, b, ev = np.array(a), np.array(b), np.array(ev)
    grid = np.linspace(0.0, 1.0, 101)

    def gains(w: float, idx: np.ndarray) -> np.ndarray:
        if w <= 0:
            return np.zeros(len(idx))
        m = np.logaddexp(np.log(w) + a[idx], np.log1p(-w) + b[idx] if w < 1 else -np.inf)
        return m - b[idx]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(a))
    halves = [perm[: len(a) // 2], perm[len(a) // 2:]]
    g = np.zeros(len(a))
    ws = []
    for fit, test in ((halves[0], halves[1]), (halves[1], halves[0])):
        w = float(grid[np.argmax([gains(x, fit).sum() for x in grid])])
        ws.append(w)
        g[test] = gains(w, test)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(g), len(g))
        boots.append(g[i].sum() / ev[i].sum())
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"applicable": True, "gain_per_event": float(g.sum() / ev.sum()), "ci95": [float(lo), float(hi)],
            "weights": ws, "units": len(g),
            "definition": "held-out log-lik per event of the mixture (reading, signs-only model) minus the "
                          "signs-only model; mixture weight cross-fitted on halves of the held-out units"}


def per_unit_scores(solver: SubstitutionSolver, key: np.ndarray, val: CipherText) -> np.ndarray:
    """Held-out cipher log-likelihood of each validation unit (word or inscription)."""
    out = []
    for u in val.units:
        nt = solver.table_for(CipherText(units=[u]))
        out.append(solver.score(key, nt, held_out=True) if nt.events else 0.0)
    return np.array(out)


def infer_orthography(solver_dir: Path, dev: CipherText, val: CipherText, params: dict, seed: int):
    """Choose the spelling convention by held-out cipher likelihood.

    Each hypothesis turns the candidate language's phonemic text into units
    (letters, consonants only, or CV syllables with codas dropped or echoed),
    fits a key on dev, and scores val. The score is log P(cipher signs), which
    is a proper probability of the same held-out sign sequence under every
    hypothesis, so totals are directly comparable. Since 0.17 the hypotheses are
    ranked by ``SpellingTrial.evidence`` instead, which allows for a reference that is
    only a relative of the cipher's language. A paired bootstrap over
    held-out units decides whether the best beats the runner-up; if not, the
    script type is reported as undetermined between them (the best is still
    used for the rest of the pipeline).
    """
    from ..spelling import to_units

    data = json.loads((solver_dir / "reference_phonemes.json").read_text())
    vowels = set(data["vowels"])
    is_vowel = vowels.__contains__
    rows = []
    for hyp in params.get("orthography_hypotheses", HYPOTHESES):
        kind, _, coda = hyp.partition("/")
        ref = [[to_units(w, kind, is_vowel, coda=coda or "drop") for w in t] for t in data["texts"]]
        ref_units = _reference_units(ref, params["use_dividers"])
        lm = reference_lm(ref, params)
        unit_freq = Counter(u for t in ref_units for u in t)
        res = fit_and_score(dev, val, lm, unit_freq, dict(params, orthography=kind), seed)
        scores = per_unit_scores(res["solver"], res["best_key"], val)
        rows.append({"hypothesis": hyp, "kind": kind, "ref": ref, "lm": lm, "unit_freq": unit_freq, "res": res,
                     "scores": scores, "total": float(scores.sum())})
    # Since 0.17 the spellings are compared by how probable they make the whole text under the model of
    # related languages (decipher.related). The held-out score counts every occurrence of a word that
    # the reference lacks against the right spelling, and does not count how many more signs than
    # units a spelling with few units leaves unexplained; with a relative as reference, a syllabary
    # then often looked like a consonant-only script. The tests below are as before.
    by_evidence = params.get("spelling_choice", "held_out") == "evidence"
    if by_evidence:
        words = Counter(tuple(w) for t in data["texts"] for w in t if w)
        for r in rows:
            sounds = ReferenceWords(words, lambda w, sp=Spelling.preset(r["hypothesis"]): sp.spell(w, is_vowel),
                                    frozenset(vowels))
            r["trial"] = SpellingTrial(r["res"]["solver"], [k for k, _ in r["res"]["results"][:4]],
                                       dev.units + val.units, r["ref"], params, sounds, seed)
        top = max(r["trial"].evidence for r in rows)
        close = [r["trial"] for r in rows if top - r["trial"].evidence < params.get("close_spellings", 100.0)]
        for t in close if len(close) > 1 else []:
            t.search_more()
        for r in rows:
            r["evidence"] = r["trial"].evidence
    rows.sort(key=lambda r: -r["evidence" if by_evidence else "total"])
    best, second = rows[0], rows[1]
    d = best["scores"] - second["scores"]
    rng = np.random.default_rng(seed)
    boots = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(1000)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    determined = bool(lo > 0)
    summary = {
        "chosen": best["kind"],
        "chosen_hypothesis": best["hypothesis"],
        "determined": determined,
        "runner_up": second["hypothesis"],
        "margin_total_nats": float(d.sum()),
        "margin_ci95": [float(lo), float(hi)],
        "totals": {r["hypothesis"]: r["total"] for r in rows},
        "evidence": {r["hypothesis"]: r["evidence"] for r in rows} if by_evidence else None,
        "best_hypothesis": best["hypothesis"],
        "totals_best_kind": best["kind"],
        "definition": "held-out log P(cipher) under each spelling hypothesis, key fitted on dev; "
                      "paired bootstrap over held-out units for best minus runner-up",
    }
    # "None of these": a convention is supported only if, spelled that way, the candidate
    # language beats its decoys and the fit beats the surrogate null. Screen in likelihood
    # order; wrong ones fail fast. (A word-sign script read as a syllabary can beat the
    # decoys, since its signs still follow the language's words, yet fail the null.)
    alpha = params.get("alpha", 0.05)
    chosen, screens = None, {}
    if params.get("decoy_runs", 19) and 1 / (params.get("decoy_runs", 19) + 1) <= alpha:
        for r in rows:
            obs = observed_score(r["res"], params)
            t = decoy_test(dev, val, r["ref"], r["lm"], params, seed, obs, early_stop=True,
                           phonemes=data["texts"], spelling=Spelling.preset(r["hypothesis"]), vowels=data["vowels"])
            scr = {"p_decoy": t["p"], "decoys_run": len(t["values"])}
            r["screen"] = {"decoys": t, "null": None}
            if t["passed"] and params["null_runs"]:
                nt = null_test(dev, val, r["lm"], r["unit_freq"], params, seed, obs, early_stop=True)
                scr.update(p_null=nt["p"], null_runs=len(nt["values"]))
                r["screen"]["null"] = nt
                t = {"passed": nt["passed"]}
            scr["passed"] = bool(t["passed"])
            screens[r["hypothesis"]] = scr
            if t["passed"]:
                chosen = r
                break
        summary["decoy_screen"] = screens
        summary["none_of_these"] = chosen is None
        if chosen is not None and chosen is not best:
            summary.update(chosen=chosen["kind"], chosen_hypothesis=chosen["hypothesis"], determined=False,
                           note=f"{best['hypothesis']} fitted best but failed the decoy test")
        if chosen is None:
            summary.update(chosen=None, chosen_hypothesis="none", determined=False)
    else:
        summary["none_of_these"] = None  # too few decoys to screen
    use = chosen or best
    starts = {r["hypothesis"]: r["res"]["solver"].key_dict(r["res"]["best_key"]) for r in rows}
    return use["ref"], use["res"], use["lm"], use["unit_freq"], summary, use.get("screen"), starts


def run(solver_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Read the cipher, test the reading and write ``solver_output.json``.

    Since 0.21 (``second_look``): a reading that is not trusted and that looks like the wrong kind of
    spelling (``decipher.fixed_choice``) is not the end. The text is read again without that kind of
    spelling. The second reading has to pass every test the first one had to; if it does not, the first
    refusal stands, and nothing is claimed.
    """
    params = json.loads((solver_dir / "params.json").read_text())
    first_params, every = params, params.get("orthography_hypotheses", list(HYPOTHESES))
    if params.get("first_look_hypotheses"):  # for tests: a first reading that has to be in the wrong kind
        first_params = dict(params, orthography_hypotheses=params["first_look_hypotheses"])
    payload = _read(solver_dir, first_params)
    inference = payload["orthography_inference"]
    # With "none of these" every kind of spelling has failed already, so there is nothing left to look at.
    if (params.get("second_look", False) and inference and not inference["none_of_these"]
            and payload["verdict"] != "consistent" and payload["fixed_choice"]["mistaken"]):
        refused = payload["spelling_name"]
        kind = payload["spelling"]["kind"]
        others = [h for h in every if h.partition("/")[0] != kind]
        if len(others) > 1:  # a choice between spellings needs two
            second = _read(solver_dir, dict(params, orthography_hypotheses=others))
            trusted = second["verdict"] == "consistent"
            look = {"refused": refused, "refused_verdict": payload["verdict"],
                    "refused_reason": payload["verdict_reason"], "read_as": second["spelling_name"],
                    "verdict": second["verdict"], "verdict_reason": second["verdict_reason"], "trusted": trusted,
                    "sign_values": second["hypotheses"][0]["sign_values"]}
            payload = second if trusted else payload
            payload["second_look"] = look
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "solver_output.json").write_text(json.dumps(payload, indent=1, default=float))
    return payload


def _read(solver_dir: Path, params: dict) -> dict[str, Any]:
    """One reading of the cipher with its tests and verdict."""
    dev_c = load_corpus(solver_dir / "dev.json")
    val_c = load_corpus(solver_dir / "val.json")
    dividers = params["use_dividers"]
    dev = CipherText.from_corpus(dev_c, use_dividers=dividers)
    val = CipherText.from_corpus(val_c, use_dividers=dividers)
    seed = params["seed"]
    ortho_inference, screened, spelling, search = None, None, None, None
    if params.get("orthography") == "infer":
        ref, main, lm, unit_freq, ortho_inference, screened, starts = infer_orthography(
            solver_dir, dev, val, params, seed)
        params = dict(params, orthography=ortho_inference["chosen"] or ortho_inference["totals_best_kind"])
        base = ortho_inference["chosen_hypothesis"]
        if base == "none":
            base = ortho_inference["best_hypothesis"]
        spelling = Spelling.preset(base)
        if params.get("spelling_search", False):
            # Refine within the general spelling family from every named convention, judged on dev
            # only (val stays for the evidence tests); keep the result that predicts best.
            data = json.loads((solver_dir / "reference_phonemes.json").read_text())
            runs = [refine_spelling(Spelling.preset(h), kv, dev, data["texts"], data["vowels"], params, seed)
                    for h, kv in starts.items()]
            search = max(runs, key=lambda x: x["final_score"])
            search["all_starts"] = [{"start": x["start"].name(), "result": x["spelling"].name(),
                                     "held_out_score": x["final_score"]} for x in runs]
            if search["spelling"] != spelling:
                spelling = search["spelling"]
                ref = spell_texts(data["texts"], spelling, set(data["vowels"]).__contains__)
                ref_units = _reference_units(ref, dividers)
                lm = reference_lm(ref, params)
                unit_freq = Counter(u for t in ref_units for u in t)
                main = fit_and_score(dev, val, lm, unit_freq, params, seed)
                screened = None  # the evidence tests are run again, in full, for the refined spelling
                ortho_inference["none_of_these_before_search"] = ortho_inference.get("none_of_these")
                ortho_inference["none_of_these"] = None  # decided by the evidence tests on the refined spelling
                params = dict(params, orthography=spelling.kind)
    else:
        ref = json.loads((solver_dir / "reference_text.json").read_text())
        ref_units = _reference_units(ref, dividers)
        lm = reference_lm(ref, params)
        unit_freq = Counter(u for t in ref_units for u in t)
        main = fit_and_score(dev, val, lm, unit_freq, params, seed)
    solver = main["solver"]
    hyps = []
    seen: set[bytes] = set()
    for rank, (key, sc) in enumerate(main["results"]):
        b = key.tobytes()
        if b in seen:
            continue
        seen.add(b)
        nt_val = solver.table_for(val)
        nt_dev = solver.table_for(dev)
        scores = {"dev_ll_per_event": sc / nt_dev.events,
                  "val_ll_per_event": solver.score(key, nt_val, held_out=True) / nt_val.events}
        h = to_hypothesis(solver, key, scores, main["stability"] if rank == 0 else None,
                          params["orthography"], hid=f"H{len(hyps) + 1:02d}")
        hyps.append(h)
    # Observational equivalence: hypotheses whose held-out score is within tolerance of the best.
    tol = params.get("equivalence_tolerance", 0.01)
    best_val = hyps[0].scores["val_ll_per_event"]
    for h in hyps[1:]:
        if abs(h.scores["val_ll_per_event"] - best_val) <= tol:
            h.status = "equivalent"
            h.equivalent_to.append(hyps[0].hypothesis_id)

    # Null distribution: same pipeline on order-destroyed surrogates of the cipher.
    # The default null keeps first-order (bigram) structure of the cipher, so a
    # positive verdict needs more than sequential regularity: non-linguistic
    # systems with strong local structure must not pass.
    null_kind = params.get("null_kind", "pairs_exact")
    obs = observed_score(main, params)
    if screened is not None and screened.get("null") is not None:
        null_vals = screened["null"]["values"]
    else:
        null_vals = null_test(dev, val, lm, unit_freq, params, seed, obs)["values"]

    vs_unknown = unknown_language_comparison(solver, main["best_key"], dev, val, params["lm_order"], seed=seed)
    adds_info = reading_adds_information(solver, main["best_key"], dev, val, params["lm_order"], seed=seed)
    reading_test = params.get("reading_test", "adds_information")
    # Effect-size floor: a reading that the cross-fitted mixture barely uses (weight near 0)
    # can pass the interval on a large corpus. Set after a real case (weight 0.01 to 0.03,
    # about 90% of claims wrong); right and close readings in the sweeps sit at 0.23 or more.
    min_w = params.get("min_reading_weight", 0.1)

    # Language test: does the candidate beat pseudo-languages with its own sound patterns but no real words?
    if screened is not None:  # complete when it passed; when it failed, more decoys cannot change that
        decoy_vals = screened["decoys"]["values"]
    else:
        ph = json.loads((solver_dir / "reference_phonemes.json").read_text()) if spelling is not None else None
        decoy_vals = decoy_test(dev, val, ref, lm, params, seed, obs, phonemes=ph and ph["texts"],
                                spelling=spelling, vowels=ph and ph["vowels"])["values"]

    # Every sign read again with whole words of the reference (decipher.word_model, since 0.15). It gives
    # the signs their final values further down; the share of words that the reference lacks is needed here.
    rare = None
    if params.get("rare_signs", False) and not (ortho_inference or {}).get("none_of_these"):
        tol_nats = max(params.get("convergence_tolerance", 0.005) * main["events"], params.get("convergence_nats", 0.0))
        starts_from = [k for k, sc in main["results"] if main["results"][0][1] - sc <= tol_nats]
        rare = read_rare_signs(solver, starts_from, dev.units + val.units,
                               WordModel(ref, lm.units, dividers, order=params["lm_order"]), seed=seed)

    # Since 0.16: many words that the reference lacks mean that it is a relative of the cipher's
    # language, not the language itself. Then the signs are read by a model of such pairs.
    relative = None
    if rare is not None and rare.new_word_rate > params.get("relative_new_words", float("inf")):
        ph_file = solver_dir / "reference_phonemes.json"
        ph = json.loads(ph_file.read_text()) if ph_file.exists() else None
        vowels = frozenset(ph["vowels"]) if ph else frozenset()
        words = None
        if ph and params.get("sound_changes", False):
            words = ReferenceWords(Counter(tuple(w) for t in ph["texts"] for w in t if w),
                                   lambda w: spelling.spell(w, vowels.__contains__), vowels)
        relative = read_through_relative(solver, main["best_key"], dev.units + val.units, ref, params, seed=seed,
                                         reference=words, vowels=vowels)

    null_arr = np.array(null_vals) if null_vals else np.array([np.nan])
    exceed = int((null_arr >= obs).sum())
    p_null = (exceed + 1) / (len(null_vals) + 1) if null_vals else float("nan")
    alpha = params.get("alpha", 0.05)
    language_test = params.get("language_test", "decoys")
    reading_withdrawn = False
    p_decoy = ((sum(v >= obs for v in decoy_vals) + 1) / (len(decoy_vals) + 1)) if decoy_vals else 1.0
    mean_stab = float(main["stability"].mean())
    # Since 0.11 the gate weighs each sign by its dev tokens: the share of the text whose
    # reading equally good restarts agree on. Unweighted, a script with a few hundred rare
    # word-signs (each seen once or twice, flipping between restarts) never passes, however
    # stable the reading of its text is. Per-sign margins still guard every claim.
    dev_counts = solver.table_for(dev).sign_counts
    token_stab = float((main["stability"] * dev_counts).sum() / dev_counts.sum()) if dev_counts.sum() else 0.0
    adds_little = bool(adds_info.get("applicable")) and (
        adds_info["ci95"][0] <= 0 or float(np.mean(adds_info["weights"])) < min_w)
    # Since 0.18: that test takes the reference for the cipher's own language, and it sees only val. If
    # many of the cipher's words look new, or if it finds too little, the reading is judged instead by
    # whether the reference's words occur in texts held out from it (decipher.shared_words).
    shared, min_shared = None, params.get("min_shared_words_nats", math.log(100))
    if (reading_test == "adds_information" and params.get("shared_words_test", False) and rare is not None
            and p_null <= alpha and (language_test != "decoys" or p_decoy <= alpha)
            and (adds_little or rare.new_word_rate > params.get("relative_new_words", float("inf")))):
        ph_file = solver_dir / "reference_phonemes.json"
        shared = shared_words(solver, dev.units + val.units, ref, params, seed=seed, vowels=frozenset(
            json.loads(ph_file.read_text())["vowels"] if ph_file.exists() else ()))
        shared = shared if shared.applicable else None
    # Since 0.19 a reading may also rest on the older test alone, if it is settled: most signs must have one
    # value in nearly all sampled keys. Wrong readings that pass the older test leave most signs open.
    p_sure = params.get("claim_probability", 0.99)
    settled = float((relative.probability >= p_sure).mean()) if relative is not None else 0.0
    rests_on_older_test = (params.get("either_reading_test", False) and shared is not None and shared.nats < min_shared
                           and bool(adds_info.get("applicable")) and not adds_little
                           and settled >= params.get("min_settled_signs", 0.7))
    # Since 0.20: in the wrong kind of spelling (a syllabary read as consonants only) a reading can find the
    # reference's words and pass every test above. The signs then keep apart what the spelling leaves out.
    reader = relative if relative is not None else rare
    choice = fixed_choice(dev.units + val.units, solver.key_dict(main["best_key"] if reader is None else reader.key),
                          WORD_SIGN, seed=seed)
    looks_mistaken = choice.mistaken(params.get("mistaken_own_sign", 0.2), params.get("mistaken_fixed_choice", 0.3))
    mistaken_spelling = params.get("fixed_choice_test", False) and looks_mistaken
    if ortho_inference is not None and ortho_inference.get("none_of_these"):
        verdict = "inconclusive"
        reason = ("under none of the spelling conventions tried (" + ", ".join(ortho_inference["totals"])
                  + ") does the reference language both fit held-out text better than its decoy languages "
                  "and beat the surrogate null: the script may be written another way (for example with "
                  "word signs), the language may be wrong, or the text may not be language")
    elif not null_vals or p_null > alpha:
        verdict = "inconclusive"
        if null_vals and 1 / (len(null_vals) + 1) > alpha:
            reason = f"too few null runs ({len(null_vals)}) to reach alpha={alpha}; run at least {int(1 / alpha) - 1}"
        else:
            reason = f"held-out fit is not better than fits to {null_kind} surrogates of the cipher"
    elif language_test == "decoys" and p_decoy > alpha:
        verdict = "inconclusive"
        reason = ("the cipher has structure beyond the null, but the reference language does not fit held-out "
                  f"text better than decoy languages with the same sound patterns and no real words "
                  f"(p = {p_decoy:.3f}): no evidence that this is the right language")
    elif language_test == "unknown_model" and vs_unknown.get("applicable") and vs_unknown["ci95"][0] <= 0:
        verdict = "inconclusive"
        reason = ("the cipher has structure beyond the null, but the reference language does not explain "
                  "held-out text better than a model of the signs alone (95% interval of the advantage "
                  f"{vs_unknown['ci95'][0]:.3f} to {vs_unknown['ci95'][1]:.3f} nats per event): no evidence "
                  "that this is the right language")
    elif shared is not None and shared.nats < min_shared and not rests_on_older_test:
        verdict = "partial"
        reason = ("the reference language shares vocabulary with the cipher (it beats its decoys), but the "
                  "reading does not show it: texts held out from the reading are not clearly more probable with "
                  f"the reference's words than with its sound patterns alone ({shared.nats:.1f} nats, minimum "
                  f"{min_shared:.1f}): the language may be related, but no sign value is supported")
        reading_withdrawn = True
    elif shared is None and reading_test == "adds_information" and adds_little:
        verdict = "partial"
        reason = ("the reference language shares vocabulary with the cipher (it beats its decoys), but the "
                  "reading adds little or no information to a model of the signs alone (95% interval of the "
                  f"held-out gain {adds_info['ci95'][0]:.3f} to {adds_info['ci95'][1]:.3f} nats per event; "
                  f"mixture weight of the reading {float(np.mean(adds_info['weights'])):.2f}, minimum {min_w}): "
                  "the language may be related, but no sign value is supported")
        reading_withdrawn = True
    elif reading_test == "head_to_head" and vs_unknown.get("applicable") and vs_unknown["ci95"][1] < 0:
        verdict = "partial"
        reason = ("the reference language shares vocabulary with the cipher (it beats its decoys), but the "
                  "reading predicts held-out text worse than a model of the signs alone (95% interval "
                  f"{vs_unknown['ci95'][0]:.3f} to {vs_unknown['ci95'][1]:.3f} nats per event): the language "
                  "may be related, but no sign value is supported")
        reading_withdrawn = True
    elif main["n_converged"] < 2:
        verdict = "partial"
        reason = ("held-out fit beats the null, but fewer than two restarts reached the best score even with "
                  "extra restarts, so the reading is not reproducible and no sign value is claimed")
        reading_withdrawn = True  # one search result cannot support sign-level claims
    elif token_stab < params.get("stability_threshold", 0.8):
        verdict = "partial"
        reason = ("held-out fit beats the null, but equally good restarts disagree on the values of signs "
                  f"covering {1 - token_stab:.0%} of the text")
        reading_withdrawn = True  # since 0.10.1: no sign claims under any partial verdict
    elif mistaken_spelling:
        verdict = "partial"
        reason = ("the reading passes every other test, but probably in the wrong kind of spelling: only "
                  f"{choice.own_sign:.0%} of the text stands for sounds with a sign of their own, and in "
                  f"{choice.fixed:.0%} of it the choice among the signs of one sound is fixed by their surroundings, "
                  "so they write something that this spelling leaves out; no sign value is claimed")
        reading_withdrawn = True
    else:
        verdict = "consistent"
        reason = ("held-out fit beats the null and equally good restarts agree; this is predictive "
                  "consistency with the reference language, not proof of a reading")
    tol_conv = params.get("convergence_tolerance", 0.005)
    # Per-sign margins. Measured on held-out val by default: margins on the
    # data the key was fitted to are inflated by the fit itself (selection
    # bias), which made small-corpus margins badly overconfident.
    margins_dev = sign_margins(solver, main["best_key"], solver.table_for(dev))
    margins_val = sign_margins(solver, main["best_key"], solver.table_for(val))
    margin_split = params.get("margin_split", "val")
    margins = margins_val if margin_split == "val" else margins_dev
    mthr = params.get("margin_threshold", 3.0)
    if verdict == "inconclusive" or reading_withdrawn:
        under = sorted(margins)  # no sign-level claim survives a failed global test
    else:
        # Since 0.14 a claimed value must also be shared by the equally good restarts: the margin
        # looks only at changes of one or two signs, the restarts also find larger ones.
        stable = {s: main["stability"][i] >= params.get("claim_stability", 0.0) for i, s in enumerate(solver.signs)}
        under = sorted(s for s, m in margins.items() if m["margin"] < mthr or not stable[s])
    # The verdict above rests on keys the search fitted without the texts it is tested on. Once it
    # stands, the signs get their values from all the text the solver has (dev and val), read with
    # whole words of the reference and averaged over keys (decipher.word_model, since 0.15).
    probability = {}
    search_key = solver.key_dict(main["best_key"])
    if rare is not None:
        final = solver.key_dict(reader.key)
        probability = {s: float(reader.probability[i]) for i, s in enumerate(solver.signs)}
        hyps[0].sign_values = {s: [u] for s, u in final.items()}
        if verdict == "consistent":
            # A margin on val says nothing about a sign that val does not contain, so a value may
            # also be claimed on its probability. A claim by margin must survive the new reading.
            # The probability takes the reference's words for the cipher's own. When most of the
            # cipher's words look new (a relative of the language), only the margin supports claims.
            # The model of related languages (0.16) allows for such words, and its probability is
            # the only support there: the margin counts every occurrence of a replaced word.
            # It has its own limit: a reference that knows next to none of the words supports nothing.
            # Since 0.18 the test of shared words, if passed, shows that it knows enough of them.
            trusted = (shared is not None or relative.new_word_rate <= params.get("relative_max_new_words", 0.8)
                       if relative is not None
                       else rare.new_word_rate <= params.get("claim_max_new_words", 0.5))
            # Since 0.19 a claim through a relative needs a higher probability (relative_claim_probability): the
            # model leaves out some of the ways in which related languages differ, so it is too sure of itself.
            p_claim = p_sure if relative is None else max(p_sure, params.get("relative_claim_probability", 0.0))
            p_claim = p_claim if trusted else float("inf")
            by_margin = set(final) - set(under) if relative is None else set()
            under = sorted(s for s in final if probability[s] < p_claim and not (
                s in by_margin and final[s] == search_key[s] and probability[s] >= 0.9))
    hyps[0].open_questions = [f"sign {s} is underdetermined: {margin_split} margin {margins[s]['margin']:.2f} nats, "
                              f"stability {main['stability'][solver.sign_index[s]]:.2f}"
                              for s in under]
    if verdict != "inconclusive" and under:
        why = f"{margin_split} margin < {mthr} nats, or equally good restarts disagree"
        if relative is not None and verdict == "consistent":
            why = (f"probability under the model of related languages < {p_claim}, or "
                   "the value rests on word endings or beginnings alone" if trusted else
                   "nearly all of the cipher's words are new to the reference, which supports no claims")
        elif rare is not None and verdict == "consistent":
            why += (f"; and probability under the word model < {params.get('claim_probability', 0.99)}" if trusted else
                    "; the word model supports no claims, since most of the cipher's words are new to the reference")
        reason += f"; {len(under)} of {len(margins)} signs remain underdetermined ({why})"

    return {
        "hypotheses": [h.to_dict() for h in hyps],
        "baseline_keys": {"frequency_rank": solver.key_dict(main["freq_key"]),
                          "random": solver.key_dict(main["rand_key"])},
        "scores": main["scores"],
        "null": {"kind": f"{null_kind} surrogate of dev and val cipher, same solver",
                 "val_ll_per_event": null_vals, "p_value": p_null},
        "vs_unknown_language": vs_unknown,
        "reading_adds_information": adds_info,
        "shared_words": None if shared is None else shared.to_dict(),
        "settled_signs": settled if relative is not None else None,
        "rests_on_older_test": rests_on_older_test,
        "fixed_choice": dict(choice.to_dict(), mistaken=looks_mistaken),
        "second_look": None,
        "reading_test": reading_test,
        "orthography_inference": ortho_inference,
        "spelling": spelling.to_dict() if spelling is not None else None,
        "spelling_name": spelling.name() if spelling is not None else None,
        "spelling_search": None if search is None else {
            "start": search["start"].name(), "result": search["spelling"].name(), "rounds": search["rounds"],
            "all_starts": search["all_starts"], "definition": search["definition"]},
        "decoys": {"val_ll_per_event": decoy_vals, "p_value": p_decoy, "language_test": language_test,
                   "kind": "pseudo-languages: candidate's units, pair-level sound patterns, word frequencies and "
                           "word order, with every word replaced by an invented one"},
        "mean_sign_stability": mean_stab,
        "token_weighted_sign_stability": token_stab,
        "restarts_converged": main["n_converged"],
        "sign_margins": margins,
        "sign_margins_dev": margins_dev,
        "margin_split": margin_split,
        "search_key": search_key,
        "sign_probability": probability,
        "rare_signs": None if rare is None else {
            "new_word_rate": rare.new_word_rate, "chain_scores": rare.chain_scores,
            "signs_changed": sum(hyps[0].sign_values[s] != [u] for s, u in search_key.items()),
            "definition": "sign values are the most frequent ones over sampled keys given dev and val, with the "
                          "reference's words; scores, margins and the verdict belong to search_key, fitted on dev"},
        "related_language": None if relative is None else {
            "new_word_rate": relative.new_word_rate, "chain_scores": relative.chain_scores,
            "sound_changes": [dict(c.to_dict(), gain_nats=g) for c, g in relative.sound_changes],
            "definition": "the reference lacks many of the cipher's words, so the final sign values come from "
                          "decipher.related, which takes it for a relative of the cipher's language"},
        "underdetermined_signs": under,
        "margin_threshold": mthr,
        "verdict": verdict,
        "verdict_reason": reason,
        "lm": {"order": lm.order, "units": len(lm.units), "train_tokens": lm.train_tokens},
        "dev_sign_counts": dict(Counter(s for u in dev.units for s in u if s is not None)),
        "val_sign_counts": dict(Counter(s for u in val.units for s in u if s is not None)),
    }
