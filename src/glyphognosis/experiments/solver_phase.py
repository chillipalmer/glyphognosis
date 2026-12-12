"""Solver phase of a blind experiment.

Reads only ``solver_input/`` (blind dev/val corpora, reference text, params).
Must not import ``glyphognosis.experiments.evaluator`` (enforced by tests).
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..corpus.io import load_corpus
from ..decipher.lm import NgramLM
from ..decipher.substitution import CipherText, SubstitutionSolver, converged, sign_margins, stability, to_hypothesis
from ..stats.baselines import surrogate


def _reference_units(ref: list[list[list[str]]], dividers: bool) -> list[list[str]]:
    if dividers:
        return [w for t in ref for w in t if w]
    return [[u for w in t for u in w] for t in ref]


def fit_and_score(dev: CipherText, val: CipherText, lm: NgramLM, unit_freq: dict[str, int], params: dict,
                  seed: int) -> dict[str, Any]:
    solver = SubstitutionSolver(lm, dev.signs(), seed=seed)
    results = solver.solve(dev, restarts=params["restarts"], iters=params["iters"],
                           t_start=params["t_start"], t_end=params["t_end"], unit_freq=unit_freq)
    nt_dev, nt_val = solver.table_for(dev), solver.table_for(val)
    best_key, best_dev = results[0]
    conv = converged(results, nt_dev.events, params.get("convergence_tolerance", 0.005))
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
            "freq_baseline_val_ll_per_event": per(solver.score(freq_key, nt_val, held_out=True), nt_val),
            "random_baseline_val_ll_per_event": per(solver.score(rand_key, nt_val, held_out=True), nt_val),
            "val_events": nt_val.events,
        },
        "stability": stability(conv, solver.S),
        "n_converged": len(conv),
    }


def run(solver_dir: Path, out_dir: Path) -> dict[str, Any]:
    params = json.loads((solver_dir / "params.json").read_text())
    dev_c = load_corpus(solver_dir / "dev.json")
    val_c = load_corpus(solver_dir / "val.json")
    ref = json.loads((solver_dir / "reference_text.json").read_text())
    dividers = params["use_dividers"]
    dev = CipherText.from_corpus(dev_c, use_dividers=dividers)
    val = CipherText.from_corpus(val_c, use_dividers=dividers)
    ref_units = _reference_units(ref, dividers)
    lm = NgramLM(ref_units, order=params["lm_order"])
    unit_freq = Counter(u for t in ref_units for u in t)
    seed = params["seed"]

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
    null_kind = params.get("null_kind", "chain1")
    null_vals = []
    for j in range(params["null_runs"]):
        rng = random.Random(f"{seed}-null-{j}")
        sd = CipherText(units=surrogate(dev.units, null_kind, rng))
        sv = CipherText(units=surrogate(val.units, null_kind, rng))
        nparams = dict(params, restarts=max(2, params["restarts"] // 2))
        r = fit_and_score(sd, sv, lm, unit_freq, nparams, seed + 1000 + j)
        null_vals.append(r["scores"]["val_ll_per_event"])

    obs = main["scores"]["val_ll_per_event"]
    null_arr = np.array(null_vals) if null_vals else np.array([np.nan])
    exceed = int((null_arr >= obs).sum())
    p_null = (exceed + 1) / (len(null_vals) + 1) if null_vals else float("nan")
    alpha = params.get("alpha", 0.05)
    mean_stab = float(main["stability"].mean())
    if not null_vals or p_null > alpha:
        verdict = "inconclusive"
        if null_vals and 1 / (len(null_vals) + 1) > alpha:
            reason = f"too few null runs ({len(null_vals)}) to reach alpha={alpha}; run at least {int(1 / alpha) - 1}"
        else:
            reason = f"held-out fit is not better than fits to {null_kind} surrogates of the cipher"
    elif main["n_converged"] < 2:
        verdict = "partial"
        reason = ("held-out fit beats the null, but fewer than two restarts reached the best score, "
                  "so the search cannot show the solution is stable; run more restarts")
    elif mean_stab < params.get("stability_threshold", 0.8):
        verdict = "partial"
        reason = "held-out fit beats the null, but equally good restarts disagree on many sign values"
    else:
        verdict = "consistent"
        reason = ("held-out fit beats the null and equally good restarts agree; this is predictive "
                  "consistency with the reference language, not proof of a reading")
    # Per-sign margins. Measured on held-out val by default: margins on the
    # data the key was fitted to are inflated by the fit itself (selection
    # bias), which made small-corpus margins badly overconfident.
    margins_dev = sign_margins(solver, main["best_key"], solver.table_for(dev))
    margins_val = sign_margins(solver, main["best_key"], solver.table_for(val))
    margin_split = params.get("margin_split", "val")
    margins = margins_val if margin_split == "val" else margins_dev
    mthr = params.get("margin_threshold", 3.0)
    if verdict == "inconclusive":
        under = sorted(margins)  # no sign-level claim survives a failed global test
    else:
        under = sorted(s for s, m in margins.items() if m["margin"] < mthr)
    hyps[0].open_questions = [f"sign {s} is underdetermined: {margin_split} margin {margins[s]['margin']:.2f} nats"
                              for s in under]
    if verdict != "inconclusive" and under:
        reason += (f"; {len(under)} of {len(margins)} signs remain underdetermined "
                   f"({margin_split} margin < {mthr} nats)")

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "hypotheses": [h.to_dict() for h in hyps],
        "baseline_keys": {"frequency_rank": solver.key_dict(main["freq_key"]),
                          "random": solver.key_dict(main["rand_key"])},
        "scores": main["scores"],
        "null": {"kind": f"{null_kind} surrogate of dev and val cipher, same solver",
                 "val_ll_per_event": null_vals, "p_value": p_null},
        "mean_sign_stability": mean_stab,
        "restarts_converged": main["n_converged"],
        "sign_margins": margins,
        "sign_margins_dev": margins_dev,
        "margin_split": margin_split,
        "underdetermined_signs": under,
        "margin_threshold": mthr,
        "verdict": verdict,
        "verdict_reason": reason,
        "lm": {"order": lm.order, "units": len(lm.units), "train_tokens": lm.train_tokens},
        "dev_sign_counts": dict(Counter(s for u in dev.units for s in u if s is not None)),
        "val_sign_counts": dict(Counter(s for u in val.units for s in u if s is not None)),
    }
    (out_dir / "solver_output.json").write_text(json.dumps(payload, indent=1, default=float))
    return payload
