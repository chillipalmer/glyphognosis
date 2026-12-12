"""Evidence sweeps.

    python benchmarks/sweep.py OUT_DIR [--grid size|controls|distance] [--workers 4] [--seeds 3]
                                       [--sizes 10 20 40 ...] [--scripts ...]

Grids:

* ``size``      script type x corpus size (how much text is needed?)
* ``controls``  non-linguistic controls x corpus size (do they stay inconclusive?)
* ``distance``  reference-language distance x corpus size (what if the language is only related?)

For every (script type, corpus size, seed) a full blind experiment is run.
Outputs, under OUT_DIR:

* runs/<script>_n<size>_s<seed>/   complete experiment directories
* rows.json                         one row per run
* calibration.json                  sign accuracy per margin bin, per script
* sweep.md                          tables for docs/BENCHMARKS.md

Corpus size is reported both in inscriptions and in dev-set sign tokens,
because inscription length differs between script types.
"""

from __future__ import annotations

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from glyphognosis.experiments.runner import ExperimentConfig, run_experiment

GRIDS: dict[str, dict] = {
    "size": {
        "sizes": [10, 20, 40, 80, 160, 320],
        "conditions": {
            "alphabetic": {"script": {}, "iters": 30000},
            "alphabetic_no_dividers": {"script": {"word_dividers": False}, "iters": 30000},
            "abjad": {"script": {"orthography": "abjad"}, "iters": 30000},
            "syllabic_cv": {"script": {"orthography": "syllabic_cv"}, "iters": 150000},
        },
    },
    "controls": {
        "sizes": [20, 80, 320],
        "conditions": {
            "control_iid_powerlaw": {"control": "iid_powerlaw", "iters": 30000},
            "control_chain_random": {"control": "chain_random", "iters": 30000},
            "control_slots": {"control": "slots", "iters": 30000},
        },
    },
    "distance": {
        "sizes": [40, 160],
        "conditions": {
            **{f"alphabetic_d{d}": {"reference": {"divergence": d}, "iters": 30000}
               for d in (0.0, 0.15, 0.3, 0.5, 0.75, 1.0)},
            "alphabetic_unrelated": {"reference": {"unrelated": True}, "iters": 30000},
        },
    },
}
MARGIN_BINS = [0.0, 1.0, 3.0, 10.0, 30.0, float("inf")]


def run_one(args: tuple[str, int, int, str]) -> dict:
    script, size, seed, out = args
    spec = {c: v for g in GRIDS.values() for c, v in g["conditions"].items()}[script]
    name = f"{script}_n{size}_s{seed}"
    run_dir = Path(out) / "runs" / name
    cfg = ExperimentConfig(name=name, seed=seed, n_inscriptions=size, restarts=6, null_runs=19,
                           iters=spec["iters"], script=dict(spec.get("script", {})),
                           control=spec.get("control"), reference=dict(spec.get("reference", {})))
    r = run_experiment(cfg, run_dir)
    m, s = r["metrics"], r["solver"]
    out_json = json.loads((run_dir / "results" / "solver_output.json").read_text())
    truth = json.loads((run_dir / "evaluator" / "truth.json").read_text())
    signs = []
    for sign, mg in out_json["sign_margins"].items():
        if truth["sign_kind"].get(sign) != "phonetic":
            continue
        signs.append({"margin": mg["margin"], "margin_dev": out_json["sign_margins_dev"][sign]["margin"],
                      "occurrences": mg["occurrences"], "verdict": s["verdict"],
                      "correct": mg["value"] in truth["sign_values"][sign]})
    return {
        "script": script, "size": size, "seed": seed,
        "dev_tokens": sum(out_json["dev_sign_counts"].values()),
        "n_signs": r["data"]["n_signs"],
        "verdict": s["verdict"],
        "accuracy": m["best_hypothesis"]["type_accuracy"],
        "token_accuracy": m["best_hypothesis"].get("token_accuracy"),
        "freq_baseline": m["frequency_rank_baseline"]["type_accuracy"],
        "determined": m["margin_vs_accuracy"]["determined_signs"],
        "determined_accuracy": m["margin_vs_accuracy"]["determined_accuracy"],
        "underdetermined": m["margin_vs_accuracy"]["underdetermined_signs"],
        "p": s["null"]["p_value"],
        "p_decoy": s["decoys"]["p_value"],
        "vs_unknown": s["vs_unknown_language"].get("advantage_per_event"),
        "vs_unknown_ci": s["vs_unknown_language"].get("ci95"),
        "accuracy_exact": m["best_hypothesis_exact"]["type_accuracy"],
        "converged": s["restarts_converged"],
        "diagnosis": m["search_vs_model"].get("diagnosis"),
        "signs": signs,
    }


def _bin(x: float) -> str:
    for lo, hi in zip(MARGIN_BINS, MARGIN_BINS[1:]):
        if lo <= x < hi:
            return f"[{lo:g}, {hi:g})"
    return "inf"


def _f(x, nd=2):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def _med(xs):
    xs = [x for x in xs if x is not None and x == x]
    return statistics.median(xs) if xs else None


def summarise(rows: list[dict]) -> tuple[str, dict]:
    lines: list[str] = []
    calib: dict[str, dict] = {}
    for script in dict.fromkeys(r["script"] for r in rows):
        rs = [r for r in rows if r["script"] == script]
        lines += [f"### {script}", "",
                  "| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) "
                  "| freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) "
                  "| advantage over no-language model (median) |",
                  "|---|---|---|---|---|---|---|---|"]
        min_any = min_good = None
        for size in sorted({r["size"] for r in rs}):
            g = [r for r in rs if r["size"] == size]
            accs = [r["accuracy"] for r in g if r["accuracy"] == r["accuracy"]]
            v = [r["verdict"] for r in g]
            det_n = sum(r["determined"] for r in g)
            det_c = sum(round((r["determined_accuracy"] or 0) * r["determined"]) for r in g)
            rng_txt = f" ({_f(min(accs))}-{_f(max(accs))})" if accs else ""
            lines.append(
                f"| {size} | {int(statistics.median(r['dev_tokens'] for r in g))} | {_f(_med(accs))}{rng_txt} | "
                f"{_f(_med(r['token_accuracy'] for r in g))} | {_f(_med(r['freq_baseline'] for r in g))} | "
                f"{v.count('consistent')}/{v.count('partial')}/{v.count('inconclusive')} | "
                f"{_f(det_c / det_n) if det_n else 'n/a'} ({det_n} signs) | {_f(_med(r.get('vs_unknown') for r in g))} |")
            if min_any is None and all(x != "inconclusive" for x in v):
                min_any = size
            if min_good is None and accs and all(a >= 0.95 for a in accs):
                min_good = size
        if accs:
            lines += ["", f"Smallest size where every seed passed the evidence tests: {min_any or 'not reached'}. "
                          f"Smallest size where every seed reached at least 95% sign accuracy: {min_good or 'not reached'}.", ""]
        else:
            lines += ["", f"Positive verdicts: {sum(r['verdict'] != 'inconclusive' for r in rs)} of {len(rs)} runs.", ""]
        for field in ("margin", "margin_dev"):
            bins: dict[str, list[int]] = {}
            for r in rs:
                for sg in r["signs"]:
                    b = bins.setdefault(_bin(sg[field]), [0, 0])
                    b[0] += sg["correct"]
                    b[1] += 1
            calib.setdefault(script, {})[field] = {k: {"correct": c, "total": t, "accuracy": c / t}
                                                   for k, (c, t) in bins.items()}
    if any(c["margin"] for c in calib.values()):
        lines += ["### Margin calibration (all sizes and seeds pooled, all verdicts)", "",
                  "Sign accuracy per margin bin. *held-out* margins are measured on val (the default); "
                  "*fitted* margins on the dev data the key was fitted to.", "",
                  "| condition | margins on | " + " | ".join(f"{_bin(lo)} nats" for lo in MARGIN_BINS[:-1]) + " |",
                  "|---|---|" + "---|" * (len(MARGIN_BINS) - 1)]
        for script, cc in calib.items():
            if not cc["margin"]:
                continue
            for field, label in (("margin", "held-out"), ("margin_dev", "fitted")):
                c = cc[field]
                cells = [f"{_f(c[_bin(lo)]['accuracy'])} (n={c[_bin(lo)]['total']})" if _bin(lo) in c else "n/a"
                         for lo in MARGIN_BINS[:-1]]
                lines.append(f"| {script} | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n", calib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--grid", default="size", choices=list(GRIDS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sizes", type=int, nargs="*")
    ap.add_argument("--scripts", nargs="*", help="subset of the grid's conditions")
    a = ap.parse_args()
    grid = GRIDS[a.grid]
    conds = a.scripts or list(grid["conditions"])
    sizes = a.sizes or grid["sizes"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(c, n, 100 + k, a.out) for c in conds for n in sizes for k in range(a.seeds)]
    jobs.sort(key=lambda j: -grid["conditions"][j[0]]["iters"])  # longest first for better packing
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run_one, jobs))
    rows.sort(key=lambda r: (conds.index(r["script"]), r["size"], r["seed"]))
    (out / "rows.json").write_text(json.dumps(rows, indent=1, default=float))
    md, calib = summarise(rows)
    (out / "calibration.json").write_text(json.dumps(calib, indent=1))
    (out / "sweep.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
