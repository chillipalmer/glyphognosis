"""Minimum-evidence sweeps: how much text does each script type need?

    python benchmarks/sweep.py OUT_DIR [--workers 4] [--seeds 3] [--sizes 10 20 40 ...] [--scripts ...]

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

SCRIPTS: dict[str, dict] = {
    "alphabetic": {"script": {}, "iters": 30000},
    "alphabetic_no_dividers": {"script": {"word_dividers": False}, "iters": 30000},
    "abjad": {"script": {"orthography": "abjad"}, "iters": 30000},
    "syllabic_cv": {"script": {"orthography": "syllabic_cv"}, "iters": 150000},
}
SIZES = [10, 20, 40, 80, 160, 320]
MARGIN_BINS = [0.0, 1.0, 3.0, 10.0, 30.0, float("inf")]


def run_one(args: tuple[str, int, int, str]) -> dict:
    script, size, seed, out = args
    spec = SCRIPTS[script]
    name = f"{script}_n{size}_s{seed}"
    run_dir = Path(out) / "runs" / name
    cfg = ExperimentConfig(name=name, seed=seed, n_inscriptions=size, restarts=6, null_runs=19,
                           iters=spec["iters"], script=dict(spec["script"]))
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
    return "n/a" if x is None else f"{x:.{nd}f}"


def summarise(rows: list[dict]) -> tuple[str, dict]:
    lines: list[str] = []
    calib: dict[str, dict] = {}
    for script in dict.fromkeys(r["script"] for r in rows):
        rs = [r for r in rows if r["script"] == script]
        lines += [f"### {script}", "",
                  "| inscriptions | dev tokens (median) | sign acc (median, min-max) | token acc (median) "
                  "| freq baseline (median) | verdicts (C/P/I) | determined-sign acc (pooled) |",
                  "|---|---|---|---|---|---|---|"]
        min_any = min_good = None
        for size in sorted({r["size"] for r in rs}):
            g = [r for r in rs if r["size"] == size]
            accs = [r["accuracy"] for r in g]
            v = [r["verdict"] for r in g]
            det_n = sum(r["determined"] for r in g)
            det_c = sum(round((r["determined_accuracy"] or 0) * r["determined"]) for r in g)
            lines.append(
                f"| {size} | {int(statistics.median(r['dev_tokens'] for r in g))} | {_f(statistics.median(accs))} "
                f"({_f(min(accs))}-{_f(max(accs))}) | {_f(statistics.median(r['token_accuracy'] for r in g))} | "
                f"{_f(statistics.median(r['freq_baseline'] for r in g))} | "
                f"{v.count('consistent')}/{v.count('partial')}/{v.count('inconclusive')} | "
                f"{_f(det_c / det_n) if det_n else 'n/a'} ({det_n} signs) |")
            if min_any is None and all(x != "inconclusive" for x in v):
                min_any = size
            if min_good is None and all(a >= 0.95 for a in accs):
                min_good = size
        lines += ["", f"Smallest size where every seed beat the null: {min_any or 'not reached'}. "
                      f"Smallest size where every seed reached at least 95% sign accuracy: {min_good or 'not reached'}.", ""]
        for field in ("margin", "margin_dev"):
            bins: dict[str, list[int]] = {}
            for r in rs:
                for s in r["signs"]:
                    b = bins.setdefault(_bin(s[field]), [0, 0])
                    b[0] += s["correct"]
                    b[1] += 1
            calib.setdefault(script, {})[field] = {k: {"correct": c, "total": t, "accuracy": c / t}
                                                   for k, (c, t) in bins.items()}
    lines += ["### Margin calibration (all sizes and seeds pooled, all verdicts)", "",
              "Sign accuracy per margin bin. *held-out* margins are measured on val (the default); "
              "*fitted* margins on the dev data the key was fitted to.", "",
              "| script | margins on | " + " | ".join(f"{_bin(lo)} nats" for lo in MARGIN_BINS[:-1]) + " |",
              "|---|---|" + "---|" * (len(MARGIN_BINS) - 1)]
    for script, cc in calib.items():
        for field, label in (("margin", "held-out"), ("margin_dev", "fitted")):
            c = cc[field]
            cells = []
            for lo in MARGIN_BINS[:-1]:
                k = _bin(lo)
                cells.append(f"{_f(c[k]['accuracy'])} (n={c[k]['total']})" if k in c else "n/a")
            lines.append(f"| {script} | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n", calib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sizes", type=int, nargs="*", default=SIZES)
    ap.add_argument("--scripts", nargs="*", default=list(SCRIPTS))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, n, 100 + k, a.out) for s in a.scripts for n in a.sizes for k in range(a.seeds)]
    # longest jobs first for better packing
    jobs.sort(key=lambda j: -(SCRIPTS[j[0]]["iters"] * 1))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run_one, jobs))
    rows.sort(key=lambda r: (list(SCRIPTS).index(r["script"]), r["size"], r["seed"]))
    (out / "rows.json").write_text(json.dumps(rows, indent=1, default=float))
    md, calib = summarise(rows)
    (out / "calibration.json").write_text(json.dumps(calib, indent=1))
    (out / "sweep.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
