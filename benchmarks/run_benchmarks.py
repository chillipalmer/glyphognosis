"""Reproduce the benchmark table in docs/BENCHMARKS.md.

    python benchmarks/run_benchmarks.py OUT_DIR [--workers 4] [--only name ...]

Every case is a fully blind synthetic experiment. Results are written under
OUT_DIR/<case>/ and summarised in OUT_DIR/summary.md and summary.json.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from glyphognosis.experiments.runner import ExperimentConfig, run_experiment

SEED = 3
CASES: dict[str, dict] = {
    "alphabetic": {},
    "alphabetic_homophony": {"script": {"p_homophone": 0.4}},
    "alphabetic_no_dividers": {"script": {"word_dividers": False}},
    "alphabetic_damaged": {"script": {"p_missing": 0.1, "p_transcription_error": 0.02}},
    "alphabetic_small_25": {"n_inscriptions": 25},
    "alphabetic_tiny_8": {"n_inscriptions": 8},
    "abjad": {"script": {"orthography": "abjad"}},
    "syllabic_cv": {"script": {"orthography": "syllabic_cv"}, "n_inscriptions": 800, "iters": 150000},
    "syllabic_cv_polyvalent": {"script": {"orthography": "syllabic_cv", "p_polyvalent": 0.15}, "n_inscriptions": 800,
                               "iters": 150000},
    "control_iid_powerlaw": {"control": "iid_powerlaw"},
    "control_chain_random": {"control": "chain_random"},
    "control_slots": {"control": "slots"},
}


def run_case(args: tuple[str, str]) -> dict:
    name, out = args
    cfg = ExperimentConfig(name=name, seed=SEED, restarts=6, null_runs=19, **CASES[name])
    r = run_experiment(cfg, Path(out) / name)
    m, s = r["metrics"], r["solver"]
    return {
        "case": name,
        "verdict": s["verdict"],
        "accuracy": m["best_hypothesis"]["type_accuracy"],
        "token_accuracy": m["best_hypothesis"].get("token_accuracy"),
        "freq_baseline": m["frequency_rank_baseline"]["type_accuracy"],
        "random_baseline": m["random_baseline"]["type_accuracy"],
        "signs": r["data"]["n_signs"],
        "determined": m["margin_vs_accuracy"]["determined_signs"],
        "determined_acc": m["margin_vs_accuracy"]["determined_accuracy"],
        "underdetermined": len(s["underdetermined_signs"]),
        "val_ll": s["scores"]["val_ll_per_event"],
        "null_mean": sum(s["null"]["val_ll_per_event"]) / max(1, len(s["null"]["val_ll_per_event"])),
        "p": s["null"]["p_value"],
        "p_decoy": s["decoys"]["p_value"],
        "converged": s["restarts_converged"],
        "diagnosis": m["search_vs_model"].get("diagnosis", "n/a"),
        "gap_nats": m["search_vs_model"].get("gap_total_nats"),
        "seconds": r["elapsed_seconds"],
    }


def fmt(x, nd=2):
    return "n/a" if x is None or x != x else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    names = a.only or list(CASES)
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run_case, [(n, a.out) for n in names]))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "summary.json").write_text(json.dumps(rows, indent=1, default=float))
    head = ("| case | verdict | sign acc | token acc | freq baseline | random | signs | determined (acc) "
            "| val ll/event | null mean | p null | p decoys | converged restarts | true-key gap (nats) |")
    lines = [head, "|" + "---|" * 14]
    for r in rows:
        lines.append(f"| {r['case']} | {r['verdict']} | {fmt(r['accuracy'])} | {fmt(r['token_accuracy'])} | "
                     f"{fmt(r['freq_baseline'])} | {fmt(r['random_baseline'])} | {r['signs']} | "
                     f"{r['determined']} ({fmt(r['determined_acc'])}) | {fmt(r['val_ll'])} | {fmt(r['null_mean'])} | "
                     f"{fmt(r['p'], 3)} | {fmt(r['p_decoy'], 3)} | {r['converged']}/6 | {fmt(r['gap_nats'], 1)} |")
    (Path(a.out) / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
