"""Benchmark: can the solver choose the spelling convention itself?

    python benchmarks/orthography_inference.py OUT_DIR [--seeds 5] [--workers 4]

For each true convention (alphabetic, consonant-only, CV syllabary with codas
dropped or echoed) and each seed, a blind experiment is run with the
convention withheld (infer_orthography). The solver receives the candidate
language as phonemes and must pick the convention by held-out likelihood.
Results: OUT_DIR/summary.md and summary.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from glyphognosis.experiments.runner import ExperimentConfig, run_experiment

TRUTHS = {
    "alphabetic": {"orthography": "alphabetic"},
    "abjad": {"orthography": "abjad"},
    "syllabic_cv/drop": {"orthography": "syllabic_cv", "coda": "drop"},
    "syllabic_cv/echo": {"orthography": "syllabic_cv", "coda": "echo"},
    # none of the conventions tried: the right answer is "none"
    "logographic": {"orthography": "logographic"},
    "control/slots": None,
    "control/iid_powerlaw": None,
}


def run_case(args: tuple[str, int, str]) -> dict:
    truth, seed, out = args
    name = f"{truth.replace('/', '_')}_s{seed}"
    kw = ({"control": truth.split("/")[1]} if truth.startswith("control/") else {"script": dict(TRUTHS[truth])})
    cfg = ExperimentConfig(name=name, seed=seed, restarts=4, null_runs=19, decoy_runs=19,
                           infer_orthography=True, **kw)
    r = run_experiment(cfg, Path(out) / name)
    m, s = r["metrics"], r["solver"]
    inf = m["orthography_inference"]
    return {"truth": truth, "seed": seed, "chosen": inf["chosen"], "determined": inf["determined"],
            "decoy_screen": r["solver"]["orthography_inference"].get("decoy_screen"),
            "correct": inf["correct"], "verdict": s["verdict"],
            "type_accuracy": m["best_hypothesis"]["type_accuracy"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(t, 100 + s, str(out)) for t in TRUTHS
            for s in range(a.seeds if not t.startswith("control/") else max(1, a.seeds // 2) + 1)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run_case, jobs))
    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    lines = ["| true convention | runs | answered correctly | determined | determined and wrong | "
             "answers (all runs) | verdict consistent |", "|---|---|---|---|---|---|---|"]
    for t in TRUTHS:
        rs = [r for r in rows if r["truth"] == t]
        chosen = Counter(r["chosen"] for r in rs)
        lines.append(f"| {t} | {len(rs)} | {sum(r['correct'] for r in rs)} | {sum(r['determined'] for r in rs)} | "
                     f"{sum(r['determined'] and not r['correct'] for r in rs)} | "
                     f"{', '.join(f'{k} {v}' for k, v in chosen.most_common())} | "
                     f"{sum(r['verdict'] == 'consistent' for r in rs)} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
