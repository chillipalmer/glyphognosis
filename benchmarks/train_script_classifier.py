"""Train and evaluate the script-type classifier on synthetic corpora.

    python benchmarks/train_script_classifier.py OUT_DIR [--train 4000] [--test 2000]

Writes the model to src/glyphognosis/classify/script_type_model.json (with
--install) and an evaluation report to OUT_DIR/script_type_eval.md. Training
languages use seeds 0..train-1; test languages use seeds from 1,000,000 up, so
no test language is seen in training.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from glyphognosis.classify.model import CLASSES, ScriptTypeModel
from glyphognosis.classify.training import random_sample

TEST_OFFSET = 1_000_000


def _chunk(args):
    lo, hi, ranges = args
    return [random_sample(s, ranges=ranges) for s in range(lo, hi)]


def build_parallel(lo: int, hi: int, workers: int, ranges: str = "train"):
    step = max(1, (hi - lo) // (workers * 8))
    chunks = [(a, min(a + step, hi), ranges) for a in range(lo, hi, step)]
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for part in ex.map(_chunk, chunks) for r in part]
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]


def evaluate(model: ScriptTypeModel, X, y, meta) -> str:
    P = model.predict_proba(X)
    pred = [CLASSES[i] for i in P.argmax(axis=1)]
    conf = P.max(axis=1)
    acc = np.mean([a == b for a, b in zip(pred, y)])
    keep = conf >= model.abstain_below
    acc_keep = np.mean([a == b for a, b, k in zip(pred, y, keep) if k]) if keep.any() else float("nan")
    lines = [f"Test corpora: {len(y)} (languages unseen in training).", "",
             f"- Accuracy, always answering: **{acc:.3f}**",
             f"- Abstains (top probability below {model.abstain_below}): {1 - keep.mean():.3f} of corpora",
             f"- Accuracy when it answers: **{acc_keep:.3f}**", "",
             "### Confusion (rows true, columns predicted, always answering)", "",
             "| true \\ predicted | " + " | ".join(CLASSES) + " | n |", "|---" * (len(CLASSES) + 2) + "|"]
    for c in CLASSES:
        row = Counter(p for p, t in zip(pred, y) if t == c)
        n = sum(row.values())
        lines.append(f"| {c} | " + " | ".join(f"{row[d] / n:.2f}" if n else "-" for d in CLASSES) + f" | {n} |")
    lines += ["", "### By corpus size (sign tokens)", "",
              "| tokens | n | accuracy | abstain | accuracy when answering |", "|---|---|---|---|---|"]
    toks = np.array([math.exp(f["log_tokens"]) for f in X])
    for lo, hi in ((0, 300), (300, 1000), (1000, 3000), (3000, 10**9)):
        m = (toks >= lo) & (toks < hi)
        if not m.any():
            continue
        a = np.mean([pred[i] == y[i] for i in np.where(m)[0]])
        ab = 1 - keep[m].mean()
        mk = m & keep
        ak = np.mean([pred[i] == y[i] for i in np.where(mk)[0]]) if mk.any() else float("nan")
        label = f"{lo}+" if hi == 10**9 else f"{lo}-{hi}"
        lines.append(f"| {label} | {m.sum()} | {a:.3f} | {ab:.3f} | {ak:.3f} |")
    lines += ["", "### Calibration of the top probability", "",
              "| stated probability | n | observed accuracy |", "|---|---|---|"]
    for lo, hi in ((0, 0.5), (0.5, 0.8), (0.8, 0.9), (0.9, 0.97), (0.97, 1.01)):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            lines.append(f"| {lo:.2f}-{min(hi, 1):.2f} | {m.sum()} | "
                         f"{np.mean([pred[i] == y[i] for i in np.where(m)[0]]):.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--install", action="store_true", help="write the model into the package")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Xtr, ytr, _ = build_parallel(0, a.train, a.workers)
    Xcal, ycal, _ = build_parallel(500_000, 500_000 + a.train // 4, a.workers)  # calibration languages
    Xte, yte, mte = build_parallel(TEST_OFFSET, TEST_OFFSET + a.test, a.workers)
    Xsh, ysh, msh = build_parallel(2 * TEST_OFFSET, 2 * TEST_OFFSET + a.test // 2, a.workers, ranges="shifted")
    model = ScriptTypeModel.fit(Xtr, ytr)
    temp = model.calibrate(Xcal, ycal)
    model.meta = {"train_corpora": a.train, "temperature": None, "train_seeds": [0, a.train - 1], "generator": "glyphognosis.synth",
                  "label_counts": dict(Counter(ytr))}
    report = (f"Temperature fitted on {len(ycal)} separate calibration corpora: {temp:.2f}\n\n"
              "## Test: new languages, same parameter ranges as training\n\n" + evaluate(model, Xte, yte, mte)
              + "\n## Test: new languages with shifted parameters (larger inventories, more closed syllables, "
                "longer words and texts)\n\n" + evaluate(model, Xsh, ysh, msh))
    (out / "script_type_eval.md").write_text(report)
    model.save(out / "script_type_model.json")
    if a.install:
        model.save(Path(__file__).resolve().parents[1] / "src/glyphognosis/classify/script_type_model.json")
    print(report)


if __name__ == "__main__":
    main()
