"""Train and evaluate the script-type classifier on synthetic corpora.

    python benchmarks/train_script_classifier.py OUT_DIR [--train 4000] [--test 2000]

Writes the model to src/glyphognosis/classify/script_type_model.json (with
--install) and an evaluation report to OUT_DIR/script_type_eval.md. Training
languages use seeds 0..train-1; calibration and test languages use disjoint
seed ranges from 500,000 up, so no test language is seen in training. A model
trained on the narrow 0.5.0 ranges is evaluated alongside for comparison.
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


def build_parallel(lo: int, hi: int, workers: int, ranges: str = "wide"):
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


TEST_SETS = [
    ("wide", "new languages, training ranges"),
    ("narrow", "new languages, the 0.5.0 training ranges"),
    ("shifted", "new languages, the 0.5.0 shifted test ranges (now inside the training ranges)"),
    ("novel", "new languages with settings never varied in training: formulaic texts, transcription "
              "errors, heavy damage, steep word-frequency curves, very short texts"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=8000)
    ap.add_argument("--test", type=int, default=1000, help="corpora per test set")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--install", action="store_true", help="write the model into the package")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Xtr, ytr, _ = build_parallel(0, a.train, a.workers, ranges="wide")
    Xcal, ycal, _ = build_parallel(500_000, 500_000 + a.train // 4, a.workers, ranges="wide")  # calibration languages
    model = ScriptTypeModel.fit(Xtr, ytr)
    temp = model.calibrate(Xcal, ycal)
    model.meta = {"train_corpora": a.train, "temperature": temp, "train_seeds": [0, a.train - 1],
                  "ranges": "wide", "generator": "glyphognosis.synth", "label_counts": dict(Counter(ytr))}
    # For comparison: the same features trained on the narrow 0.5.0 ranges only.
    Xn, yn, _ = build_parallel(3 * TEST_OFFSET, 3 * TEST_OFFSET + a.train // 2, a.workers, ranges="narrow")
    narrow = ScriptTypeModel.fit(Xn, yn)
    narrow.calibrate(*build_parallel(4 * TEST_OFFSET, 4 * TEST_OFFSET + a.train // 8, a.workers, ranges="narrow")[:2])
    report = [f"Training: {a.train} corpora, wide ranges. Temperature fitted on {len(ycal)} separate "
              f"calibration corpora: {temp:.2f}", ""]
    summary = []
    for i, (name, desc) in enumerate(TEST_SETS):
        lo = (5 + i) * TEST_OFFSET
        X, y, m = build_parallel(lo, lo + a.test, a.workers, ranges=name)
        report += [f"## Test: {desc}", "", evaluate(model, X, y, m)]
        for label, mod in (("wide-trained", model), ("narrow-trained", narrow)):
            P = mod.predict_proba(X)
            pred = [CLASSES[j] for j in P.argmax(axis=1)]
            keep = P.max(axis=1) >= mod.abstain_below
            summary.append({"test": name, "model": label, "n": len(y),
                            "accuracy": float(np.mean([p == t for p, t in zip(pred, y)])),
                            "declines": float(1 - keep.mean()),
                            "accuracy_when_answering": float(np.mean([p == t for p, t, k in zip(pred, y, keep) if k]))
                            if keep.any() else None})
    lines = ["| test set | model | corpora | accuracy | declines | accuracy when answering |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['test']} | {r['model']} | {r['n']} | {r['accuracy']:.3f} | {r['declines']:.3f} | "
              f"{r['accuracy_when_answering']:.3f} |" for r in summary]
    text = "\n".join(["## Summary", ""] + lines + [""] + report)
    (out / "script_type_eval.md").write_text(text)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    model.save(out / "script_type_model.json")
    if a.install:
        model.save(Path(__file__).resolve().parents[1] / "src/glyphognosis/classify/script_type_model.json")
    print(text)


if __name__ == "__main__":
    main()
