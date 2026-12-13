"""Train and evaluate the script-type classifier on synthetic corpora.

    python benchmarks/train_script_classifier.py OUT_DIR [--train 12000] [--test 1000] [--compare MODEL.json]

Writes the model to src/glyphognosis/classify/script_type_model.json (with
--install) and an evaluation report to OUT_DIR/script_type_eval.md. Training
languages use seeds 0..train-1; calibration and test languages use disjoint
seed ranges from 500,000 up, so no test language is seen in training. A model
file given with --compare (for example the previous release's) is evaluated
alongside on the same corpora.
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


def build_parallel(lo: int, hi: int, workers: int, ranges: str = "robust2"):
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
    keep = (conf >= model.abstain_below) & model.familiar(X)
    acc_keep = np.mean([a == b for a, b, k in zip(pred, y, keep) if k]) if keep.any() else float("nan")
    lines = [f"Test corpora: {len(y)} (languages unseen in training).", "",
             f"- Accuracy, always answering: **{acc:.3f}**",
             f"- Declines (top probability below {model.abstain_below}, or unlike every training corpus): "
             f"{1 - keep.mean():.3f} of corpora",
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
    ("robust", "new languages, training ranges (wide settings plus damage, copying errors, stock phrases, "
               "short texts)"),
    ("wide", "new languages, the 0.6.0 training ranges"),
    ("shifted", "new languages, the 0.5.0 shifted test ranges"),
    ("novel", "new languages, the 0.6.0 stress set (formulaic texts, copying errors, heavy loss, steep "
              "word-frequency curves, one- to three-word texts); its conditions are inside the 0.7.0 "
              "training ranges, so it is no longer a test of the unseen"),
    ("unseen", "the first 0.7.0 stress set: heavy homophony, signs with two values, number tallies, reversed "
               "reading order. A first model failed it; these conditions are now in training, so this is a "
               "development set, not a clean test"),
    ("unseen2", "new languages with conditions never varied in training: vowel-heavy syllables, many word "
                "classes, rich inflection, 5 to 6 interchangeable signs per sound, near-total word-sign use "
                "in mixed scripts. Defined before the final model was trained; evaluated once"),
]


def _summary_row(name: str, label: str, mod: ScriptTypeModel, X, y) -> dict:
    P = mod.predict_proba(X)
    pred = [CLASSES[j] for j in P.argmax(axis=1)]
    conf = P.max(axis=1)
    keep = (conf >= mod.abstain_below) & mod.familiar(X)
    yy = np.array(y)
    ok = np.array(pred) == yy
    bins = [(0, .5), (.5, .8), (.8, .9), (.9, .97), (.97, 1.01)]
    ece = sum(abs(ok[m].mean() - conf[m].mean()) * m.mean() for lo, hi in bins
              for m in [(conf >= lo) & (conf < hi)] if m.any())
    lg = yy == "logographic"
    return {"test": name, "model": label, "n": len(y), "accuracy": float(ok.mean()),
            "declines": float(1 - keep.mean()),
            "accuracy_when_answering": float(ok[keep].mean()) if keep.any() else None,
            "calibration_error": float(ece),
            "flagged_unfamiliar": float(1 - mod.familiar(X).mean()),
            "logographic_accuracy": float(ok[lg].mean()) if lg.any() else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=12000)
    ap.add_argument("--test", type=int, default=1000, help="corpora per test set")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--compare", help="an earlier model file to evaluate alongside")
    ap.add_argument("--install", action="store_true", help="write the model into the package")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Xtr, ytr, _ = build_parallel(0, a.train, a.workers, ranges="robust2")
    Xcal, ycal, _ = build_parallel(500_000, 500_000 + a.train // 4, a.workers, ranges="robust2")
    model = ScriptTypeModel.fit_ensemble(Xtr, ytr, members=a.members)
    temp = model.calibrate(Xcal, ycal)
    model.fit_familiarity(Xcal)
    model.meta = {"train_corpora": a.train, "temperature": temp, "train_seeds": [0, a.train - 1],
                  "ranges": "robust2", "kind": f"average of {a.members} bootstrap networks",
                  "generator": "glyphognosis.synth", "label_counts": dict(Counter(ytr))}
    others = [("0.7.0", model)]
    if a.compare:
        others.append(("earlier", ScriptTypeModel.load(a.compare)))
    report = [f"Training: {a.train} corpora, robust2 ranges, {a.members} bootstrap networks. Temperature fitted "
              f"on {len(ycal)} separate calibration corpora: {temp:.2f}", ""]
    summary = []
    for i, (name, desc) in enumerate(TEST_SETS):
        lo = (5 + i) * TEST_OFFSET + 50_000  # fresh seeds, disjoint from earlier releases' test sets
        X, y, m = build_parallel(lo, lo + a.test, a.workers, ranges=name)
        report += [f"## Test: {desc}", "", evaluate(model, X, y, m)]
        summary += [_summary_row(name, label, mod, X, y) for label, mod in others]
    lines = ["| test set | model | corpora | accuracy | declines | flagged unfamiliar | accuracy when answering | "
             "calibration error | logographic accuracy |", "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['test']} | {r['model']} | {r['n']} | {r['accuracy']:.3f} | {r['declines']:.3f} | "
              f"{r['flagged_unfamiliar']:.3f} | {r['accuracy_when_answering']:.3f} | {r['calibration_error']:.3f} | "
              f"{r['logographic_accuracy']:.2f} |" for r in summary]
    text = "\n".join(["## Summary", ""] + lines + [""] + report)
    (out / "script_type_eval.md").write_text(text)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    model.save(out / "script_type_model.json")
    if a.install:
        model.save(Path(__file__).resolve().parents[1] / "src/glyphognosis/classify/script_type_model.json")
    print(text)


if __name__ == "__main__":
    main()
