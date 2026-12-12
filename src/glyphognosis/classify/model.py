"""A small multinomial logistic classifier (numpy only) for script type.

Transparent on purpose: standardised features, linear class scores, softmax.
Trained only on synthetic corpora. Its probabilities are checked for
calibration on held-out synthetic languages (see benchmarks/train_script_classifier.py);
on real corpora they are *synthetic-calibrated estimates*, not established
probabilities, and the classifier abstains below a confidence threshold.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from .features import FEATURE_NAMES

CLASSES = ["alphabetic", "abjad", "syllabic", "logosyllabic", "logographic", "non_linguistic"]


@dataclass
class ScriptTypeModel:
    classes: list[str]
    feature_names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    W: np.ndarray  # (features, classes)
    b: np.ndarray  # (classes,)
    abstain_below: float = 0.8
    meta: dict[str, Any] | None = None
    temperature: float = 1.0  # fitted on a separate calibration split

    def _x(self, feats: list[dict[str, float]]) -> np.ndarray:
        X = np.array([[f[n] for n in self.feature_names] for f in feats], dtype=float)
        return (X - self.mean) / self.scale

    def predict_proba(self, feats: list[dict[str, float]]) -> np.ndarray:
        z = (self._x(feats) @ self.W + self.b) / self.temperature
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    def classify(self, feat: dict[str, float]) -> dict[str, Any]:
        p = self.predict_proba([feat])[0]
        order = np.argsort(p)[::-1]
        best = self.classes[order[0]]
        out = {
            "probabilities": {self.classes[i]: float(p[i]) for i in order},
            "best": best,
            "decision": best if p[order[0]] >= self.abstain_below else "undetermined",
            "abstain_below": self.abstain_below,
            "note": "probabilities calibrated on synthetic scripts only; not established for real corpora",
        }
        if p[order[0]] < self.abstain_below:
            out["candidates"] = [self.classes[i] for i in order if p[i] >= 0.1]
        return out

    # ---- training -------------------------------------------------------
    @classmethod
    def fit(cls, feats: list[dict[str, float]], labels: list[str], l2: float = 1e-3, iters: int = 5000,
            lr: float = 0.5, abstain_below: float = 0.8) -> "ScriptTypeModel":
        X = np.array([[f[n] for n in FEATURE_NAMES] for f in feats], dtype=float)
        mean, scale = X.mean(axis=0), X.std(axis=0)
        scale[scale == 0] = 1.0
        Xs = (X - mean) / scale
        y = np.array([CLASSES.index(l) for l in labels])
        Y = np.eye(len(CLASSES))[y]
        W = np.zeros((X.shape[1], len(CLASSES)))
        b = np.zeros(len(CLASSES))
        n = len(y)
        for _ in range(iters):  # full-batch gradient descent; the problem is small and convex
            z = Xs @ W + b
            z -= z.max(axis=1, keepdims=True)
            P = np.exp(z)
            P /= P.sum(axis=1, keepdims=True)
            G = P - Y
            W -= lr * (Xs.T @ G / n + l2 * W)
            b -= lr * G.mean(axis=0)
        return cls(CLASSES[:], FEATURE_NAMES[:], mean, scale, W, b, abstain_below)

    def calibrate(self, feats: list[dict[str, float]], labels: list[str]) -> float:
        """Fit a single temperature on held-out data by minimising log loss."""
        y = np.array([self.classes.index(l) for l in labels])
        best = (float("inf"), 1.0)
        for t in np.exp(np.linspace(np.log(0.2), np.log(5), 200)):
            self.temperature = float(t)
            p = self.predict_proba(feats)[np.arange(len(y)), y]
            nll = float(-np.log(np.clip(p, 1e-12, 1)).mean())
            best = min(best, (nll, float(t)))
        self.temperature = best[1]
        return best[1]

    def to_dict(self) -> dict[str, Any]:
        return {"classes": self.classes, "feature_names": self.feature_names, "mean": self.mean.tolist(),
                "scale": self.scale.tolist(), "W": self.W.tolist(), "b": self.b.tolist(),
                "abstain_below": self.abstain_below, "temperature": self.temperature, "meta": self.meta or {}}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScriptTypeModel":
        return cls(d["classes"], d["feature_names"], np.array(d["mean"]), np.array(d["scale"]),
                   np.array(d["W"]), np.array(d["b"]), d.get("abstain_below", 0.8), d.get("meta"),
                   d.get("temperature", 1.0))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path | None = None) -> "ScriptTypeModel":
        if path is None:
            text = resources.files("glyphognosis.classify").joinpath("script_type_model.json").read_text()
        else:
            text = Path(path).read_text()
        return cls.from_dict(json.loads(text))
