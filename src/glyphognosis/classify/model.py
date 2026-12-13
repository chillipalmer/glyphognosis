"""A small classifier (numpy only) for script type.

Standardised features, then either linear class scores (0.5 and 0.6) or, from
0.7, an average over a few small one-hidden-layer networks, each trained on a
bootstrap resample. Averaging members that disagree on unfamiliar inputs
spreads probability where the training data say little, which kept the
stated probabilities honest on conditions not seen in training (see
docs/BENCHMARKS.md); a single model was overconfident there.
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
    members: list[dict[str, np.ndarray]] | None = None  # hidden-layer networks; None = linear model
    ood: dict[str, Any] | None = None  # familiarity check fitted on calibration corpora

    def _x(self, feats: list[dict[str, float]]) -> np.ndarray:
        X = np.array([[f[n] for n in self.feature_names] for f in feats], dtype=float)
        return (X - self.mean) / self.scale

    def predict_proba(self, feats: list[dict[str, float]]) -> np.ndarray:
        X = self._x(feats)
        if self.members:
            return np.mean([_softmax(_net(m, X) / self.temperature) for m in self.members], axis=0)
        return _softmax((X @ self.W + self.b) / self.temperature)

    def distance(self, feats: list[dict[str, float]]) -> np.ndarray:
        """Distance of each corpus from the training corpora (squared, in standardised feature space)."""
        X = self._x(feats) - np.array(self.ood["mean"])
        return np.einsum("ij,jk,ik->i", X, np.array(self.ood["precision"]), X)

    def familiar(self, feats: list[dict[str, float]]) -> np.ndarray:
        if not self.ood:
            return np.ones(len(feats), bool)
        return self.distance(feats) <= self.ood["threshold"]

    def fit_familiarity(self, feats: list[dict[str, float]], quantile: float = 0.995, shrink: float = 0.05) -> float:
        """Shrunk-covariance distance; the threshold is a fixed quantile on these (calibration) corpora."""
        X = self._x(feats)
        mu = X.mean(axis=0)
        C = np.cov(X - mu, rowvar=False)
        C = (1 - shrink) * C + shrink * np.eye(len(C)) * np.trace(C) / len(C)
        self.ood = {"mean": mu.tolist(), "precision": np.linalg.inv(C).tolist(), "quantile": quantile}
        self.ood["threshold"] = float(np.quantile(self.distance(feats), quantile))
        return self.ood["threshold"]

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
        if self.ood:
            out["familiar"] = bool(self.familiar([feat])[0])
            if not out["familiar"]:
                out["decision"] = "undetermined"
                out["reason"] = "this corpus is unlike every training corpus; its probabilities are not trusted"
        if out["decision"] == "undetermined":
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

    @classmethod
    def fit_ensemble(cls, feats: list[dict[str, float]], labels: list[str], members: int = 5, hidden: int = 48,
                     epochs: int = 300, lr: float = 3e-3, l2: float = 1e-4, seed: int = 0,
                     abstain_below: float = 0.8) -> "ScriptTypeModel":
        """Average of small tanh networks, each fitted by minibatch gradient steps with adaptive moment scaling on a bootstrap resample."""
        X = np.array([[f[n] for n in FEATURE_NAMES] for f in feats], dtype=float)
        mean, scale = X.mean(axis=0), X.std(axis=0)
        scale[scale == 0] = 1.0
        Xs = (X - mean) / scale
        y = np.array([CLASSES.index(l) for l in labels])
        nets = []
        for k in range(members):
            rng = np.random.default_rng(seed * 1000 + k)
            j = rng.integers(0, len(y), len(y))
            nets.append(_fit_net(Xs[j], y[j], len(CLASSES), hidden, epochs, lr, l2, rng))
        m = cls(CLASSES[:], FEATURE_NAMES[:], mean, scale, np.zeros((X.shape[1], len(CLASSES))),
                np.zeros(len(CLASSES)), abstain_below)
        m.members = nets
        return m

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
        d = {"classes": self.classes, "feature_names": self.feature_names, "mean": self.mean.tolist(),
             "scale": self.scale.tolist(), "W": self.W.tolist(), "b": self.b.tolist(),
             "abstain_below": self.abstain_below, "temperature": self.temperature, "meta": self.meta or {}}
        if self.ood:
            d["ood"] = self.ood
        if self.members:
            d["members"] = [{k: np.round(v, 6).tolist() for k, v in m.items()} for m in self.members]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScriptTypeModel":
        m = cls(d["classes"], d["feature_names"], np.array(d["mean"]), np.array(d["scale"]),
                np.array(d["W"]), np.array(d["b"]), d.get("abstain_below", 0.8), d.get("meta"),
                d.get("temperature", 1.0))
        m.ood = d.get("ood")
        if d.get("members"):
            m.members = [{k: np.array(v) for k, v in mm.items()} for mm in d["members"]]
        return m

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path | None = None) -> "ScriptTypeModel":
        if path is None:
            text = resources.files("glyphognosis.classify").joinpath("script_type_model.json").read_text()
        else:
            text = Path(path).read_text()
        return cls.from_dict(json.loads(text))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def _net(m: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    return np.tanh(X @ m["W1"] + m["b1"]) @ m["W2"] + m["b2"]


def _fit_net(X: np.ndarray, y: np.ndarray, n_classes: int, hidden: int, epochs: int, lr: float, l2: float,
             rng: np.random.Generator, batch: int = 256) -> dict[str, np.ndarray]:
    Y = np.eye(n_classes)[y]
    P = {"W1": rng.normal(0, 1 / np.sqrt(X.shape[1]), (X.shape[1], hidden)), "b1": np.zeros(hidden),
         "W2": rng.normal(0, 1 / np.sqrt(hidden), (hidden, n_classes)), "b2": np.zeros(n_classes)}
    m1 = {k: np.zeros_like(v) for k, v in P.items()}
    m2 = {k: np.zeros_like(v) for k, v in P.items()}
    t = 0
    for _ in range(epochs):
        idx = rng.permutation(len(y))
        for s in range(0, len(y), batch):
            j = idx[s:s + batch]
            H = np.tanh(X[j] @ P["W1"] + P["b1"])
            G = _softmax(H @ P["W2"] + P["b2"]) - Y[j]
            dH = (G @ P["W2"].T) * (1 - H ** 2)
            grads = {"W2": H.T @ G / len(j) + l2 * P["W2"], "b2": G.mean(axis=0),
                     "W1": X[j].T @ dH / len(j) + l2 * P["W1"], "b1": dH.mean(axis=0)}
            t += 1
            for k, g in grads.items():  # adaptive moment scaling
                m1[k] = 0.9 * m1[k] + 0.1 * g
                m2[k] = 0.999 * m2[k] + 0.001 * g * g
                P[k] -= lr * (m1[k] / (1 - 0.9 ** t)) / (np.sqrt(m2[k] / (1 - 0.999 ** t)) + 1e-8)
    return P
