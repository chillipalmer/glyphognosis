"""Ground-truth evaluator.

This is the ONLY module that reads ground truth. Solvers must never import it;
``tests/test_isolation.py`` enforces that statically. Truth files live in the
experiment's ``evaluator/`` directory, which the runner never passes to a solver.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


class Evaluator:
    def __init__(self, truth_path: str | Path):
        data = json.loads(Path(truth_path).read_text(encoding="utf-8"))
        self.sign_values: dict[str, list[str]] = data["sign_values"]  # in blind IDs
        self.sign_kind: dict[str, str] = data["sign_kind"]
        # Regular sound correspondence cipher-language phoneme -> reference-language phoneme,
        # present when the solver was given a related language instead of the true one.
        self.correspondence: dict[str, str] | None = data.get("correspondence")
        # For sister languages (synth.relatives) one unit of the cipher can correspond to several
        # units of the reference, depending on the word: unit -> all its regular counterparts.
        self.unit_correspondence: dict[str, list[str]] | None = data.get("unit_correspondence")

    def corresponding(self, value: str) -> str:
        """A true unit value expressed in the reference language (phoneme by phoneme)."""
        if not self.correspondence:
            return value
        return "".join(self.correspondence.get(ch, ch) for ch in value)

    def counterparts(self, value: str) -> set[str]:
        """Every unit of the reference language that a true unit value regularly corresponds to.

        Empty if the unit occurs only in words the reference does not share: no reading of its
        sign through this reference is then right.
        """
        if self.unit_correspondence is not None:
            return set(self.unit_correspondence.get(value, ()))
        return {self.corresponding(value)}

    @property
    def related(self) -> bool:
        return self.correspondence is not None or self.unit_correspondence is not None

    def sign_accuracy(self, predicted: dict[str, list[str]], token_counts: Counter | None = None,
                      kinds: tuple[str, ...] = ("phonetic",), via_correspondence: bool = False) -> dict[str, Any]:
        """Share of signs whose predicted value is among the true values.

        With ``via_correspondence`` the true values are first mapped through the
        sound correspondence into the reference language, which is the best a
        solver using that reference language can do.

        Type-weighted over signs of the given kinds that appear in ``predicted``;
        token-weighted if ``token_counts`` (cipher sign frequencies) is given.
        """
        signs = [s for s in predicted if self.sign_kind.get(s) in kinds]
        tv = (lambda s: set().union(*(self.counterparts(v) for v in self.sign_values[s]))) if via_correspondence \
            else (lambda s: set(self.sign_values[s]))
        correct = {s: bool(set(predicted[s]) & tv(s)) for s in signs}
        out: dict[str, Any] = {
            "n_signs_evaluated": len(signs),
            "type_accuracy": float(np.mean(list(correct.values()))) if signs else float("nan"),
        }
        if token_counts is not None:
            tot = sum(token_counts[s] for s in signs)
            out["token_accuracy"] = (sum(token_counts[s] for s in signs if correct[s]) / tot) if tot else float("nan")
        out["n_excluded_non_phonetic"] = sum(1 for s in predicted if self.sign_kind.get(s) not in kinds)
        return out

    def relabel_invariant_accuracy(self, clusters: dict[str, str], token_counts: Counter) -> float:
        """Token accuracy after the best one-to-one matching of predicted labels to true values.

        For methods whose output labels are arbitrary (e.g. clustering signs into
        value classes without naming them). Uses an optimal assignment solver.
        """
        preds = sorted(set(clusters.values()))
        trues = sorted({self.sign_values[s][0] for s in clusters})
        pi = {p: i for i, p in enumerate(preds)}
        ti = {t: i for i, t in enumerate(trues)}
        m = np.zeros((len(preds), len(trues)))
        for s, p in clusters.items():
            m[pi[p], ti[self.sign_values[s][0]]] += token_counts.get(s, 0)
        r, c = linear_sum_assignment(-m)
        tot = m.sum()
        return float(m[r, c].sum() / tot) if tot else float("nan")


def write_truth(path: Path, sign_values: dict[str, list[str]], sign_kind: dict[str, str], extra: dict | None = None) -> None:
    payload = {"sign_values": sign_values, "sign_kind": sign_kind}
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
