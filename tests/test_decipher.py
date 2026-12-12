import random

import numpy as np
import pytest

from glyphognosis.decipher.lm import NgramLM
from glyphognosis.decipher.substitution import CipherText, SubstitutionSolver, sign_margins
from glyphognosis.experiments.runner import ExperimentConfig, run_experiment


def test_lm_distributions_normalise():
    lm = NgramLM([list("abcab"), list("cabba"), list("bca")], order=3)
    assert np.allclose(np.exp(lm.logp2).sum(axis=1), 1.0)
    assert np.allclose(np.exp(lm.logp3).sum(axis=2), 1.0)


def test_score_matches_brute_force():
    rng = random.Random(0)
    texts = [[rng.choice("abcd") for _ in range(rng.randint(2, 9))] for _ in range(50)]
    lm = NgramLM(texts, order=3)
    plain = texts[:10]
    sub = {"a": "X", "b": "Y", "c": "Z", "d": "W"}
    cipher = CipherText(units=[[sub[u] for u in t] for t in plain])
    solver = SubstitutionSolver(lm, cipher.signs())
    key = solver.key_array({v: k for k, v in sub.items()})
    ll, n = lm.score_units(plain)
    nt = solver.table_for(cipher)
    assert solver.score(key, nt) == pytest.approx(ll)
    assert nt.events == n


def test_easy_alphabetic_benchmark_beats_baselines(tmp_path):
    rec = run_experiment(ExperimentConfig(seed=1, n_inscriptions=400, n_reference_texts=2000, restarts=4,
                                          iters=30000, null_runs=4), tmp_path)
    m = rec["metrics"]
    assert m["best_hypothesis"]["type_accuracy"] >= 0.9
    assert m["best_hypothesis"]["type_accuracy"] > m["frequency_rank_baseline"]["type_accuracy"]
    assert m["random_baseline"]["type_accuracy"] < 0.3
    # signs reported as determined should be right
    assert (m["margin_vs_accuracy"]["determined_accuracy"] or 0) >= 0.95
    # 4 null runs cannot reach alpha=0.05: verdict must not overclaim
    assert rec["solver"]["verdict"] == "inconclusive"
    assert "too few null runs" in rec["solver"]["verdict_reason"]


def test_experiment_is_reproducible(tmp_path):
    cfg = dict(seed=2, n_inscriptions=120, n_reference_texts=500, restarts=2, iters=3000, null_runs=1)
    a = run_experiment(ExperimentConfig(**cfg), tmp_path / "a")
    b = run_experiment(ExperimentConfig(**cfg), tmp_path / "b")
    for r in (a, b):
        r.pop("elapsed_seconds")
    assert a == b


def test_margins_flag_unseen_evidence():
    lm = NgramLM([list("abcabcabc"), list("cabcab")], order=2)
    cipher = CipherText(units=[list("XYZXYZ")])
    solver = SubstitutionSolver(lm, ["X", "Y", "Z", "Q"])  # Q never occurs in the cipher
    key = solver.key_array({"X": "a", "Y": "b", "Z": "c", "Q": "a"})
    m = sign_margins(solver, key, solver.table_for(cipher))
    assert m["Q"]["margin"] == pytest.approx(0.0) and m["Q"]["occurrences"] == 0
    assert m["X"]["margin"] > 0
