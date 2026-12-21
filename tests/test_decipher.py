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
    # 4 null runs cannot reach alpha=0.05: verdict must not overclaim
    assert rec["solver"]["verdict"] == "inconclusive"
    assert "too few null runs" in rec["solver"]["verdict_reason"]
    # and no sign-level claim survives an inconclusive verdict
    assert m["margin_vs_accuracy"]["determined_signs"] == 0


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


def test_many_to_one_key_does_not_collapse(tmp_path):
    """Regression: without the channel term this language (skewed towards 'bu' strings)
    was decoded by mapping every sign to 'b' or 'u', which outscored the true key."""
    rec = run_experiment(ExperimentConfig(seed=100, n_inscriptions=320, n_reference_texts=3000, restarts=3,
                                          iters=20000, null_runs=1), tmp_path)
    m = rec["metrics"]
    assert m["best_hypothesis"]["type_accuracy"] >= 0.9
    assert m["search_vs_model"]["gap_total_nats"] >= -1e-6


def test_channel_term_penalises_collapse():
    lm = NgramLM([list("abab"), list("baba"), list("abba")], order=2)
    cipher = CipherText(units=[list("XYZW"), list("YXWZ")])
    solver = SubstitutionSolver(lm, cipher.signs())
    nt = solver.table_for(cipher)
    one_to_one = solver.key_array({"X": "a", "Y": "b", "Z": "a", "W": "b"})
    assert solver.channel_ll(one_to_one, nt) == pytest.approx(8 * np.log(0.5))  # 8 tokens, each unit written with 2 equally used signs


def test_unrelated_language_is_not_accepted(tmp_path):
    """Regression: an unrelated reference language passed the surrogate null and was
    reported as consistent. The no-language comparison must reject it."""
    rec = run_experiment(ExperimentConfig(seed=3, n_inscriptions=160, restarts=3, iters=15000, null_runs=19,
                                          reference={"unrelated": True}), tmp_path)
    assert rec["solver"]["verdict"] == "inconclusive"
    assert rec["solver"]["decoys"]["p_value"] > 0.05
    assert rec["solver"]["vs_unknown_language"]["ci95"][1] < 0


def test_decoy_reference_keeps_shape_not_words():
    from glyphognosis.experiments.solver_phase import decoy_reference

    rng = random.Random(0)
    lex = ["".join(rng.choice("ptkaiu") for _ in range(rng.randint(2, 6))) for _ in range(60)]
    ref = [[list(rng.choice(lex)) for _ in range(rng.randint(2, 6))] for _ in range(300)]
    dec = decoy_reference(ref, seed=1)
    assert [len(t) for t in dec] == [len(t) for t in ref]  # same texts, same number of words
    real_types = {tuple(w) for t in ref for w in t}
    dec_types = {tuple(w) for t in dec for w in t}
    assert len(dec_types & real_types) < 0.3 * len(real_types)  # vocabulary mostly replaced
    # consistent replacement: word-frequency profile is preserved
    from collections import Counter
    assert sorted(Counter(tuple(w) for t in ref for w in t).values()) == \
        sorted(Counter(tuple(w) for t in dec for w in t).values())
    assert decoy_reference(ref, seed=1) == dec


def test_close_relative_accepted_unrelated_rejected(tmp_path):
    base = dict(seed=3, n_inscriptions=160, restarts=3, iters=15000, null_runs=19, decoy_runs=19)
    rel = run_experiment(ExperimentConfig(**base, reference={"divergence": 0.15}), tmp_path / "rel")
    assert rel["solver"]["verdict"] in ("consistent", "partial")
    assert rel["metrics"]["best_hypothesis"]["type_accuracy"] >= 0.9


def test_spelling_convention_inferred_when_withheld(tmp_path):
    # Tests the choice among named conventions; the family search on top is tested in
    # test_spelling_family.py and on the frozen sets.
    # The convention is withheld; the solver gets phonemes and must pick it by held-out fit.
    rec = run_experiment(ExperimentConfig(seed=1, n_inscriptions=400, n_reference_texts=2000, restarts=2,
                                          iters=20000, null_runs=4, decoy_runs=4, infer_orthography=True,
                                          spelling_search=False, script={"orthography": "abjad"}), tmp_path)
    inf = rec["metrics"]["orthography_inference"]
    assert inf["true"] == "abjad" and inf["chosen"] == "abjad" and inf["determined"]
    assert not (tmp_path / "solver_input" / "reference_text.json").exists()
    assert (tmp_path / "evaluator" / "reference_text.json").exists()


def test_none_of_these_spellings_for_non_language(tmp_path):
    # A non-linguistic control fits no spelling: every convention must fail the screen, cheaply.
    rec = run_experiment(ExperimentConfig(seed=2, n_inscriptions=200, n_reference_texts=1000, restarts=2,
                                          iters=8000, null_runs=19, decoy_runs=19, infer_orthography=True,
                                          spelling_search=False, control="slots"), tmp_path)
    inf = rec["solver"]["orthography_inference"]
    assert inf["none_of_these"] and inf["chosen_hypothesis"] == "none"
    assert all(not v["passed"] for v in inf["decoy_screen"].values())
    assert rec["solver"]["verdict"] == "inconclusive"
    assert rec["metrics"]["orthography_inference"]["correct"]
    assert rec["metrics"]["margin_vs_accuracy"]["determined_signs"] == 0


def test_reading_test_credits_right_key_and_not_random_key():
    from glyphognosis.experiments.solver_phase import reading_adds_information
    from glyphognosis.synth.language import LanguageConfig, SyntheticLanguage
    lang = SyntheticLanguage(LanguageConfig(seed=3))
    words = lambda stream, n: [list(w.phonemes) for t in lang.sample_corpus(n, stream) for w in t]
    lm = NgramLM(words("ref", 1500), order=3)
    sub = {u: f"S{i:02d}" for i, u in enumerate(lm.units) if not u.startswith("<")}
    enc = lambda ws: CipherText(units=[[sub[u] for u in w] for w in ws])
    dev, val = enc(words("dev", 300)), enc(words("val", 300))
    solver = SubstitutionSolver(lm, sorted(set(s for u in dev.units + val.units for s in u)))
    solver.fit_counts = solver.table_for(dev).sign_counts
    right = solver.key_array({s: u for u, s in sub.items() if s in solver.sign_index})
    r = reading_adds_information(solver, right, dev, val, order=3)
    assert r["ci95"][0] > 0
    wrong = right.copy()
    np.random.default_rng(0).shuffle(wrong[: solver.S])
    w = reading_adds_information(solver, wrong, dev, val, order=3)
    assert w["ci95"][0] <= 0 < r["gain_per_event"]


def test_null_and_decoy_tests_compare_equal_search():
    """Since 0.13 the cipher's score in the null and decoy tests is the best of the first
    comparison_restarts restarts, the search every comparison fit gets; splitting the
    restarts into two batches does not change the fit itself."""
    from collections import Counter

    from glyphognosis.experiments.solver_phase import comparison_restarts, fit_and_score, observed_score

    rng = random.Random(3)
    texts = [[rng.choice("abcdefg") for _ in range(rng.randint(2, 8))] for _ in range(300)]
    lm = NgramLM(texts, order=3)
    sub = dict(zip("abcdefg", "PQRSTUV"))
    dev = CipherText(units=[[sub[u] for u in t] for t in texts[:40]])
    val = CipherText(units=[[sub[u] for u in t] for t in texts[40:60]])
    freq = Counter(u for t in texts for u in t)
    params = dict(restarts=4, iters=2000, t_start=30.0, t_end=0.1, max_restarts=4, moves="heat_bath")
    res = fit_and_score(dev, val, lm, freq, params, seed=5)
    assert comparison_restarts(params) == 2 and len(res["results"]) == 4
    assert res["scores"]["val_ll_per_event_matched"] <= res["scores"]["val_ll_per_event"] + 0.5
    assert observed_score(res, dict(params, matched_search=True)) == res["scores"]["val_ll_per_event_matched"]
    assert observed_score(res, params) == res["scores"]["val_ll_per_event"]
    # the same restarts in one batch give the same keys
    s = SubstitutionSolver(lm, dev.signs(), seed=5, moves="heat_bath")
    whole = s.solve(dev, restarts=4, iters=2000, unit_freq=freq)
    assert sorted(sc for _, sc in whole) == pytest.approx(sorted(sc for _, sc in res["results"]))
