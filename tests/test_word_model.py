"""The word model that reads rare signs (0.15)."""

import itertools
import random

import numpy as np
import pytest

from glyphognosis.decipher.lm import NgramLM
from glyphognosis.decipher.substitution import WORD_SIGN, SubstitutionSolver
from glyphognosis.decipher.word_model import KeySampler, WordModel, read_rare_signs

WORDS = ["pa", "tiko", "kami", "tipa", "mako", "kopati", "mi", "tamika"]


def spell(w):
    return [w[i:i + 2] for i in range(0, len(w), 2)]


def reference(n=400, seed=1):
    rng = random.Random(seed)
    return [[spell(w) for w in rng.choices(WORDS, [8, 7, 6, 5, 4, 3, 2, 1], k=rng.randint(1, 3))] for _ in range(n)]


def setup(dividers, order=3, word_signs=True, texts=60):
    ref = reference()
    units = [w for t in ref for w in t] if dividers else [[u for w in t for u in w] for t in ref]
    lm = NgramLM(units, order=order)
    if not dividers:
        lm.word_lm = NgramLM([w for t in ref for w in t], order=order, vocab=lm.units)
    model = WordModel(ref, lm.units, dividers, order=order)
    plain = reference(texts, seed=2)
    cipher = [w for t in plain for w in t] if dividers else [[u for w in t for u in w] for t in plain]
    signs = sorted({u.upper() for c in cipher for u in c})
    solver = SubstitutionSolver(lm, signs, word_signs=word_signs)
    return ref, model, solver, [[u.upper() for u in c] for c in cipher]


@pytest.mark.parametrize("dividers,order", [(True, 3), (False, 3), (False, 2), (True, 2)])
def test_one_row_and_many_rows_agree(dividers, order):
    _, model, _, _ = setup(dividers, order)
    rng = np.random.default_rng(0)
    for n in range(1, 9):
        X = rng.integers(0, model.U, (30, n))
        many = model.logprob(X)
        assert np.allclose(many, [model.logprob_one(tuple(int(x) for x in row)) for row in X])


@pytest.mark.parametrize("dividers", [True, False])
def test_probabilities_do_not_exceed_one(dividers):
    _, model, _, _ = setup(dividers)
    total = sum(np.exp(model.logprob(np.array(list(itertools.product(range(model.U), repeat=n))))).sum()
                for n in range(1, 5))
    assert 0.6 < total <= 1.0 + 1e-9


@pytest.mark.parametrize("dividers", [True, False])
def test_conditional_matches_the_whole_score(dividers):
    """The probabilities a sign's value is drawn from are those of the whole key, word-sign included."""
    _, model, solver, cipher = setup(dividers)
    s = KeySampler(solver, cipher, model)
    key = solver.random_key(random.Random(3))
    key[1] = solver.W
    values = [*range(model.U), solver.W]
    for i in range(solver.S):
        z = s.options(i, key)
        whole = []
        for u in values:
            k = key.copy()
            k[i] = u
            whole.append(s.total_ll(k) + s.log_prior(k))
        assert np.ptp(np.array(whole) - z) < 1e-8


def test_pair_score_matches_the_whole_score():
    _, model, solver, cipher = setup(False)
    s = KeySampler(solver, cipher, model)
    key = solver.random_key(random.Random(4))
    key[0] = solver.W
    whole = lambda k: s.total_ll(k) + s.log_prior(k)
    for i, j in [(0, 1), (2, 3)]:
        k = key.copy()
        k[i], k[j] = k[j], k[i]
        texts = set(s.of_sign[i]) | set(s.of_sign[j])
        assert np.isclose(s._pair_score(k, texts) - s._pair_score(key, texts), whole(k) - whole(key))


@pytest.mark.parametrize("dividers", [True, False])
def test_a_sign_seen_once_is_read_from_its_word(dividers):
    """An interchangeable sign seen once in a long word gets the word's unit, though another sign has it."""
    _, model, solver, cipher = setup(dividers)
    cipher = [list(c) for c in cipher] + [["KO", "ONCE", "TI"]]
    solver = SubstitutionSolver(solver.lm, sorted({x for c in cipher for x in c}), word_signs=True)
    true = {s: s.lower() for s in solver.signs if s != "ONCE"}
    start = solver.key_array({**true, "ONCE": "mi"})
    r = read_rare_signs(solver, [start], cipher, model, chains=2, sweeps=40, burn_in=15)
    kd = solver.key_dict(r.key)
    assert kd["ONCE"] == "pa"
    assert all(kd[s] == u for s, u in true.items())
    assert r.probability[solver.sign_index["PA"]] > 0.99


def test_a_sign_alone_stays_open():
    """A sign seen once, alone, fits two units about equally well: the probability says so."""
    _, model, solver, cipher = setup(True, word_signs=False)
    cipher = cipher + [["ONCE"]]
    solver = SubstitutionSolver(solver.lm, sorted({x for c in cipher for x in c}), word_signs=False)
    start = solver.key_array({s: (s.lower() if s != "ONCE" else "ta") for s in solver.signs})
    r = read_rare_signs(solver, [start], cipher, model, chains=2, sweeps=40, burn_in=15)
    assert r.probability[solver.sign_index["ONCE"]] < 0.95


def test_gaps_split_texts_and_same_seed_same_result():
    _, model, solver, cipher = setup(False)
    cipher = cipher + [["PA", None, "TI", "KO"]]
    s = KeySampler(solver, cipher, model)
    assert all(None not in p for p, _ in s.texts)
    start = solver.key_array({x: x.lower() for x in solver.signs})
    a, b = (read_rare_signs(solver, [start], cipher, model, seed=5, chains=2, sweeps=20, burn_in=8) for _ in range(2))
    assert np.array_equal(a.key, b.key) and np.array_equal(a.probability, b.probability)
    assert WORD_SIGN not in solver.key_dict(a.key).values()


def test_run_claims_rare_signs_only_under_a_consistent_verdict(tmp_path):
    """The verdict rests on the searched key; the final values and claims come from the word model."""
    import json

    from glyphognosis.experiments.runner import ExperimentConfig, run_experiment

    def go(name, **kw):
        cfg = ExperimentConfig(name=name, seed=11, n_inscriptions=60, n_reference_texts=800, restarts=2, iters=6000,
                               language={"n_consonants": 8, "n_vowels": 3, "n_stems": 150},
                               script={"orthography": "alphabetic"}, decoy_runs=19, **kw)
        run_experiment(cfg, tmp_path / name)
        return json.loads((tmp_path / name / "results" / "solver_output.json").read_text())

    new, old, few = go("new", null_runs=19), go("old", null_runs=19, rare_signs=False), go("few", null_runs=1)
    assert new["verdict"] == old["verdict"] == "consistent"
    assert new["search_key"] == {s: v[0] for s, v in old["hypotheses"][0]["sign_values"].items()}
    assert new["null"] == old["null"] and new["decoys"] == old["decoys"] and new["scores"] == old["scores"]
    for s in set(new["sign_probability"]) - set(new["underdetermined_signs"]):
        assert new["sign_probability"][s] >= 0.9
    assert few["verdict"] == "inconclusive" and set(few["underdetermined_signs"]) == set(few["search_key"])
