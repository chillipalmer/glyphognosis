"""The reading test for related languages (0.18): do the reference's words occur in held-out text?"""

import json
import math
import random
from collections import Counter
from itertools import combinations

import numpy as np
import pytest

from glyphognosis.decipher.lm import NgramLM
from glyphognosis.decipher.shared_words import SharedWords, _Lexicon, _stretches, _text_probability, shared_words
from glyphognosis.decipher.substitution import SubstitutionSolver
from glyphognosis.decipher.word_model import WordModel

LETTERS, VOWELS = "ptkmsl", "aiu"
PARAMS = {"lm_order": 3, "iters": 6000, "t_start": 30.0, "t_end": 0.5}


def lexicon(seed, n=120):
    rng = random.Random(seed)
    words = {tuple(rng.choice(LETTERS) + rng.choice(VOWELS) for _ in range(rng.randint(2, 4))) for _ in range(n)}
    return sorted(words, key=lambda w: random.Random("".join(w)).random())


def texts_of(words, n, seed):
    rng = random.Random(seed)
    weights = [1 / (r + 2) for r in range(len(words))]
    return [[list(w) for w in rng.choices(words, weights, k=rng.randint(1, 3))] for _ in range(n)]


def case(words, dividers, n=150):
    """A cipher written with ``words``, and a reference with the words of lexicon 0."""
    ref = texts_of(lexicon(0), 1500, 1)
    joined = lambda texts: [w for t in texts for w in t] if dividers else [[u for w in t for u in w] for t in texts]
    lm = NgramLM(joined(ref), order=3)
    if not dividers:
        lm.word_lm = NgramLM([w for t in ref for w in t], order=3, vocab=lm.units)
    cipher = [[u.upper() for u in c] for c in joined(texts_of(words, n, 2))]
    solver = SubstitutionSolver(lm, sorted({u for c in cipher for u in c}), word_signs=True, moves="heat_bath",
                                run_moves=True)
    return solver, cipher, ref, dict(PARAMS, use_dividers=dividers)


@pytest.mark.parametrize("dividers,replaced,n", [(True, 3, 150), (False, 6, 300)])
def test_a_relative_with_some_words_replaced_is_recognised(dividers, replaced, n):
    old, new = lexicon(0), lexicon(1)  # one word in ``replaced`` is another one, the most frequent word included
    words = [w if i % replaced else new[i % len(new)] for i, w in enumerate(old)]
    r = shared_words(*case(words, dividers, n), vowels=VOWELS)
    assert r.applicable and r.nats > math.log(100)
    assert len(r.by_fold) == 4


@pytest.mark.parametrize("dividers", [True, False])
def test_words_that_only_sound_alike_are_not_enough(dividers):
    known = set(lexicon(0))
    words = [w for w in lexicon(1, 160) if w not in known]
    assert shared_words(*case(words, dividers), vowels=VOWELS).nats < math.log(100)


def test_result_is_reproducible_and_small_corpora_are_not_tested():
    args = case(lexicon(0), True, n=60)
    assert shared_words(*args, seed=5, vowels=VOWELS) == shared_words(*args, seed=5, vowels=VOWELS)
    few = shared_words(args[0], args[1][:10], *args[2:], vowels=VOWELS)
    assert not few.applicable and few.nats == 0.0


def test_probability_of_an_undivided_text_sums_over_all_divisions():
    model = WordModel(texts_of(lexicon(0), 300, 1), sorted({u for w in lexicon(0) for u in w}), dividers=False)
    lex = _Lexicon(Counter({(0, 1): 3, (2,): 2, (1, 2, 0): 1}), lambda p: -2.0 * len(p) - 0.1 * sum(p))
    text = (0, 1, 2, 0)
    total, best = 0.0, (0.0, None)
    for k in range(len(text)):
        for cuts in combinations(range(1, len(text)), k):
            words = [text[a:b] for a, b in zip((0, *cuts), (*cuts, len(text)))]
            q = float(np.prod([lex.probability(w) for w in words])) * math.exp(model.log_go * k + model.log_stop)
            total += q
            best = max(best, (q, words), key=lambda x: x[0])
    lp, words = _text_probability(lex, text, model)
    assert lp == pytest.approx(math.log(total))
    assert words == best[1]


def test_a_word_met_before_is_predicted_by_its_count():
    lex = _Lexicon(Counter({(0,): 4, (1,): 1}), lambda p: -5.0)
    before = lex.probability((0,))
    assert before == pytest.approx((4 + lex.size * math.exp(-5)) / (5 + lex.size))
    lex.add((0,))
    assert lex.probability((0,)) > before


def test_signs_without_a_value_cut_a_text_and_leave_out_a_word():
    index, units = {"A": 0, "B": 1, "C": 2}, [["A", "B", "C", "A"], ["A", None, "B"], ["B", "A"]]
    assert _stretches(units, index, {0, 1}, dividers=False) == [(0, 1), (0,), (0,), (1,), (1, 0)]
    assert _stretches(units, index, {0, 1}, dividers=True) == [(1, 0)]


def test_the_verdict_rests_on_the_test_for_a_relative(tmp_path, monkeypatch):
    from glyphognosis.experiments import solver_phase
    from glyphognosis.experiments.runner import ExperimentConfig, run_experiment

    cfg = ExperimentConfig(seed=11, n_inscriptions=60, n_reference_texts=800, restarts=2, iters=4000, null_runs=19,
                           decoy_runs=19, language={"n_consonants": 8, "n_vowels": 3, "n_stems": 150},
                           script={"orthography": "alphabetic"}, relative_new_words=0.0)
    nats = {"value": 1e9}
    monkeypatch.setattr(solver_phase, "shared_words",
                        lambda *a, **k: SharedWords(nats["value"], [nats["value"]], 100))
    run_experiment(cfg, tmp_path)
    accepted = json.loads((tmp_path / "results" / "solver_output.json").read_text())
    assert accepted["verdict"] == "consistent"
    assert set(accepted["underdetermined_signs"]) < set(accepted["search_key"])
    nats["value"] = math.log(100) - 0.1
    params_file = tmp_path / "solver_input" / "params.json"
    params = json.loads(params_file.read_text())

    def run_with(**changes):
        params_file.write_text(json.dumps(dict(params, **changes)))
        return solver_phase.run(tmp_path / "solver_input", tmp_path / "again")

    refused = run_with(either_reading_test=False)
    assert refused["verdict"] == "partial" and not refused["rests_on_older_test"]
    assert set(refused["underdetermined_signs"]) == set(refused["search_key"])
    # the reading is the same; only whether it is trusted differs
    assert refused["hypotheses"][0]["sign_values"] == accepted["hypotheses"][0]["sign_values"]
    # since 0.19 the older test is enough for a settled reading, and for no other
    assert 0.0 < accepted["settled_signs"] <= 1.0
    settled = run_with(min_settled_signs=accepted["settled_signs"])
    assert settled["verdict"] == "consistent" and settled["rests_on_older_test"]
    assert settled["underdetermined_signs"] == accepted["underdetermined_signs"]
    assert run_with(min_settled_signs=accepted["settled_signs"] + 0.01)["verdict"] == "partial"
    # and not if the older test finds too little either
    assert run_with(min_settled_signs=0.0, min_reading_weight=1.1)["verdict"] == "partial"
    # a claim through a relative needs the higher probability
    unsure = set(settled["underdetermined_signs"])
    assert all((p < 0.9999) == (s in unsure) for s, p in settled["sign_probability"].items())
