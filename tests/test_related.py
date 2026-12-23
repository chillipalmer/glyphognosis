"""Reading through a related language (0.16): words coined once, merged sounds, regular sound changes."""

import json
import math
import random
from collections import Counter

import numpy as np
import pytest

from glyphognosis.decipher.lm import NgramLM
from glyphognosis.decipher.related import (Chain, LexiconSampler, ReferenceWords, SoundChange, SpellingTrial,
                                           _checked_changes, find_sound_change, possible_changes, read_through_relative)
from glyphognosis.decipher.substitution import SubstitutionSolver
from glyphognosis.decipher.word_model import WordModel

VOWELS = "aiu"
LETTERS = "ptkmsl"


def spell(w):
    return [w[i:i + 2] for i in range(0, len(w), 2)]


def lexicon(n=120, seed=0):
    rng = random.Random(seed)
    words = {"".join(rng.choice(LETTERS) + rng.choice(VOWELS) for _ in range(rng.randint(2, 4))) for _ in range(n)}
    return sorted(words, key=lambda w: random.Random(w).random())


def texts_of(words, n, seed):
    rng = random.Random(seed)
    weights = [1 / (r + 2) for r in range(len(words))]
    return [[spell(w) for w in rng.choices(words, weights, k=rng.randint(1, 3))] for _ in range(n)]


def setup(dividers, change=lambda w: w, n=80, vowels=VOWELS):
    words = lexicon()
    ref = texts_of(words, 1500, 1)
    lm = NgramLM([w for t in ref for w in t] if dividers else [[u for w in t for u in w] for t in ref], order=3)
    if not dividers:
        lm.word_lm = NgramLM([w for t in ref for w in t], order=3, vocab=lm.units)
    plain = texts_of([change(w) for w in words], n, 2)
    cipher = [w for t in plain for w in t] if dividers else [[u for w in t for u in w] for t in plain]
    cipher = [[u.upper() for u in c] for c in cipher]
    solver = SubstitutionSolver(lm, sorted({u for c in cipher for u in c}), word_signs=True,
                                moves="heat_bath", run_moves=True)
    model = WordModel(ref, lm.units, dividers)
    return ref, solver, cipher, LexiconSampler(solver, cipher, model, dividers, vowels=vowels)


def some_key(sampler, solver, seed=3):
    key = solver.random_key(random.Random(seed))
    key[1] = solver.W
    sampler.divide(key, random.Random(0))
    return key


@pytest.mark.parametrize("dividers", [True, False])
@pytest.mark.parametrize("copies", [1, 2])
def test_conditional_matches_the_whole_score(dividers, copies):
    _, solver, _, s = setup(dividers)
    assert s.has_grid
    key = some_key(s, solver)
    s.rows[0], s.columns[1] = copies, copies
    s.slots = s.rows[s.row_of] * s.columns[s.column_of]
    s.size, s.rate = 300, 0.35
    s.forget()
    for i in s.order[:8]:
        z = s.options(i, key)
        whole = []
        for u in [*range(s.U), solver.W]:
            k = key.copy()
            k[i] = u
            whole.append(s.total_ll(k) + s.log_prior(k))
        assert np.ptp(np.array(whole) - z) < 1e-8


def test_exchange_score_matches_the_whole_score():
    _, solver, _, s = setup(True)
    key = some_key(s, solver)
    whole = lambda k: s.total_ll(k) + s.log_prior(k)
    for i, j in [(0, 2), (3, 5)]:
        k = key.copy()
        k[i], k[j] = k[j], k[i]
        texts = set(s.of_sign[i]) | set(s.of_sign[j])
        assert np.isclose(s._pair_score(k, texts) - s._pair_score(key, texts), whole(k) - whole(key))


def test_a_word_is_paid_for_once():
    """Its first occurrence costs what the word costs; each later one only what its frequency costs."""
    _, _, _, s = setup(True)
    s.size, s.rate = 100.0, 0.5
    known, odd = tuple(s.model.lm.index[u] for u in spell(lexicon()[0])), (0, 0, 0, 0, 0, 0)
    assert s.log_weight(known) - s.log_weight(odd) > 5
    once = s.word_ll(known, 1) - s.word_ll(odd, 1)
    often = s.word_ll(known, 40) - s.word_ll(odd, 40)
    assert often < 2 * once  # and not 40 times


def test_division_covers_every_text():
    _, solver, cipher, s = setup(False)
    some_key(s, solver)
    for p, cuts in zip(s.tokens, s.cuts):
        assert cuts[-1] == len(p) and cuts == sorted(set(cuts))
    assert sum(len(p) * c for p, c in s.texts) == sum(map(len, cipher))


def test_merged_row_gets_two_copies():
    """If two whole rows of signs read alike, the sampler expects a doubled row, else not."""
    _, solver, _, s = setup(True)
    names = {u: i for i, u in enumerate(s.model.lm.units)}
    rows = sorted({u[0] for u in names})
    double = [names[c + v] for c in rows for v in VOWELS if c + v in names]
    a = np.array(double + [names["p" + v] for v in VOWELS if "p" + v in names])
    s.S, s.count = len(a), np.ones(len(a))
    rng, seen = np.random.default_rng(0), []
    for _ in range(40):
        s._draw_grid(a, rng)
        seen.append(s.rows[s.row_of[names["pa"]]])
    assert np.mean(np.array(seen) >= 2) > 0.8
    assert np.mean(s.rows) < 1.7


def test_endings_alone_do_not_support_a_value():
    _, solver, _, s = setup(True)
    sign = solver.sign_index["PA"]
    words = Counter({(j, sign): 1 for j in range(solver.S) if j != sign})
    s.set_words(Counter(dict(list(words.items())[:8])))
    key = some = solver.key_array({x: x.lower() for x in solver.signs})
    z = s.options(sign, some)
    only_prior = s.support(sign, key, z)
    q = s._value_prior(sign, key)
    q = np.exp(q - q.max())
    assert np.all(only_prior <= q / q.sum() + 1e-9)


def test_sound_change_places():
    apply = lambda c, w: "".join(c.apply(tuple(w), set(VOWELS)))
    assert apply(SoundChange("p", "b", "between vowels"), "papap") == "pabap"
    assert apply(SoundChange("p", "b", "first"), "papap") == "bapap"
    assert apply(SoundChange("p", "", "last"), "papap") == "papa"
    assert apply(SoundChange("p", "s", "before i"), "pipa") == "sipa"
    assert apply(SoundChange("p", "s", "before a consonant"), "apta") == "asta"
    assert apply(SoundChange("p", ""), "p") == "p"  # a word never vanishes
    assert not any(c.source == c.target for c in possible_changes([tuple("pata")], VOWELS))


@pytest.mark.parametrize("change,expected", [(lambda w: w, None), (lambda w: w[0] + w[1:].replace("t", "k"), True)])
def test_a_regular_change_is_found_and_none_invented(change, expected):
    ref, solver, _, s = setup(True, change, n=250)
    key = solver.key_array({x: x.lower() for x in solver.signs})
    s.divide(key, random.Random(0))
    s.fit_lexicon(key)
    words = Counter(tuple("".join(w)) for t in ref for w in t)
    reference = ReferenceWords(words, lambda w: spell("".join(w)), frozenset(VOWELS))
    chain = Chain(0.0, key, None, None, s.texts, s.size, s.rate)
    hit = find_sound_change(s, chain, reference)
    if expected is None:
        assert hit is None
    else:
        assert (hit[0].source, hit[0].target, hit[0].place) == ("t", "k", "between vowels") and hit[1] > 10
        more = reference.with_change(*hit)
        assert math.isclose(sum(more.words.values()), sum(words.values()))
        again = find_sound_change(s, chain, more)
        assert again is None or again[0] != hit[0]


def test_a_sound_that_is_gone_does_not_change_again():
    """Every p of the reference is a t here. Once that is known, p may not become a third sound as well."""
    ref, solver, _, s = setup(True, lambda w: w.replace("p", "t"), n=250)
    key = solver.key_array({x: x.lower() for x in solver.signs})
    s.divide(key, random.Random(0))
    s.fit_lexicon(key)
    reference = ReferenceWords(Counter(tuple("".join(w)) for t in ref for w in t), lambda w: spell("".join(w)),
                               frozenset(VOWELS))
    chain = Chain(0.0, key, None, None, s.texts, s.size, s.rate)
    first = find_sound_change(s, chain, reference)
    assert (first[0].source, first[0].target, first[0].place) == ("p", "t", "everywhere")
    after = reference.with_change(*first)
    for _ in range(3):
        hit = find_sound_change(s, chain, after, min_gain=-1e9)
        if hit is None:
            break
        assert hit[0].source != "p"
        after = after.with_change(*hit)


@pytest.mark.parametrize("rise,kept", [(5.0, 0), (50.0, 1)])
def test_a_change_must_make_the_whole_cipher_more_probable(rise, kept):
    ref, solver, _, s = setup(True, lambda w: w.replace("p", "t"), n=250)
    key = solver.key_array({x: x.lower() for x in solver.signs})
    s.divide(key, random.Random(0))
    s.fit_lexicon(key)
    reference = ReferenceWords(Counter(tuple("".join(w)) for t in ref for w in t), lambda w: spell("".join(w)),
                               frozenset(VOWELS))
    best = Chain(0.0, key, None, None, s.texts, s.size, s.rate, evidence=0.0)
    after = Chain(0.0, key, None, None, s.texts, s.size, s.rate, evidence=rise)
    _, changed = _checked_changes(s, best, reference, lambda *a: after, 1)
    assert len(changed.changes) == kept
    assert s.word.words.keys() == changed.by_units(s.model.lm.index).keys()  # the sampler has the words kept


@pytest.mark.parametrize("dividers", [True, False])
def test_evidence_is_the_probability_of_the_text_when_every_word_is_drawn_anew(dividers):
    """With a very large ``size`` the lexicon says nothing: each word is paid for at every occurrence,
    its signs included. A text of nothing but word-signs then costs the entropy of its signs."""
    _, solver, cipher, s = setup(dividers)
    key = np.full(solver.S + 1, solver.W)
    s.divide(key, random.Random(0))
    s.size, s.rate = 1e6, 1.0
    s.forget()
    counts = Counter(x for c in cipher for x in c)
    n = sum(counts.values())
    entropy = -sum(c * math.log(c / n) for c in counts.values())
    assert s.evidence(key) < -0.8 * entropy


@pytest.mark.parametrize("dividers", [True, False])
def test_evidence_prefers_the_right_spelling_through_a_relative(dividers):
    """A syllabary, a third of whose words the reference lacks, is not taken for a consonant-only script."""
    new, old = lexicon(120, seed=9), lexicon()
    swap = {w: new[i] for i, w in enumerate(old) if i % 3 == 0}
    ref, solver, cipher, _ = setup(dividers, lambda w: swap.get(w, w), n=120)
    params = {"use_dividers": dividers, "lm_order": 3, "iters": 20000, "t_start": 30.0, "t_end": 0.1}
    sounds = Counter(tuple("".join(w)) for t in ref for w in t)
    got = {}
    for name, write in (("syllables", lambda w: spell("".join(w))), ("consonants", lambda w: list(w)[::2])):
        texts = [[write("".join(w)) for w in t] for t in ref]
        lm = NgramLM([w for t in texts for w in t] if dividers else [[u for w in t for u in w] for t in texts], order=3)
        if not dividers:
            lm.word_lm = NgramLM([w for t in texts for w in t], order=3, vocab=lm.units)
        sol = SubstitutionSolver(lm, solver.signs, word_signs=True, moves="heat_bath", run_moves=True)
        trial = SpellingTrial(sol, [sol.random_key(random.Random(0))], cipher, texts, params,
                              ReferenceWords(sounds, write, frozenset(VOWELS)), seed=1)
        trial.search_more(4)
        got[name] = trial.evidence
    assert got["syllables"] > got["consonants"] + 10


@pytest.mark.parametrize("dividers", [True, False])
def test_reading_survives_replaced_words(dividers):
    """A third of the words, frequent ones among them, are not in the reference: the signs are still read."""
    new = lexicon(120, seed=9)
    old = lexicon()
    swap = {w: new[i] for i, w in enumerate(old[:len(new)]) if i % 3 == 0}
    ref, solver, cipher, _ = setup(dividers, lambda w: swap.get(w, w), n=250)
    params = {"use_dividers": dividers, "lm_order": 3, "iters": 6000, "t_start": 30.0, "t_end": 0.1}
    start = solver.random_key(random.Random(1))
    a, *b = (read_through_relative(solver, start, cipher, ref, params, seed=2, vowels=VOWELS)
            for _ in range(2 if dividers else 1))
    if dividers:
        assert np.array_equal(a.key, b[0].key) and np.array_equal(a.probability, b[0].probability)
    kd = solver.key_dict(a.key)
    claimed = [s for i, s in enumerate(solver.signs) if a.probability[i] >= 0.99]
    assert np.mean([kd[s] == s.lower() for s in solver.signs]) > 0.85
    assert len(claimed) > 8 and all(kd[s] == s.lower() for s in claimed)


def test_run_uses_it_only_for_a_relative(tmp_path):
    from glyphognosis.experiments.runner import ExperimentConfig, run_experiment

    def go(name, **kw):
        cfg = ExperimentConfig(name=name, seed=11, n_inscriptions=60, n_reference_texts=800, restarts=2, iters=6000,
                               language={"n_consonants": 8, "n_vowels": 3, "n_stems": 150}, infer_orthography=True,
                               script={"orthography": "alphabetic"}, decoy_runs=0, null_runs=0, **kw)
        run_experiment(cfg, tmp_path / name)
        return json.loads((tmp_path / name / "results" / "solver_output.json").read_text())

    assert go("same")["related_language"] is None
    out = go("distant", reference={"divergence": 0.5})
    assert out["related_language"]["new_word_rate"] > 0 and isinstance(out["related_language"]["sound_changes"], list)
    assert out["verdict"] == "inconclusive"  # no null runs, so nothing may be claimed
    assert set(out["underdetermined_signs"]) == set(out["search_key"])
    assert go("off", reference={"divergence": 0.5}, relative_new_words=1.0)["related_language"] is None
