"""Word-signs (0.11): a sign may stand for a whole word with no sound value."""

import random

import numpy as np
import pytest

from glyphognosis.decipher.lm import NgramLM
from glyphognosis.decipher.substitution import WORD_SIGN, CipherText, SubstitutionSolver


def _texts(seed=0, n=60):
    rng = random.Random(seed)
    return [[rng.choice("abcd") for _ in range(rng.randint(2, 7))] for _ in range(n)]


@pytest.mark.parametrize("order", [2, 3])
def test_key_without_word_signs_scores_as_before(order):
    texts = _texts()
    lm = NgramLM(texts, order=order)
    sub = {"a": "P", "b": "Q", "c": "R", "d": "T"}
    cipher = CipherText(units=[[sub[u] for u in t] for t in texts[:15]])
    old = SubstitutionSolver(lm, cipher.signs())
    new = SubstitutionSolver(lm, cipher.signs(), word_signs=True)
    m = {v: k for k, v in sub.items()}
    for s in (old, new):
        s.fit_counts = s.table_for(cipher).sign_counts.copy()
    nt_o, nt_n = old.table_for(cipher), new.table_for(cipher)
    assert new.score(new.key_array(m), nt_n) == pytest.approx(old.score(old.key_array(m), nt_o))
    # held out, the word-sign share is smoothed, so a key without word-signs pays a little
    assert new.score(new.key_array(m), nt_n, held_out=True) <= old.score(old.key_array(m), nt_o, held_out=True)


@pytest.mark.parametrize("order", [2, 3])
def test_word_sign_splits_the_sound_stream(order):
    """Units on either side of a word-sign are scored as separate stretches."""
    texts = _texts(1)
    lm = NgramLM(texts, order=order)
    cipher = CipherText(units=[["P", "Q", "X", "R", "P"]])
    s = SubstitutionSolver(lm, cipher.signs(), word_signs=True)
    key = s.key_array({"P": "a", "Q": "b", "R": "c", "X": WORD_SIGN})
    nt = s.table_for(cipher)
    lm_part = float((nt.counts * s._lp(key, nt.grams)).sum())
    expected = lm.score_units([["a", "b"], ["c", "a"]])[0]
    assert lm_part == pytest.approx(expected)
    # a word written by a word-sign alone costs nothing in the language model; where words
    # end after word-signs is charged by word_sign_ll
    alone = CipherText(units=[["X"]])
    nt1 = s.table_for(alone)
    assert float((nt1.counts * s._lp(key, nt1.grams)).sum()) == pytest.approx(0.0)


def test_incremental_annealing_matches_full_score():
    from glyphognosis.synth.language import LanguageConfig
    from glyphognosis.synth.script import ScriptConfig, generate, reference_text

    b = generate(LanguageConfig(seed=5), ScriptConfig(seed=5, orthography="syllabic_cv", n_logograms=30), 150)
    lm = NgramLM([w for t in reference_text(b.language, 400, "syllabic_cv") for w in t], order=3)
    ct = CipherText.from_corpus(b.corpus)
    s = SubstitutionSolver(lm, ct.signs(), seed=1, word_signs=True)
    nt = s.table_for(ct)
    rng = random.Random(0)
    key = s.random_key(rng)
    key[: s.S : 3] = s.W
    # the anneal tracks its score incrementally; its best key must score the same from scratch
    best, sc = s.anneal(nt, key, rng, 4000, 3.0, 0.05)
    assert sc == pytest.approx(s.score(best, nt))


@pytest.mark.parametrize("dividers", [True, False])
def test_true_word_signs_beat_forced_sounds(dividers):
    """With the sound signs fixed to their true values, reading the word-signs as
    word-signs fits better than the best sounds the search can force onto them."""
    from glyphognosis.synth.language import LanguageConfig
    from glyphognosis.synth.script import ScriptConfig, generate, reference_text

    b = generate(LanguageConfig(seed=9), ScriptConfig(seed=9, orthography="syllabic_cv", n_logograms=40,
                                                      p_logogram_use=0.9, word_dividers=dividers), 600)
    ref = reference_text(b.language, 2000, "syllabic_cv")
    words = [w for t in ref for w in t]
    lm = NgramLM(words if dividers else [[u for w in t for u in w] for t in ref], order=3)
    if not dividers:
        lm.word_lm = NgramLM(words, order=3, vocab=lm.units)
    ct = CipherText.from_corpus(b.corpus, dividers)
    kinds, vals = b.truth.sign_kind, b.truth.sign_values
    sound = {x: vals[x][0] for x in ct.signs() if kinds[x] == "phonetic" and vals[x][0] in lm.index}
    logos = [x for x in ct.signs() if kinds[x] == "logogram"]
    ws = SubstitutionSolver(lm, ct.signs(), word_signs=True)
    nt = ws.table_for(ct)
    as_words = ws.score(ws.key_array({**sound, **{x: WORD_SIGN for x in logos}}), nt)
    old = SubstitutionSolver(lm, ct.signs())
    rng = random.Random(3)
    init = old.key_array(sound)
    for x in logos:
        init[old.sign_index[x]] = old.index[rng.choice(lm.units)]
    forced, _ = old.anneal(old.table_for(ct), init, rng, 30000, 2.0, 0.02,
                           {old.sign_index[x] for x in sound})
    assert as_words > ws.score(forced, nt) + 100
