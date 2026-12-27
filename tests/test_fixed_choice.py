"""Are signs with one value interchangeable, or do they keep apart what the spelling leaves out?"""
import random

import pytest

from glyphognosis.decipher.fixed_choice import fixed_choice
from glyphognosis.synth.language import LanguageConfig
from glyphognosis.synth.script import ScriptConfig, generate


def _corpus(dividers: bool, homophones: float = 0.0, orthography: str = "syllabic_cv"):
    b = generate(LanguageConfig(seed=11), ScriptConfig(seed=11, orthography=orthography, word_dividers=dividers,
                                                       p_homophone=homophones), 150)
    units = [[t.sign for t in seg.tokens] for i in b.corpus.inscriptions for seg in i.segments]
    return units, {s: v[0] for s, v in b.truth.sign_values.items() if v}, set(b.language.vowels)


@pytest.mark.parametrize("dividers", [True, False])
def test_syllabary_read_as_consonants_is_caught(dividers):
    units, truth, vowels = _corpus(dividers)
    consonants = {s: "".join(c for c in v if c not in vowels) or "-" for s, v in truth.items()}
    wrong = fixed_choice(units, consonants)
    assert wrong.own_sign < 0.2 and wrong.fixed > 0.5
    assert wrong.mistaken(0.2, 0.3)
    assert not fixed_choice(units, truth).mistaken(0.2, 0.3)


@pytest.mark.parametrize("orthography", ["syllabic_cv", "abjad", "alphabetic"])
def test_interchangeable_signs_are_not_mistaken_for_it(orthography):
    units, truth, _ = _corpus(False, homophones=1.0, orthography=orthography)
    right = fixed_choice(units, truth)
    assert right.own_sign < 0.2  # nearly every sound has several signs
    assert right.fixed < 0.1


def test_some_misread_signs_do_not_refuse_a_reading():
    units, truth, _ = _corpus(True)
    rng = random.Random(3)
    values = sorted(set(truth.values()))
    noisy = {s: rng.choice(values) if rng.random() < 0.2 else v for s, v in truth.items()}
    assert not fixed_choice(units, noisy).mistaken(0.2, 0.3)


def test_word_signs_and_gaps_are_left_out():
    units = [["A", "W", None], ["W", "A"], [None]]
    c = fixed_choice(units, {"A": "a", "W": "<word-sign>"}, "<word-sign>")
    assert c.own_sign == 1.0 and c.fixed == 0.0 and not c.values
    assert fixed_choice([], {}).own_sign == 1.0
