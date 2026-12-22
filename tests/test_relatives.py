"""Sister languages: regular changes on both sides, and the correspondence the evaluator uses."""

from glyphognosis.spelling import Spelling
from glyphognosis.synth.language import LanguageConfig, SyntheticLanguage
from glyphognosis.synth.relatives import ChangedLanguage, SoundChange, sister_languages, unit_correspondence


def tag(w):
    return tuple((p, i) for i, p in enumerate(w))


def test_changes_apply_only_in_their_place():
    v = set("aiu")
    word = lambda c, w: "".join(p for p, _ in c.apply(tag(w), v))
    assert word(SoundChange("p", "b", "between vowels"), "papap") == "pabap"
    assert word(SoundChange("p", "b", "first"), "papap") == "bapap"
    assert word(SoundChange("p", "", "last"), "papap") == "papa"
    assert word(SoundChange("k", "c", "before", "i"), "kika") == "cika"
    assert word(SoundChange("p", ""), "p") == "p"  # a word never vanishes


def test_correspondence_gives_every_regular_counterpart():
    a = SyntheticLanguage(LanguageConfig(seed=3))
    p, q = a.consonants[:2]
    merged = ChangedLanguage(a, [SoundChange(p, q)], 0.0, 0.0, "cipher")
    same = ChangedLanguage(a, [], 0.0, 0.0, "reference")
    units = unit_correspondence(merged, same, Spelling.preset("alphabetic"))
    assert p not in units and set(units[q]) <= {p, q} and units[q]
    assert all(units[x] == [x] for x in units if x != q)
    # the other way round, each sound of the cipher has one counterpart
    units = unit_correspondence(same, merged, Spelling.preset("syllabic_cv/echo"))
    assert all(u == [k.replace(p, q)] for k, u in units.items())


def test_sisters_are_reproducible_and_share_words():
    a = SyntheticLanguage(LanguageConfig(seed=5))
    x, y = sister_languages(a, (2, 3), 0.15, 0.6, 1)
    x2, _ = sister_languages(a, (2, 3), 0.15, 0.6, 1)
    assert x.sample_corpus(5, "s") == x2.sample_corpus(5, "s")
    assert len(x.changes) == 2 and len(y.changes) == 3
    assert 0 < len(y.new_lemmas) < len(a.stems) / 2 and not x.new_lemmas
