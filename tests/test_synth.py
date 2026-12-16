import json

from glyphognosis.synth.language import LanguageConfig, SyntheticLanguage
from glyphognosis.synth.orthography import to_units
from glyphognosis.synth.script import ScriptConfig, control_corpus, generate, reference_text


def test_generation_is_deterministic():
    a = generate(LanguageConfig(seed=4), ScriptConfig(seed=4, p_homophone=0.3), 50)
    b = generate(LanguageConfig(seed=4), ScriptConfig(seed=4, p_homophone=0.3), 50)
    assert json.dumps(a.corpus.to_dict()) == json.dumps(b.corpus.to_dict())
    assert a.truth.to_dict() == b.truth.to_dict()
    c = generate(LanguageConfig(seed=5), ScriptConfig(seed=4), 50)
    assert json.dumps(a.corpus.to_dict()) != json.dumps(c.corpus.to_dict())


def test_truth_matches_written_signs():
    b = generate(LanguageConfig(seed=1), ScriptConfig(seed=1, p_homophone=0.5), 40)
    for ins in b.corpus.inscriptions:
        words = [w for w in b.truth.texts[ins.inscription_id] if "units" in w]
        signs = [s for w in words for s in w["signs"]]
        units = [u for w in words for u in w["units"]]
        assert ins.sequence() == signs
        for s, u in zip(signs, units):
            assert u in b.truth.sign_values[s]


def test_homophony_creates_many_to_one():
    b = generate(LanguageConfig(seed=2), ScriptConfig(seed=2, p_homophone=1.0, max_homophones=1), 60)
    values = [v[0] for v in b.truth.sign_values.values()]
    assert len(values) > len(set(values))


def test_polyvalence_creates_one_to_many():
    b = generate(LanguageConfig(seed=2), ScriptConfig(seed=2, p_polyvalent=0.3), 60)
    assert any(len(v) > 1 for v in b.truth.sign_values.values())


def test_no_shared_text_between_corpus_and_reference():
    lang = SyntheticLanguage(LanguageConfig(seed=3))
    a = lang.sample_corpus(200, "corpus")
    b = lang.sample_corpus(200, "reference")
    assert [[w.phonemes for w in t] for t in a] != [[w.phonemes for w in t] for t in b]


def test_syllabic_orthography():
    v = lambda p: p in "aeiou"
    assert to_units(list("kantos"), "syllabic_cv", v, coda="drop") == ["ka", "to"]
    assert to_units(list("kantos"), "syllabic_cv", v, coda="echo") == ["ka", "no", "to", "so"]
    assert to_units(list("kantos"), "abjad", v) == list("knts")


def test_damage_and_dividers():
    b = generate(LanguageConfig(seed=1), ScriptConfig(seed=1, p_missing=0.2, word_dividers=False), 50)
    seqs = b.corpus.sequences()
    assert any(s is None for q in seqs for s in q)
    assert all(len(i.segments) == 1 for i in b.corpus.inscriptions)


def test_controls():
    for kind in ("iid_powerlaw", "chain_random", "slots"):
        c = control_corpus(kind, 30, 20, seed=0)
        assert c.inscriptions and c.provenance["kind"] == kind


def test_derived_language_is_related_and_deterministic():
    from glyphognosis.synth.language import derive_language

    parent = SyntheticLanguage(LanguageConfig(seed=7))
    same, corr0 = derive_language(parent, 0.0, seed=1)
    assert all(a == b for a, b in corr0.items()) and same.stems == parent.stems
    a, corr = derive_language(parent, 0.6, seed=1)
    b, corr_b = derive_language(parent, 0.6, seed=1)
    assert corr == corr_b and a.stems == b.stems
    assert any(x != y for x, y in corr.items())
    shifted = [tuple(corr[p] for p in st) for st in parent.stems]
    kept = sum(s1 == s2 for s1, s2 in zip(shifted, a.stems)) / len(a.stems)
    assert 0.5 < kept < 0.9  # about 1 - 0.5*0.6 of words survive as regular cognates


def test_cluster_coda_rule():
    v = lambda p: p in "aeiou"
    kw = dict(coda="cluster", cluster_drop=set("lrmns"), offglides={"i"}, glides={"i": "j", "u": "w"})
    spell = lambda w: "-".join(to_units(list(w), "syllabic_cv", v, **kw))
    assert spell("knossos") == "ko-no-so"        # cluster written with the next vowel, double once, final dropped
    assert spell("tripos") == "ti-ri-po"
    assert spell("kalkos") == "ka-ko"            # l before a consonant left out
    assert spell("aleksandra") == "a-le-ka-sa-da-ra"
    assert spell("sperma") == "pe-ma"
    assert spell("oikos") == "o-ko"              # diphthong offglide left out
    assert spell("iereia") == "i-je-re-ja"       # glide inserted before a vowel
    assert to_units(list("kantos"), "syllabic_cv", v, coda="cluster") == ["ka", "no", "to"]  # defaults: all echoed, final dropped
