"""The general spelling family and its search."""

from glyphognosis.spelling import Spelling, spell_texts, to_units

V = set("aeiou").__contains__


def test_presets_match_named_conventions():
    for w in ("kantos", "aoiku", "pekka", "strato"):
        for name in ("alphabetic", "abjad", "syllabic_cv/drop", "syllabic_cv/echo"):
            kind, _, coda = name.partition("/")
            assert Spelling.preset(name).spell(list(w), V) == to_units(list(w), kind, V, coda=coda or "drop")


def test_family_dimensions():
    sp = Spelling(kind="syllabic_cv", drop_before_consonant=frozenset("n"), final="echo", geminate_once=True)
    assert sp.spell(list("kantos"), V) == ["ka", "to", "so"]          # n left out, s echoed with o
    assert sp.spell(list("pekka"), V) == ["pe", "ka"]                 # double written once
    merged = Spelling(kind="alphabetic", sound_map=(("l", "r"), ("h", "")))
    assert merged.spell(list("hala"), V) == ["a", "r", "a"]
    assert Spelling.from_dict(sp.to_dict()) == sp
    # non-syllabic kinds have one canonical form
    assert Spelling(kind="abjad", final="echo") == Spelling(kind="abjad")


def test_readings_expand_mergers_and_losses():
    sp = Spelling(kind="syllabic_cv", sound_map=(("l", "r"), ("h", "")))
    cons, vows = list("rlhk"), list("aeiou")
    assert sp.readings("ra", cons, vows) == {"ra", "la"}
    assert sp.readings("a", cons, vows) == {"a", "ha"}
    assert sp.readings("ka", cons, vows) == {"ka"}


def test_spell_texts_caches_words():
    texts = [[list("kara"), list("kara")], [list("pe")]]
    assert spell_texts(texts, Spelling(kind="syllabic_cv"), V) == [[["ka", "ra"], ["ka", "ra"]], [["pe"]]]


def test_candidate_changes_are_distinct_and_general():
    from glyphognosis.decipher.spelling_search import candidate_changes

    sp = Spelling.preset("syllabic_cv/drop")
    ch = candidate_changes(sp, ["t", "k", "n"], ["a", "e"])
    specs = [s for _, s in ch]
    assert len(specs) == len(set(specs)) and sp not in specs
    descs = {d for d, _ in ch}
    assert {"merge k into t", "lose n", "write n before a consonant", "final consonants echo",
            "doubled consonants once", "leave out e after a vowel", "glide k after a"} <= descs


def test_search_recovers_a_merger():
    """A consonant-only script that does not distinguish two consonants: the search, told
    nothing, should find that merger from the cipher alone."""
    import random

    from glyphognosis.decipher.spelling_search import SearchBudget, refine_spelling
    from glyphognosis.decipher.substitution import CipherText
    from glyphognosis.synth.language import LanguageConfig, SyntheticLanguage

    lang = SyntheticLanguage(LanguageConfig(seed=3))
    a, b = lang.consonants[0], lang.consonants[1]
    true = Spelling(kind="alphabetic", sound_map=((a, b),))
    texts = lang.sample_corpus(400, "cipher")
    rng = random.Random(0)
    signs = {}
    units = []
    for t in texts:
        for w in t:
            us = true.spell(w.phonemes, lang.is_vowel)
            units.append([signs.setdefault(u, f"G{len(signs):02d}") for u in us])
    rng.shuffle(units)
    ref = [[list(w.phonemes) for w in t] for t in lang.sample_corpus(2000, "reference")]
    start = Spelling.preset("alphabetic")
    params = {"use_dividers": True, "lm_order": 3}
    out = refine_spelling(start, {}, CipherText(units=units), ref, sorted(lang.vowels), params, seed=1,
                          budget=SearchBudget(screen_iters=1500, refit_iters=6000, max_changes=2,
                                              t_start=30.0, t_end=0.1))
    assert (a, b) in out["spelling"].sound_map or (b, a) in out["spelling"].sound_map
