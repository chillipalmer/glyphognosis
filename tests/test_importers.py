from glyphognosis.corpus.importers import (from_plain_text, from_transliteration, greek_phonemes,
                                           parse_syllabic_word, words_as_units)
from glyphognosis.corpus.schema import TokenStatus
from glyphognosis.experiments.real import RealExperimentConfig, _acceptable, run_real_experiment


def test_syllabic_word_conventions():
    assert [r for r, _ in parse_syllabic_word("ka-ra-pi")] == ["ka", "ra", "pi"]
    assert parse_syllabic_word("[•]-ro")[0] == (None, TokenStatus.MISSING)
    assert parse_syllabic_word("[ka]-ro")[0] == (None, TokenStatus.MISSING)  # restored = not evidence
    assert parse_syllabic_word("ka-ro?")[1] == ("ro", TokenStatus.UNCERTAIN)
    assert parse_syllabic_word("ka-ṛo")[1] == ("ro", TokenStatus.UNCERTAIN)
    assert [r for r, _ in parse_syllabic_word("23")] == ["#10", "#10", "#1", "#1", "#1"]


def test_transliteration_import_is_neutral_and_keyed():
    c, key = from_transliteration([("t1", "ka-ra-pi VIR 2"), ("t2", "ka-ro pi")], "X")
    signs = {s for q in c.sequences() for s in q}
    assert all(s.startswith("S") for s in signs)
    assert set(key.values()) == {"ka", "ra", "pi", "ro", "VIR", "#1"}
    assert key["S0001"] in {"ka", "pi", "#1"}  # most frequent first
    assert any(seg.divider_after for seg in c.inscriptions[0].segments)


def test_plain_text_import_with_and_without_spaces():
    c, key = from_plain_text("Shalom aleichem, olam!", "Y", words_per_inscription=2)
    assert len(c.inscriptions) == 2 and set(key.values()) <= set("shalomeicr")
    c2, _ = from_plain_text("abcabcabc", "Z", dividers=False, chars_per_inscription=4)
    assert [len(q) for q in c2.sequences()] == [4, 4, 1]
    assert not any(seg.divider_after for ins in c2.inscriptions for seg in ins.segments)


def test_references():
    assert words_as_units("Ab, cd!") == [[["a", "b"], ["c", "d"]]]
    ph = greek_phonemes("ἄγγελος φίλος")[0]
    assert ph[0] == ["a", "n", "g", "e", "l", "o", "s"] and ph[1][0] == "F"
    ph = greek_phonemes("εἶπον τοῦ ξένου φίλος", long_digraphs=True, split_doubles=True,
                        merge={"l": "r", "F": "p"})[0]
    assert ph == [list("epon"), list("to"), list("kseno"), list("piros")]


def test_consonant_equivalents():
    assert _acceptable("ro", {"r": ["r", "l"]}) == ["ro", "lo"]
    assert _acceptable("a", {"r": ["r", "l"]}) == ["a"]


def test_real_experiment_runs_blind(tmp_path):
    import random
    rng = random.Random(0)
    vocab = ["".join(rng.choice("ptkmnrs") + rng.choice("aeiou") for _ in range(rng.randint(1, 3))) for _ in range(80)]
    text = " ".join(rng.choice(vocab) for _ in range(2500))
    corpus, key = from_plain_text(text, "T", words_per_inscription=8)
    rec = run_real_experiment(corpus, key, {"units": words_as_units(text)},
                              RealExperimentConfig(restarts=2, iters=4000, null_runs=4, decoy_runs=4), tmp_path)
    assert not (tmp_path / "solver_input" / "truth.json").exists()
    assert rec["metrics"]["best_hypothesis"]["type_accuracy"] > rec["metrics"]["frequency_rank_baseline"]["type_accuracy"]
    assert rec["solver"]["verdict"] == "inconclusive"  # 4 null runs cannot reach alpha
