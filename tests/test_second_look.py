"""A reading refused for its kind of spelling is followed by one in the other kinds."""
from glyphognosis.experiments.runner import ExperimentConfig, run_experiment


def _run(path, **kw):
    cfg = ExperimentConfig(name="look", seed=4, n_inscriptions=250, n_reference_texts=1500, restarts=4, iters=8000,
                           null_runs=4, decoy_runs=4, alpha=0.2, infer_orthography=True,
                           script={"orthography": "syllabic_cv"},
                           language={"n_consonants": 9, "n_vowels": 4, "n_stems": 150}, **kw)
    return run_experiment(cfg, path)


def test_second_look_finds_the_syllables(tmp_path):
    r = _run(tmp_path / "a", first_look_hypotheses=["alphabetic", "abjad"])
    s, look = r["solver"], r["solver"]["second_look"]
    assert look["refused"] == "abjad" and look["trusted"]
    assert s["verdict"] == "consistent" and s["spelling_name"].startswith("syllabic_cv")
    assert r["metrics"]["readings"]["all_signs"]["type_accuracy"] > 0.8


def test_a_failed_second_look_leaves_the_refusal(tmp_path):
    # the true kind is open to neither reading, so there is no other choice between spellings to make
    s = _run(tmp_path / "b", orthography_hypotheses=["alphabetic", "abjad"])["solver"]
    assert s["verdict"] == "partial" and "wrong kind of spelling" in s["verdict_reason"]
    assert s["second_look"] is None
