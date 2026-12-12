import json

from glyphognosis.cli import main


def test_cli_pipeline(tmp_path, capsys):
    assert main(["synth", str(tmp_path / "s"), "--n", "40", "--seed", "1"]) == 0
    corpus = str(tmp_path / "s" / "corpus.json")
    assert main(["validate", corpus]) == 0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert main(["stats", corpus, "--baselines", "5", "--bootstrap", "10"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["summary"]["inscriptions"] == 40 and "p_adjusted" in out["baselines"]["H_cond_1"]["shuffle_within"]
    assert main(["convert", corpus, str(tmp_path / "c.txt")]) == 0
    assert main(["convert", str(tmp_path / "c.txt"), str(tmp_path / "c2.json")]) == 0
    assert main(["blind", corpus, str(tmp_path / "b"), "--seed", "3"]) == 0
    assert (tmp_path / "b" / "evaluator" / "key.json").exists()
