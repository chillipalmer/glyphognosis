import json
import math

import numpy as np

from glyphognosis.classify.features import FEATURE_NAMES, features
from glyphognosis.classify.model import CLASSES, ScriptTypeModel
from glyphognosis.classify.training import build, random_sample
from glyphognosis.cli import main
from glyphognosis.corpus.io import save_corpus
from glyphognosis.synth.language import LanguageConfig
from glyphognosis.synth.script import ScriptConfig, generate


def test_features_are_finite_and_complete():
    feat, label, _ = random_sample(3)
    assert set(feat) == set(FEATURE_NAMES)
    assert all(math.isfinite(v) for v in feat.values())
    assert label in CLASSES


def test_training_and_test_languages_are_disjoint_and_learnable():
    Xtr, ytr, _ = build(range(0, 600))
    Xte, yte, _ = build(range(10_000, 10_200))
    m = ScriptTypeModel.fit(Xtr, ytr, iters=1500)
    pred = [m.classes[i] for i in m.predict_proba(Xte).argmax(axis=1)]
    acc = np.mean([p == y for p, y in zip(pred, yte)])
    assert acc > 0.7  # chance is 1/6


def test_classifier_abstains_when_unsure():
    Xtr, ytr, _ = build(range(0, 300))
    m = ScriptTypeModel.fit(Xtr, ytr, iters=500)
    m.abstain_below = 1.01  # nothing reaches this
    out = m.classify(Xtr[0])
    assert out["decision"] == "undetermined" and out["candidates"]


def test_bundled_model_and_cli(tmp_path, capsys):
    lang = LanguageConfig(seed=77)
    bundle = generate(lang, ScriptConfig(orthography="syllabic_cv", seed=77), 400)
    p = tmp_path / "c.json"
    save_corpus(bundle.corpus, p)
    assert main(["classify", str(p)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert set(out["probabilities"]) == set(CLASSES)
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-6
    assert out["decision"] in CLASSES + ["undetermined"]
    m = ScriptTypeModel.load()
    assert m.classify(features(bundle.corpus))["best"] == out["best"]
