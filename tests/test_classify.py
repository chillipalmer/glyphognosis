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
    assert set(FEATURE_NAMES) <= set(feat)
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


def test_ensemble_learns_and_round_trips():
    Xtr, ytr, _ = build(range(0, 500), ranges="robust")
    Xte, yte, _ = build(range(20_000, 20_150), ranges="robust")
    m = ScriptTypeModel.fit_ensemble(Xtr, ytr, members=2, epochs=60)
    P = m.predict_proba(Xte)
    assert np.allclose(P.sum(axis=1), 1)
    acc = np.mean([m.classes[i] == y for i, y in zip(P.argmax(axis=1), yte)])
    assert acc > 0.6  # chance is 1/6
    m2 = ScriptTypeModel.from_dict(json.loads(json.dumps(m.to_dict())))
    assert np.abs(m2.predict_proba(Xte) - P).max() < 1e-4


def test_frozen_stress_set_differs_from_training():
    from glyphognosis.classify.training import RANGES
    assert "extra" in RANGES["unseen"] and "extra" not in RANGES["robust"]


def test_features_ignore_reading_direction():
    from glyphognosis.synth.script import ScriptConfig, generate
    lang = LanguageConfig(seed=5)
    a = features(generate(lang, ScriptConfig(orthography="logographic", seed=5), 200).corpus)
    b = features(generate(lang, ScriptConfig(orthography="logographic", seed=5, direction="rtl"), 200).corpus)
    # Two features still depend on direction: type growth (token order) and the context-wise
    # conditional entropy estimate (forward and backward estimates differ in small samples).
    for n in FEATURE_NAMES:
        if n not in ("growth_exponent", "h_cond_ratio"):
            assert abs(a[n] - b[n]) < 1e-9, n


def test_unfamiliar_corpus_is_declined():
    m = ScriptTypeModel.load()
    feat, _, _ = random_sample(3)
    weird = {k: v * 50 for k, v in feat.items()}
    out = m.classify(weird)
    assert out["familiar"] is False and out["decision"] == "undetermined"
