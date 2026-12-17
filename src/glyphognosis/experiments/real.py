"""Blind experiments on real, already-deciphered corpora.

Same protocol as the synthetic runner: the corpus is blinded and split, the
solver reads only ``solver_input/``, and the conventional readings (the key
from an importer) are written to ``evaluator/`` and used only to score the
result. The reference language is real text supplied by the caller, either as
written units (letters) or as phonemes with the spelling convention withheld.

Real corpora are third-party data: keep run directories under the
git-ignored ``data/`` folder and report results under neutral labels.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..corpus.io import save_corpus
from ..corpus.schema import Corpus
from ..corpus.transform import blind, grouped_split, subset
from ..spelling import Spelling
from . import solver_phase
from .evaluator import Evaluator, write_truth


@dataclass
class RealExperimentConfig:
    name: str = "real"
    seed: int = 0
    lm_order: int = 3
    restarts: int = 6
    iters: int = 50000
    t_start: float = 30.0
    t_end: float = 0.1
    null_runs: int = 19
    decoy_runs: int = 19
    alpha: float = 0.05
    margin_threshold: float = 3.0
    stability_threshold: float = 0.8
    convergence_tolerance: float = 0.005
    equivalence_tolerance: float = 0.01
    split: tuple[float, float, float] = (0.6, 0.2, 0.2)
    reading_test: str = "adds_information"
    max_restarts: int | None = None
    # Readings counted as sound signs; others (word signs, numerals) are excluded from accuracy.
    phonetic_pattern: str = r"[a-z0-9']+"
    # Evaluator only: acceptable reference values per consonant of a true reading, for spellings
    # that merge sounds (e.g. one sign series for several stops). {"r": ["r", "l"], ...}
    consonant_equivalents: dict[str, list[str]] = field(default_factory=dict)
    spelling_search: bool = False  # experimental (0.10): search the general spelling family; not safe yet, see BENCHMARKS.md


def _acceptable(value: str, eq: dict[str, list[str]]) -> list[str]:
    if not eq:
        return [value]
    m = re.match(r"([^aeiou]*)(.*)", value)
    cons, rest = m.group(1), m.group(2)
    if not cons or cons not in eq:
        return [value]
    return [c + rest for c in eq[cons]]


def run_real_experiment(corpus: Corpus, key: dict[str, str], reference: dict[str, Any], cfg: RealExperimentConfig,
                        run_dir: str | Path) -> dict[str, Any]:
    """``reference`` is ``{"units": texts}`` (written units, convention given) or
    ``{"phonemes": texts, "vowels": [...]}`` (convention withheld and inferred).
    ``texts`` are lists of words, each a list of strings."""
    run_dir = Path(run_dir)
    solver_dir, eval_dir, res_dir = run_dir / "solver_input", run_dir / "evaluator", run_dir / "results"
    for d in (solver_dir, eval_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dividers = any(seg.divider_after for ins in corpus.inscriptions for seg in ins.segments)

    blind_corpus, bkey = blind(corpus, seed=cfg.seed + 7)
    sm = bkey["sign_map"]
    phon = re.compile(cfg.phonetic_pattern)
    truth_values = {sm[s]: _acceptable(v, cfg.consonant_equivalents) for s, v in key.items() if s in sm}
    truth_kind = {sm[s]: ("phonetic" if phon.fullmatch(v) else "other") for s, v in key.items() if s in sm}
    split = grouped_split(blind_corpus, seed=cfg.seed + 11, fractions=cfg.split)
    dev, val, test = (subset(blind_corpus, ids) for ids in (split.dev, split.val, split.test))

    save_corpus(dev, solver_dir / "dev.json")
    save_corpus(val, solver_dir / "val.json")
    infer = "phonemes" in reference
    if infer:
        (solver_dir / "reference_phonemes.json").write_text(json.dumps(
            {"texts": reference["phonemes"], "vowels": reference["vowels"]}, ensure_ascii=False))
    else:
        (solver_dir / "reference_text.json").write_text(json.dumps(reference["units"], ensure_ascii=False))
    params = {
        "seed": cfg.seed, "lm_order": cfg.lm_order, "restarts": cfg.restarts, "iters": cfg.iters,
        "t_start": cfg.t_start, "t_end": cfg.t_end, "null_runs": cfg.null_runs, "use_dividers": dividers,
        "orthography": "infer" if infer else "given", "stability_threshold": cfg.stability_threshold,
        "convergence_tolerance": cfg.convergence_tolerance, "margin_threshold": cfg.margin_threshold,
        "alpha": cfg.alpha, "null_kind": "chain1_edges", "decoy_runs": cfg.decoy_runs, "language_test": "decoys",
        "margin_split": "val", "equivalence_tolerance": cfg.equivalence_tolerance,
        "reading_test": cfg.reading_test, "max_restarts": cfg.max_restarts or 3 * cfg.restarts,
        "spelling_search": cfg.spelling_search,
    }
    (solver_dir / "params.json").write_text(json.dumps(params, indent=1))
    write_truth(eval_dir / "truth.json", truth_values, truth_kind, extra={"key": bkey})
    save_corpus(test, eval_dir / "test.json")

    out = solver_phase.run(solver_dir, res_dir)

    ev = Evaluator(eval_dir / "truth.json")
    counts = Counter(out["dev_sign_counts"]) + Counter(out["val_sign_counts"])
    best = out["hypotheses"][0]["sign_values"]
    under = set(out["underdetermined_signs"])
    claimed = {s: v for s, v in best.items() if s not in under}
    metrics = {
        "best_hypothesis": ev.sign_accuracy(best, counts),
        "frequency_rank_baseline": ev.sign_accuracy(
            {s: [u] for s, u in out["baseline_keys"]["frequency_rank"].items()}, counts),
        "claimed_signs": ev.sign_accuracy(claimed, counts) if claimed else {"n_signs_evaluated": 0},
    }
    if infer and out.get("spelling"):
        # Fair across inferred mergers: a value stands for every reference sound merged into it.
        sp = Spelling.from_dict(out["spelling"])
        vowels = list(reference["vowels"])
        cons = sorted({p for t in reference["phonemes"] for w in t for p in w} - set(vowels))
        right = {}
        for s_, vals in best.items():
            if ev.sign_kind.get(s_) != "phonetic":
                continue
            pv = set().union(*(sp.readings(v, cons, vowels) for v in vals))
            right[s_] = bool(pv) and pv <= set(ev.sign_values[s_])
        tot = sum(counts[s_] for s_ in right)
        metrics["readings_expanded"] = {
            "spelling": sp.name(), "n_signs_evaluated": len(right),
            "type_accuracy": sum(right.values()) / len(right) if right else float("nan"),
            "token_accuracy": sum(counts[s_] for s_ in right if right[s_]) / tot if tot else float("nan"),
            "claimed_right": sum(right[s_] for s_ in claimed if s_ in right),
            "definition": "a sign is right if every reference sound its value stands for (through the inferred "
                          "sound changes) is an acceptable reading of the sign"}

    record = {
        "config": {**asdict(cfg), "split": list(cfg.split)},
        "data": {"inscriptions": len(corpus.inscriptions), "sign_types": len(key),
                 "phonetic_sign_types": sum(1 for k in truth_kind.values() if k == "phonetic"),
                 "dividers": dividers, "reference": "phonemes, convention withheld" if infer else "written units"},
        "solver": {k: out[k] for k in ("verdict", "verdict_reason", "orthography_inference", "spelling_name",
                                       "spelling_search", "restarts_converged",
                                       "mean_sign_stability", "reading_adds_information", "vs_unknown_language")
                   if k in out},
        "p_null": out["null"].get("p_value"), "p_decoy": out["decoys"].get("p_value"),
        "metrics": metrics,
        "elapsed_seconds": time.time() - t0,
    }
    (res_dir / "metrics.json").write_text(json.dumps(record, indent=1, default=float))
    return record
