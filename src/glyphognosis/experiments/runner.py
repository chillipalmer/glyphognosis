"""Blind experiment orchestration.

Directory layout of a run::

    <run>/config.json          full configuration + environment versions
    <run>/solver_input/        everything the solver may read (blind data only)
    <run>/evaluator/           ground truth, key, held-out test set (solver never sees it)
    <run>/results/             solver output, metrics, report.md

The runner is the only component that touches both sides; it never passes an
``evaluator/`` path to the solver phase.
"""

from __future__ import annotations

import json
import platform
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..corpus.io import corpus_hash, load_corpus, save_corpus
from ..corpus.transform import blind, grouped_split, subset
from ..synth.language import LanguageConfig, SyntheticLanguage, derive_language
from ..spelling import Spelling
from ..synth.relatives import sister_languages, unit_correspondence
from ..synth.script import ScriptConfig, control_corpus, generate, true_spelling
from . import solver_phase
from .evaluator import Evaluator, write_truth


@dataclass
class ExperimentConfig:
    name: str = "substitution_blind"
    seed: int = 0
    n_inscriptions: int = 600
    n_reference_texts: int = 3000
    language: dict[str, Any] = field(default_factory=dict)
    script: dict[str, Any] = field(default_factory=dict)
    lm_order: int = 3
    restarts: int = 8
    iters: int = 50000
    t_start: float = 30.0  # nats per 1000 cipher events
    t_end: float = 0.1
    null_runs: int = 19  # 19 runs allow an empirical p as small as 0.05
    convergence_tolerance: float = 0.005
    margin_threshold: float = 3.0  # nats; below this a sign value is reported as underdetermined
    margin_split: str = "val"  # data on which margins are measured: "val" (held-out) or "dev"
    alpha: float = 0.05
    decoy_runs: int = 19
    language_test: str = "decoys"  # "decoys" | "unknown_model" | "none"
    reading_test: str = "adds_information"  # "adds_information" | "head_to_head" (0.4-0.7) | "none"
    max_restarts: int | None = None  # adaptive search budget; default 3 x restarts
    null_kind: str = "pairs_exact"  # surrogate used for the null; see stats.baselines ("chain1_edges" before 0.12)
    null_pooled: bool = True  # chain nulls only. Since 0.11: one surrogate of dev+val, cut back into both
    stability_threshold: float = 0.8
    equivalence_tolerance: float = 0.01
    split: tuple[float, float, float] = (0.6, 0.2, 0.2)
    infer_orthography: bool = False  # blind level 2: the solver must choose the spelling convention itself
    orthography_hypotheses: list[str] | None = None  # spellings the solver may choose from; None = all it knows
    first_look_hypotheses: list[str] | None = None  # for tests of second_look: the spellings open to the first reading
    moves: str = "heat_bath"  # search moves (0.13); "proposals" = 0.12 and earlier, see SubstitutionSolver
    run_moves: bool = True  # 0.14: some search steps redraw a whole recurring run of signs; see RunMoves
    convergence_nats: float = 3.0  # 0.14: restarts this close in total are equally good (0 = 0.13 behaviour)
    claim_stability: float = 0.8  # 0.14: share of equally good restarts that must agree on a claimed value
    rare_signs: bool = True  # 0.15: final sign values from samples of keys under a word model; see decipher.word_model
    claim_probability: float = 0.99  # 0.15: share of those samples that must agree on a claimed value
    claim_max_new_words: float = 0.5  # 0.15: no claims on that share when more of the cipher's words than this are new
    relative_new_words: float = 0.25  # 0.16: above this share of new words the reference is read as a relative
    # of the cipher's language, see decipher.related; 1.0 = 0.15 behaviour
    relative_max_new_words: float = 0.8  # 0.16: no claims through a relative when more words than this are new
    sound_changes: bool = True  # 0.16: with such a relative, also look for regular sound changes
    spelling_choice: str = "evidence"  # 0.17: how the kind of spelling is chosen; "held_out" = 0.16 and earlier
    check_sound_changes: bool = True  # 0.17: a sound change must make the cipher as a whole more probable
    shared_words_test: bool = True  # 0.18: through a relative, held-out texts must contain the reference's words
    either_reading_test: bool = True  # 0.19: or the older reading test passes and most signs are settled
    min_settled_signs: float = 0.7  # share of signs with one sure value that this needs
    relative_claim_probability: float = 0.9999  # 0.19: for claims through a relative (before: claim_probability)
    fixed_choice_test: bool = True  # 0.20: refuse readings whose signs keep apart what the spelling leaves out
    mistaken_own_sign: float = 0.2  # that is: less of the text than this in sounds with a sign of their own, and
    mistaken_fixed_choice: float = 0.3  # at least this much where the surroundings fix which sign of a sound is used
    second_look: bool = True  # 0.21: a reading refused for its kind of spelling is followed by one in the other kinds
    matched_search: bool = True  # 0.13: null/decoy tests compare equal search budgets; see solver_phase.observed_score
    word_signs: bool = True  # since 0.11: a sign may be read as a word-sign (no sound value); False = 0.10 behaviour
    spelling_search: bool = False  # experimental (0.10): also search the spelling family; not safe yet, see BENCHMARKS.md
    reference: dict[str, Any] = field(default_factory=dict)  # {} same language; {"divergence": d}; {"unrelated": True};
    # {"sister": {"changes": [a, b], "replaced": share, "drift": size}}: see synth.relatives
    control: str | None = None  # e.g. "iid_powerlaw": replace the cipher by a non-linguistic control
    evaluate_test: bool = False  # touch the held-out test set only for a final, pre-registered run

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["split"] = list(self.split)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExperimentConfig":
        d = dict(d)
        if "split" in d:
            d["split"] = tuple(d["split"])
        return cls(**d)


def run_experiment(cfg: ExperimentConfig, run_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    solver_dir, eval_dir, res_dir = run_dir / "solver_input", run_dir / "evaluator", run_dir / "results"
    for d in (solver_dir, eval_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    lcfg = LanguageConfig(**{"seed": cfg.seed, **cfg.language})
    if "stem_syllables" in cfg.language:
        lcfg.stem_syllables = tuple(cfg.language["stem_syllables"])
    if "words_per_text" in cfg.language:
        lcfg.words_per_text = tuple(cfg.language["words_per_text"])
    scfg = ScriptConfig(**{"seed": cfg.seed, **cfg.script})
    sisters = None
    if cfg.reference.get("sister"):
        sis = cfg.reference["sister"]
        sisters = sister_languages(SyntheticLanguage(lcfg), tuple(sis["changes"]), float(sis.get("replaced", 0.15)),
                                   float(sis.get("drift", 0.6)), cfg.seed)
    bundle = generate(lcfg, scfg, cfg.n_inscriptions, lang=sisters and sisters[0])
    if cfg.control:
        # Negative control: same reference language, but the "cipher" encodes nothing.
        n_signs = len(bundle.truth.sign_values)
        ctl = control_corpus(cfg.control, cfg.n_inscriptions, n_signs, seed=cfg.seed)
        bundle.corpus = ctl
        bundle.truth.sign_values = {s: [] for s in ctl.sign_ids()}
        bundle.truth.sign_kind = {s: "control" for s in ctl.sign_ids()}
        if scfg.word_dividers:
            scfg.word_dividers = False  # controls have no word structure

    # --- blind and split ----------------------------------------------------
    blind_corpus, key = blind(bundle.corpus, seed=cfg.seed + 7)
    sm = key["sign_map"]
    truth_values = {sm[s]: v for s, v in bundle.truth.sign_values.items() if s in sm}
    truth_kind = {sm[s]: v for s, v in bundle.truth.sign_kind.items() if s in sm}
    split = grouped_split(blind_corpus, seed=cfg.seed + 11, fractions=cfg.split)
    dev, val, test = (subset(blind_corpus, ids) for ids in (split.dev, split.val, split.test))

    # --- solver side --------------------------------------------------------
    save_corpus(dev, solver_dir / "dev.json")
    save_corpus(val, solver_dir / "val.json")
    ref_lang, correspondence, units = bundle.language, None, None
    if cfg.reference.get("unrelated"):
        ref_lang = SyntheticLanguage(LanguageConfig(**{**lcfg.to_dict(), "seed": cfg.seed + 5000,
                                                       "stem_syllables": lcfg.stem_syllables,
                                                       "words_per_text": lcfg.words_per_text}))
    elif sisters is not None:
        ref_lang = sisters[1]
        units = unit_correspondence(*sisters, true_spelling(scfg))
    elif cfg.reference.get("divergence") is not None:
        ref_lang, correspondence = derive_language(bundle.language, float(cfg.reference["divergence"]), cfg.seed)
    # Under a sound-based convention, the reference spelled the true way. A word-sign script
    # has no such spelling; it can only be run with the convention withheld.
    from ..spelling import ORTHOGRAPHIES
    if scfg.orthography not in ORTHOGRAPHIES and not cfg.infer_orthography:
        raise ValueError(f"orthography {scfg.orthography!r} needs infer_orthography (no unit spelling exists)")
    tsp = true_spelling(scfg)
    ref = ([[tsp.spell(w.phonemes, ref_lang.is_vowel) for w in t]
            for t in ref_lang.sample_corpus(cfg.n_reference_texts, "reference")] if tsp is not None else None)
    if cfg.infer_orthography:
        # Phonemic text plus the candidate language's vowel inventory: linguistic knowledge of
        # the candidate, not of the script. The written-unit file is withheld.
        texts = ref_lang.sample_corpus(cfg.n_reference_texts, "reference")
        (solver_dir / "reference_phonemes.json").write_text(json.dumps(
            {"texts": [[list(w.phonemes) for w in t] for t in texts], "vowels": sorted(ref_lang.vowels)}))
    # The written-unit reference under the true convention. When the solver must infer the
    # convention, this file is evaluator-only.
    if ref is not None:
        ((eval_dir if cfg.infer_orthography else solver_dir) / "reference_text.json").write_text(json.dumps(ref))
    params = {
        "seed": cfg.seed, "lm_order": cfg.lm_order, "restarts": cfg.restarts, "iters": cfg.iters,
        "t_start": cfg.t_start, "t_end": cfg.t_end, "null_runs": cfg.null_runs,
        "use_dividers": scfg.word_dividers,
        "orthography": "infer" if cfg.infer_orthography else scfg.orthography,
        "stability_threshold": cfg.stability_threshold, "convergence_tolerance": cfg.convergence_tolerance,
        "margin_threshold": cfg.margin_threshold, "alpha": cfg.alpha, "null_kind": cfg.null_kind,
        "decoy_runs": cfg.decoy_runs, "language_test": cfg.language_test, "reading_test": cfg.reading_test,
        "max_restarts": cfg.max_restarts or 3 * cfg.restarts,
        "margin_split": cfg.margin_split, "equivalence_tolerance": cfg.equivalence_tolerance,
        "spelling_search": cfg.spelling_search, "word_signs": cfg.word_signs,
        "null_pooled": cfg.null_pooled, "moves": cfg.moves,
        "matched_search": cfg.matched_search, "run_moves": cfg.run_moves,
        "convergence_nats": cfg.convergence_nats, "claim_stability": cfg.claim_stability,
        "rare_signs": cfg.rare_signs, "claim_probability": cfg.claim_probability,
        "claim_max_new_words": cfg.claim_max_new_words,
        "relative_new_words": cfg.relative_new_words, "sound_changes": cfg.sound_changes,
        "relative_max_new_words": cfg.relative_max_new_words,
        "spelling_choice": cfg.spelling_choice, "check_sound_changes": cfg.check_sound_changes,
        "shared_words_test": cfg.shared_words_test, "either_reading_test": cfg.either_reading_test,
        "min_settled_signs": cfg.min_settled_signs, "relative_claim_probability": cfg.relative_claim_probability,
        "fixed_choice_test": cfg.fixed_choice_test, "mistaken_own_sign": cfg.mistaken_own_sign,
        "mistaken_fixed_choice": cfg.mistaken_fixed_choice,
        "second_look": cfg.second_look,
    }
    if cfg.orthography_hypotheses:
        params["orthography_hypotheses"] = list(cfg.orthography_hypotheses)
    if cfg.first_look_hypotheses:
        params["first_look_hypotheses"] = list(cfg.first_look_hypotheses)
    (solver_dir / "params.json").write_text(json.dumps(params, indent=1))

    # --- evaluator side ------------------------------------------------------
    write_truth(eval_dir / "truth.json", truth_values, truth_kind,
                extra={"key": key, "language": bundle.truth.language, "correspondence": correspondence,
                       "unit_correspondence": units,
                       "sound_changes": sisters and [[c.name() for c in x.changes] for x in sisters],
                       "reference": cfg.reference, "spelling": tsp.to_dict() if tsp is not None else None})
    save_corpus(test, eval_dir / "test.json")
    (eval_dir / "split.json").write_text(json.dumps(split.to_dict(), indent=1))

    # --- run solver (sees solver_input only) --------------------------------
    out = solver_phase.run(solver_dir, res_dir)

    # --- evaluate ------------------------------------------------------------
    ev = Evaluator(eval_dir / "truth.json")
    val_counts = Counter(out["val_sign_counts"])
    dev_counts = Counter(out["dev_sign_counts"])
    all_counts = dev_counts + val_counts
    best = out["hypotheses"][0]["sign_values"]
    metrics = {
        "best_hypothesis": ev.sign_accuracy(best, all_counts, via_correspondence=True),
        "best_hypothesis_exact": ev.sign_accuracy(best, all_counts),
        "frequency_rank_baseline": ev.sign_accuracy({s: [u] for s, u in out["baseline_keys"]["frequency_rank"].items()},
                                                   all_counts, via_correspondence=True),
        "random_baseline": ev.sign_accuracy({s: [u] for s, u in out["baseline_keys"]["random"].items()}, all_counts,
                                            via_correspondence=True),
        "all_hypotheses": [{"id": h["hypothesis_id"], "status": h["status"],
                            "val_ll_per_event": h["scores"]["val_ll_per_event"],
                            **ev.sign_accuracy(h["sign_values"], all_counts, via_correspondence=True)}
                           for h in out["hypotheses"]],
    }
    stab = out["hypotheses"][0]["sign_stability"]
    if stab:
        corr = {s: bool(set(best[s]) & set().union(*(ev.counterparts(v) for v in ev.sign_values[s])))
                for s in best if ev.sign_kind.get(s) == "phonetic"}
        hi = [corr[s] for s in corr if stab[s] >= cfg.stability_threshold]
        lo = [corr[s] for s in corr if stab[s] < cfg.stability_threshold]
        metrics["stability_vs_accuracy"] = {
            "stable_signs": len(hi), "stable_accuracy": float(np.mean(hi)) if hi else None,
            "unstable_signs": len(lo), "unstable_accuracy": float(np.mean(lo)) if lo else None,
        }
    margins = out["sign_margins"]
    corr_all = {s: bool(set(best[s]) & set().union(*(ev.counterparts(v) for v in ev.sign_values[s])))
                for s in best if ev.sign_kind.get(s) == "phonetic"}
    under = set(out["underdetermined_signs"])
    det = [corr_all[s] for s in corr_all if s not in under]
    und = [corr_all[s] for s in corr_all if s in under]
    metrics["margin_vs_accuracy"] = {
        "determined_signs": len(det), "determined_accuracy": float(np.mean(det)) if det else None,
        "underdetermined_signs": len(und), "underdetermined_accuracy": float(np.mean(und)) if und else None,
    }
    true_h = "control" if cfg.control else _true_hypothesis(scfg)
    metrics["readings"] = _reading_metrics(out, ev, bundle.language, ref_lang, tsp, cfg, all_counts)
    metrics["by_count"] = _accuracy_by_count(out, ev, bundle.language, ref_lang, tsp, cfg, all_counts)
    metrics["word_signs"] = _word_sign_metrics(out, ev)
    metrics["search_vs_model"] = _search_vs_model(solver_dir, ev, best, eval_dir, out, true_h)
    if out.get("orthography_inference"):
        inf = out["orthography_inference"]
        metrics["orthography_inference"] = {"true": true_h, "chosen": inf["chosen_hypothesis"],
                                            "determined": inf["determined"],
                                            "none_of_these": inf.get("none_of_these"),
                                            "correct": None if (scfg.spelling is not None and "[" in true_h)
                                            else inf["chosen_hypothesis"] == (
                                                true_h if true_h in inf["totals"] else "none")}
    if cfg.evaluate_test:
        metrics["test_note"] = "test-set evaluation not yet implemented for this experiment type"

    record = {
        "config": cfg.to_dict(),
        "language_config": lcfg.to_dict(),
        "script_config": scfg.to_dict(),
        "environment": {"glyphognosis": __version__, "python": platform.python_version(), "numpy": np.__version__},
        "data": {"source_corpus_hash": corpus_hash(bundle.corpus), "dev_hash": corpus_hash(dev),
                 "val_hash": corpus_hash(val), "test_hash": corpus_hash(test),
                 "n_dev": len(split.dev), "n_val": len(split.val), "n_test": len(split.test),
                 "split_method": split.method, "n_signs": len(truth_values),
                 "n_phonetic_signs": sum(1 for k in truth_kind.values() if k == "phonetic")},
        "solver": {k: out.get(k) for k in ("scores", "null", "decoys", "vs_unknown_language", "shared_words", "settled_signs", "rests_on_older_test", "fixed_choice", "second_look", "orthography_inference", "spelling_name", "spelling_search", "mean_sign_stability", "restarts_converged", "underdetermined_signs", "margin_threshold", "verdict", "verdict_reason", "lm")},
        "metrics": metrics,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
    (res_dir / "metrics.json").write_text(json.dumps(record, indent=1, default=float))
    (res_dir / "report.md").write_text(render_report(record), encoding="utf-8")
    return record


def _true_hypothesis(scfg: Any) -> str:
    if scfg.spelling is not None:
        return Spelling.from_dict(scfg.spelling).name()
    return f"{scfg.orthography}/{scfg.coda}" if scfg.orthography == "syllabic_cv" else scfg.orthography


def solver_spelling(out: dict[str, Any], given: Spelling | None) -> Spelling | None:
    """The spelling the solver ended with: its own report (0.10 and later), else the named
    convention it chose, else the one it was given."""
    if out.get("spelling"):
        return Spelling.from_dict(out["spelling"])
    inf = out.get("orthography_inference")
    if inf:
        name = inf.get("chosen_hypothesis")
        if not name or name == "none":
            name = inf.get("totals_best_kind") and max(inf["totals"], key=inf["totals"].get)
        return Spelling.preset(name) if name else None
    return given


def reading_sets_accuracy(pred: dict[str, list[str]], ev: Evaluator, true_sp: Spelling | None,
                          sol_sp: Spelling | None, true_inv: tuple[list[str], list[str]],
                          ref_inv: tuple[list[str], list[str]], counts: Counter,
                          signs: set[str] | None = None) -> dict[str, Any]:
    """Sign accuracy that is fair across spellings that merge or lose sounds.

    Each value is expanded to the reference-stage syllables or letters it can stand for
    (``Spelling.readings``). A sign is right if the solver's set is non-empty and inside
    the true set: under-merging is not penalised, over-merging is (merging everything
    cannot make every sign right).
    """
    rows = {}
    for s, vals in pred.items():
        if ev.sign_kind.get(s) != "phonetic" or (signs is not None and s not in signs):
            continue
        tv = set()
        for v in ev.sign_values[s]:
            for c in ev.counterparts(v):
                tv |= true_sp.readings(c, *ref_inv) if true_sp else {c}
            if true_sp and not ev.related:
                tv |= true_sp.readings(v, *true_inv)
        pv = set()
        for v in vals:
            pv |= sol_sp.readings(v, *ref_inv) if sol_sp else {v}
        rows[s] = bool(pv) and pv <= tv
    tot = sum(counts.get(s, 0) for s in rows)
    return {"n_signs_evaluated": len(rows),
            "type_accuracy": float(np.mean(list(rows.values()))) if rows else float("nan"),
            "token_accuracy": (sum(counts.get(s, 0) for s in rows if rows[s]) / tot) if tot else float("nan")}


def _reading_metrics(out, ev, lang, ref_lang, tsp, cfg, counts) -> dict[str, Any]:
    if cfg.control or tsp is None:
        return {"applicable": False}
    sol = solver_spelling(out, tsp)
    best = out["hypotheses"][0]["sign_values"]
    under = set(out["underdetermined_signs"])
    inv = (list(lang.consonants), list(lang.vowels))
    rinv = (list(ref_lang.consonants), list(ref_lang.vowels))
    claimed = {s for s in best if s not in under}
    return {"applicable": True, "true_spelling": tsp.name(), "solver_spelling": sol.name() if sol else None,
            "all_signs": reading_sets_accuracy(best, ev, tsp, sol, inv, rinv, counts),
            "claimed_signs": reading_sets_accuracy(best, ev, tsp, sol, inv, rinv, counts, claimed)
            if claimed else {"n_signs_evaluated": 0}}


COUNT_BINS = (("1-2", 1, 2), ("3-5", 3, 5), ("6+", 6, float("inf")))


def _accuracy_by_count(out, ev, lang, ref_lang, tsp, cfg, counts) -> dict[str, Any] | None:
    """Sound signs, signs read right and claims, by the sign's number of tokens in dev and val."""
    if cfg.control or tsp is None:
        return None
    sol = solver_spelling(out, tsp)
    best = out["hypotheses"][0]["sign_values"]
    claimed = set(best) - set(out["underdetermined_signs"])
    none = bool((out.get("orthography_inference") or {}).get("none_of_these"))  # no spelling chosen: nothing is read
    inv = (list(lang.consonants), list(lang.vowels))
    rinv = (list(ref_lang.consonants), list(ref_lang.vowels))
    res = {}
    for name, lo, hi in COUNT_BINS:
        signs = {s for s in best if ev.sign_kind.get(s) == "phonetic" and lo <= counts.get(s, 0) <= hi}

        def right(sub: set[str]) -> int:
            if not sub or none:
                return 0
            return round(len(sub) * reading_sets_accuracy(best, ev, tsp, sol, inv, rinv, counts, sub)["type_accuracy"])
        res[name] = {"signs": len(signs), "right": right(signs), "claimed": len(signs & claimed),
                     "claimed_right": right(signs & claimed)}
    return res


def _word_sign_metrics(out: dict[str, Any], ev: Evaluator) -> dict[str, Any]:
    """How the solver treated true word-signs and true sound signs (evaluator side).

    A word-sign given a sound value and claimed is a false claim that the reading
    accuracy (sound signs only) cannot see, so it is counted here.
    """
    from ..decipher.substitution import WORD_SIGN

    best = out["hypotheses"][0]["sign_values"]
    under = set(out["underdetermined_signs"])
    is_w = lambda s: WORD_SIGN in best[s]
    logo = [s for s in best if ev.sign_kind.get(s) == "logogram"]
    sound = [s for s in best if ev.sign_kind.get(s) == "phonetic"]
    return {
        "true_word_signs": len(logo),
        "word_signs_read_as_word_sign": sum(is_w(s) for s in logo),
        "word_signs_claimed_as_word_sign": sum(is_w(s) and s not in under for s in logo),
        "word_signs_given_sound": sum(not is_w(s) for s in logo),
        "word_signs_claimed_with_sound": sum(not is_w(s) and s not in under for s in logo),
        "sound_signs_read_as_word_sign": sum(is_w(s) for s in sound),
        "sound_signs_claimed_as_word_sign": sum(is_w(s) and s not in under for s in sound),
        "other_signs_claimed": sum(s not in under for s in best
                                   if ev.sign_kind.get(s) not in ("logogram", "phonetic")),
    }


def _search_vs_model(solver_dir: Path, ev: Evaluator, best: dict[str, list[str]], eval_dir: Path | None = None,
                     sol: dict[str, Any] | None = None, true_orthography: str | None = None) -> dict[str, Any]:
    """Score the true key with the solver's own model (evaluator side only).

    true > found  -> search error: the model prefers the truth but search missed it.
    true <= found -> model error or observational equivalence: more search cannot help.
    """
    from ..decipher.lm import NgramLM
    from ..decipher.substitution import WORD_SIGN, CipherText, SubstitutionSolver
    from .solver_phase import reference_lm

    params = json.loads((solver_dir / "params.json").read_text())
    ref_path = solver_dir / "reference_text.json"
    if params.get("orthography") == "infer":
        inf = (sol or {}).get("orthography_inference") or {}
        if inf.get("chosen_hypothesis") != true_orthography:
            return {"applicable": False, "reason": "solver chose a different spelling convention"}
        ref_path = eval_dir / "reference_text.json"
    dev = CipherText.from_corpus(load_corpus(solver_dir / "dev.json"), params["use_dividers"])
    lm = reference_lm(json.loads(ref_path.read_text()), params)
    solver = SubstitutionSolver(lm, dev.signs(), word_signs=params.get("word_signs", False))
    nt = solver.table_for(dev)
    if ev.unit_correspondence is not None:
        return {"applicable": False, "reason": "sister language: a sign can have several right values"}
    if any(len(ev.sign_values.get(s, [])) != 1 for s in dev.signs()):
        return {"applicable": False, "reason": "some signs have several or no true values (polyvalence, controls)"}
    true_value = lambda s: (WORD_SIGN if solver.word_signs and ev.sign_kind.get(s) == "logogram"
                            else ev.corresponding(ev.sign_values[s][0]))
    true_map = {s: true_value(s) for s in dev.signs() if true_value(s) in solver.index}
    if ev.correspondence is None and "unrelated" in json.dumps(params.get("reference", {})):
        return {"applicable": False, "reason": "unrelated reference language"}
    if len(true_map) < len(dev.signs()) or not nt.events:
        return {"applicable": False, "reason": "some signs have no single phonetic value in the model"}
    if (sol or {}).get("search_key"):  # the key the search found, before rare signs were read again
        best = {s: [v] for s, v in sol["search_key"].items()}
    found = solver.score(solver.key_array({s: v[0] for s, v in best.items()}), nt) / nt.events
    true = solver.score(solver.key_array(true_map), nt) / nt.events
    return {"applicable": True, "true_key_dev_ll_per_event": true, "found_key_dev_ll_per_event": found,
            "gap_total_nats": (true - found) * nt.events,
            "diagnosis": ("search error" if true > found + 1e-6 else
                          "found the model optimum" if abs(true - found) <= 1e-6 else
                          "model error or observational equivalence")}


def _f(x: Any, nd: int = 3) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def render_report(r: dict[str, Any]) -> str:
    m, s, d = r["metrics"], r["solver"], r["data"]
    lines = [
        f"# Experiment report: {r['config']['name']}",
        "",
        f"**Verdict: {s['verdict']}.** {s['verdict_reason']}.",
        "",
        "## Setup",
        f"- Script: {r['script_config']['orthography']}, word dividers: {r['script_config']['word_dividers']}, "
        f"homophony p={r['script_config']['p_homophone']}, polyvalence p={r['script_config']['p_polyvalent']}, "
        f"logograms={r['script_config']['n_logograms']}, missing p={r['script_config']['p_missing']}",
        f"- Signs: {d['n_signs']} ({d['n_phonetic_signs']} phonetic). Inscriptions dev/val/test: "
        f"{d['n_dev']}/{d['n_val']}/{d['n_test']} ({d['split_method']})",
        f"- Reference LM: order {s['lm']['order']}, {s['lm']['units']} units, {s['lm']['train_tokens']} training tokens",
        f"- Seed {r['config']['seed']}; restarts {r['config']['restarts']} x {r['config']['iters']} iterations; "
        f"{r['config']['null_runs']} null runs",
        f"- Data hashes: dev `{d['dev_hash'][:12]}`, val `{d['val_hash'][:12]}`, test `{d['test_hash'][:12]}` (test untouched)",
        "",
        "## Held-out fit (validation, key fitted on dev only)",
        "| Key | val log-lik per event |",
        "|---|---|",
        f"| Annealed best | {_f(s['scores']['val_ll_per_event'])} |",
        f"| Frequency-rank baseline | {_f(s['scores']['freq_baseline_val_ll_per_event'])} |",
        f"| Random baseline | {_f(s['scores']['random_baseline_val_ll_per_event'])} |",
        f"| Null (shuffled cipher), mean of {len(s['null']['val_ll_per_event'])} | "
        f"{_f(float(np.mean(s['null']['val_ll_per_event'])) if s['null']['val_ll_per_event'] else None)} |",
        "",
        f"Decoy-language test: p = {_f(s['decoys']['p_value'])} over {len(s['decoys']['val_ll_per_event'])} decoys "
        f"(mean decoy val ll/event {_f(float(np.mean(s['decoys']['val_ll_per_event'])) if s['decoys']['val_ll_per_event'] else None)}).",
        "",
        f"Advantage over an unknown-language model of the signs: "
        f"{_f(s['vs_unknown_language'].get('advantage_per_event'))} nats per event "
        f"(95% interval {', '.join(_f(x) for x in s['vs_unknown_language'].get('ci95', [None, None]))}).",
        "",
        f"Empirical p vs null: {_f(s['null']['p_value'])}. Mean sign stability across restarts: "
        f"{_f(s['mean_sign_stability'])} among {s['restarts_converged']} restarts that reached the best score "
        "(agreement rate, not a probability).",
        "",
        "## Sign-value accuracy against isolated ground truth",
        "| Method | type accuracy | token accuracy | signs |",
        "|---|---|---|---|",
    ]
    for name, key in (("Annealed best", "best_hypothesis"), ("Frequency-rank", "frequency_rank_baseline"),
                      ("Random", "random_baseline")):
        a = m[key]
        lines.append(f"| {name} | {_f(a['type_accuracy'])} | {_f(a.get('token_accuracy'))} | {a['n_signs_evaluated']} |")
    if "stability_vs_accuracy" in m:
        sv = m["stability_vs_accuracy"]
        lines += ["", f"Stable signs: {sv['stable_signs']} (accuracy {_f(sv['stable_accuracy'])}); "
                      f"unstable signs: {sv['unstable_signs']} (accuracy {_f(sv['unstable_accuracy'])})."]
    mv = m["margin_vs_accuracy"]
    lines += ["", f"Signs whose value beats every alternative by at least {s['margin_threshold']} nats on held-out data "
                  "(none if the verdict is inconclusive): "
                  f"{mv['determined_signs']} (accuracy {_f(mv['determined_accuracy'])}). Underdetermined signs: "
                  f"{mv['underdetermined_signs']} (accuracy {_f(mv['underdetermined_accuracy'])})."]
    sv2 = m.get("search_vs_model", {})
    if sv2.get("applicable"):
        lines += ["", f"Diagnostic (evaluator side): the true key scores {_f(sv2['true_key_dev_ll_per_event'])} per event on dev "
                      f"vs {_f(sv2['found_key_dev_ll_per_event'])} for the found key "
                      f"({_f(sv2['gap_total_nats'], 1)} nats in total): {sv2['diagnosis']}."]
    eq = [h for h in m["all_hypotheses"] if h["status"] == "equivalent"]
    lines += ["", "## Competing hypotheses",
              f"{len(m['all_hypotheses'])} distinct keys from restarts; {len(eq)} are observationally "
              "equivalent to the best on held-out data (within tolerance).", "",
              "| id | status | val ll/event | type acc |", "|---|---|---|---|"]
    for h in m["all_hypotheses"]:
        lines.append(f"| {h['id']} | {h['status']} | {_f(h['val_ll_per_event'])} | {_f(h['type_accuracy'])} |")
    lines += ["", "## Limitations",
              "- Synthetic language and script; success here does not transfer automatically to historical corpora.",
              "- One value per sign: polyvalent signs, logograms and numerals are forced onto one unit.",
              "- Script type and spelling convention were given (blind level 1); they were not inferred.",
              "- Predictive consistency with a reference language does not by itself establish a reading.",
              "", f"_Elapsed {r['elapsed_seconds']} s; glyphognosis {r['environment']['glyphognosis']}, "
                  f"python {r['environment']['python']}, numpy {r['environment']['numpy']}._", ""]
    return "\n".join(lines)
