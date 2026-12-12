"""Headless command-line interface.

    glyphognosis validate CORPUS
    glyphognosis convert IN OUT            (.json / .jsonl / .txt in; .json or .txt out)
    glyphognosis stats CORPUS [--baselines N] [--seed S]
    glyphognosis repeats CORPUS [--min-len 2] [--min-inscriptions 2]
    glyphognosis synth OUT_DIR [--seed S] [--n N] [--orthography ...] [--control KIND]
    glyphognosis blind CORPUS OUT_DIR [--seed S]
    glyphognosis experiment RUN_DIR [--config config.json] [--seed S] [overrides]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .corpus.io import load_corpus, load_text, save_corpus, sequence_to_text, validate
from .corpus.transform import blind
from .stats import baselines, core


def _load(path: str):
    p = Path(path)
    if p.suffix == ".txt":
        return load_text(p.read_text(encoding="utf-8"), corpus_id=p.stem)
    return load_corpus(p)


def _dump(obj) -> None:
    json.dump(obj, sys.stdout, indent=1, default=float, ensure_ascii=False)
    sys.stdout.write("\n")


def cmd_validate(a) -> int:
    rep = validate(_load(a.corpus))
    _dump(rep.to_dict())
    return 0 if rep.ok else 1


def cmd_convert(a) -> int:
    c = _load(a.input)
    out = Path(a.output)
    if out.suffix == ".txt":
        out.write_text("\n".join(f"{i.inscription_id}\t{sequence_to_text(i)}" for i in c.inscriptions) + "\n",
                       encoding="utf-8")
    else:
        save_corpus(c, out)
    return 0


def cmd_stats(a) -> int:
    seqs = _load(a.corpus).sequences(include_uncertain=not a.certain_only)
    out = {"summary": core.summary(seqs, max_n=a.max_n)}
    pt, lo, hi = core.bootstrap_ci(seqs, lambda s: core.conditional_entropy(s, 1), n_boot=a.bootstrap, seed=a.seed)
    out["H_cond_1_bootstrap"] = {"point": pt, "ci95": [lo, hi], "resamples": a.bootstrap, "unit": "inscription"}
    if a.baselines:
        stats = {"H_cond_1": lambda s: core.conditional_entropy(s, 1), "adjacent_MI": core.adjacent_mutual_information}
        comp = {name: baselines.compare_to_baselines(seqs, f, n=a.baselines, seed=a.seed) for name, f in stats.items()}
        flat = {f"{n}/{k}": v["p_two_sided"] for n, d in comp.items() for k, v in d.items()}
        adj = baselines.stepdown_adjust(flat)
        for n, d in comp.items():
            for k, v in d.items():
                v["p_adjusted"] = adj[f"{n}/{k}"]
        out["baselines"] = comp
    out["positional"] = core.positional_profile(seqs)
    _dump(out)
    return 0


def cmd_repeats(a) -> int:
    seqs = _load(a.corpus).sequences()
    _dump(core.repeated_sequences(seqs, min_len=a.min_len, max_len=a.max_len,
                                  min_inscriptions=a.min_inscriptions))
    return 0


def cmd_synth(a) -> int:
    from .synth.language import LanguageConfig
    from .synth.script import ScriptConfig, control_corpus, generate

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.control:
        c = control_corpus(a.control, a.n, a.n_signs, a.seed)
        save_corpus(c, out / "corpus.json")
        return 0
    b = generate(LanguageConfig(seed=a.seed), ScriptConfig(seed=a.seed, orthography=a.orthography,
                                                           word_dividers=not a.no_dividers,
                                                           p_homophone=a.homophony), a.n)
    save_corpus(b.corpus, out / "corpus.json")
    (out / "TRUTH_do_not_give_to_solvers.json").write_text(json.dumps(b.truth.to_dict(), indent=1))
    return 0


def cmd_blind(a) -> int:
    c = _load(a.corpus)
    bl, key = blind(c, seed=a.seed)
    out = Path(a.out_dir)
    (out / "solver").mkdir(parents=True, exist_ok=True)
    (out / "evaluator").mkdir(parents=True, exist_ok=True)
    save_corpus(bl, out / "solver" / "corpus.json")
    (out / "evaluator" / "key.json").write_text(json.dumps(key, indent=1))
    return 0


def cmd_experiment(a) -> int:
    from .experiments.runner import ExperimentConfig, run_experiment

    d = json.loads(Path(a.config).read_text()) if a.config else {}
    for k in ("seed", "n_inscriptions", "restarts", "iters", "null_runs"):
        v = getattr(a, k)
        if v is not None:
            d[k] = v
    if a.orthography:
        d.setdefault("script", {})["orthography"] = a.orthography
    if a.control:
        d["control"] = a.control
    if a.infer_orthography:
        d["infer_orthography"] = True
    rec = run_experiment(ExperimentConfig.from_dict(d), a.run_dir)
    print((Path(a.run_dir) / "results" / "report.md").read_text())
    return 0 if rec["solver"]["verdict"] else 1


def cmd_classify(a) -> int:
    from .classify.features import features
    from .classify.model import ScriptTypeModel

    feat = features(_load(a.corpus))
    out = ScriptTypeModel.load(a.model).classify(feat)
    out["features"] = feat
    _dump(out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="glyphognosis", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("validate"); s.add_argument("corpus"); s.set_defaults(fn=cmd_validate)
    s = sub.add_parser("convert"); s.add_argument("input"); s.add_argument("output"); s.set_defaults(fn=cmd_convert)

    s = sub.add_parser("stats"); s.add_argument("corpus")
    s.add_argument("--baselines", type=int, default=0, help="surrogates per baseline (0 = skip)")
    s.add_argument("--bootstrap", type=int, default=200)
    s.add_argument("--max-n", type=int, default=3)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--certain-only", action="store_true")
    s.set_defaults(fn=cmd_stats)

    s = sub.add_parser("repeats"); s.add_argument("corpus")
    s.add_argument("--min-len", type=int, default=2); s.add_argument("--max-len", type=int, default=8)
    s.add_argument("--min-inscriptions", type=int, default=2)
    s.set_defaults(fn=cmd_repeats)

    s = sub.add_parser("synth"); s.add_argument("out_dir")
    s.add_argument("--seed", type=int, default=0); s.add_argument("--n", type=int, default=500)
    s.add_argument("--orthography", default="alphabetic",
                   choices=["alphabetic", "abjad", "syllabic_cv", "logographic"])
    s.add_argument("--no-dividers", action="store_true"); s.add_argument("--homophony", type=float, default=0.0)
    s.add_argument("--control", choices=["iid_powerlaw", "chain_random", "slots"])
    s.add_argument("--n-signs", type=int, default=25)
    s.set_defaults(fn=cmd_synth)

    s = sub.add_parser("blind"); s.add_argument("corpus"); s.add_argument("out_dir")
    s.add_argument("--seed", type=int, default=0); s.set_defaults(fn=cmd_blind)

    s = sub.add_parser("experiment"); s.add_argument("run_dir"); s.add_argument("--config")
    for k in ("seed", "n_inscriptions", "restarts", "iters", "null_runs"):
        s.add_argument(f"--{k.replace('_', '-')}", dest=k, type=int)
    s.add_argument("--orthography", choices=["alphabetic", "abjad", "syllabic_cv"])
    s.add_argument("--control", choices=["iid_powerlaw", "chain_random", "slots"])
    s.add_argument("--infer-orthography", action="store_true",
                   help="withhold the spelling convention; the solver must choose it")
    s.set_defaults(fn=cmd_experiment)

    s = sub.add_parser("classify", help="estimate the script type of a corpus (no language needed)")
    s.add_argument("corpus"); s.add_argument("--model", help="model file (default: bundled model)")
    s.set_defaults(fn=cmd_classify)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
