"""Frozen test sets: fixed before a change, evaluated once, every row reported.

    python benchmarks/frozen.py draw spelling-families-v1      # write a new set (refuses to overwrite)
    python benchmarks/frozen.py register spelling-families-v1  # record its SHA-256 in REGISTRY.json
    python benchmarks/frozen.py run spelling-families-v1 OUT [--workers 4] [--label before]

Rules (see docs/EVALUATION.md):

* a set is drawn and registered (committed) *before* the change it will judge;
* ``run`` refuses a set whose bytes no longer match the registered hash, so a
  set cannot be edited after the fact;
* ``run`` writes every case, including failures and crashes, to OUT; the
  pass rule of each case is part of the frozen file, not of this script;
* seeds of frozen sets come from a range (900000 and up) that development,
  sweeps and unit tests never use. Tuning on a frozen set's cases makes it
  spent: draw a new one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent / "frozen"
REGISTRY = HERE / "REGISTRY.json"
HELD_OUT_SEED_BASE = 900000


# ---------------------------------------------------------------------------
# drawing sets
# ---------------------------------------------------------------------------

LANGUAGE = {"syllable_shapes": {"CV": 0.55, "CVC": 0.3, "V": 0.15}}


def _random_spelling(rng: random.Random, kind: str, consonants: list[str], vowels: list[str]) -> dict:
    """A random point of the general spelling family. Every dimension is drawn
    independently; nothing is modelled on any particular script."""
    from glyphognosis.spelling import Spelling

    sound: dict[str, str] = {}
    pool = consonants[:]
    rng.shuffle(pool)
    for _ in range(rng.choice([0, 1, 1, 2, 3])):  # mergers of two consonants
        if len(pool) < 2:
            break
        a, b = pool.pop(), pool.pop()
        sound[a] = b
    if rng.random() < 0.3 and len(vowels) > 3:  # a vowel merger
        a, b = rng.sample(vowels, 2)
        sound[a] = b
    if rng.random() < 0.4 and pool:  # a lost consonant
        sound[pool.pop()] = ""
    kw: dict = {"kind": kind, "sound_map": tuple(sound.items())}
    if kind == "syllabic_cv":
        kw["drop_before_consonant"] = frozenset(c for c in consonants if rng.random() < 0.5)
        kw["final"] = rng.choice(["drop", "echo"])
        kw["geminate_once"] = rng.random() < 0.5
        kw["drop_offglides"] = frozenset(v for v in vowels if rng.random() < 0.2)
        if rng.random() < 0.4:
            v = rng.choice(vowels)
            kw["hiatus_glides"] = ((v, rng.choice(consonants)),)
    return Spelling(**kw).to_dict()


def draw_spelling_families_v1() -> dict:
    from glyphognosis.spelling import Spelling
    from glyphognosis.synth.language import LanguageConfig, SyntheticLanguage

    rng = random.Random("frozen-spelling-families-v1")
    seeds = iter(range(HELD_OUT_SEED_BASE + 1000, HELD_OUT_SEED_BASE + 2000))
    cases = []

    def lang_of(seed: int) -> SyntheticLanguage:
        return SyntheticLanguage(LanguageConfig(seed=seed, **LANGUAGE))

    for name in ("alphabetic", "abjad", "syllabic_cv/drop", "syllabic_cv/echo"):
        s = next(seeds)
        cases.append({"id": f"P-{name.replace('/', '-')}", "group": "named convention", "seed": s,
                      "script": {"spelling": Spelling.preset(name).to_dict()}, "expect": "read"})
    for i in range(7):
        s = next(seeds)
        L = lang_of(s)
        cases.append({"id": f"F{i + 1}-syllabic", "group": "family draw", "seed": s,
                      "script": {"spelling": _random_spelling(rng, "syllabic_cv", L.consonants, L.vowels)},
                      "expect": "read"})
    for kind in ("alphabetic", "abjad"):
        s = next(seeds)
        L = lang_of(s)
        sp = _random_spelling(rng, kind, L.consonants, L.vowels)
        if not sp["sound_map"]:
            a, b = rng.sample(L.consonants, 2)
            sp["sound_map"] = {a: b}
        cases.append({"id": f"F-{kind}", "group": "family draw", "seed": s, "script": {"spelling": sp},
                      "expect": "read"})
    s = next(seeds)
    L = lang_of(s)
    cases.append({"id": "N-unrelated", "group": "negative", "seed": s, "reference": {"unrelated": True},
                  "script": {"spelling": _random_spelling(rng, "syllabic_cv", L.consonants, L.vowels)},
                  "expect": "no_claims"})
    for ctl in ("iid_powerlaw", "slots"):
        cases.append({"id": f"N-control-{ctl}", "group": "negative", "seed": next(seeds), "control": ctl,
                      "script": {"orthography": "syllabic_cv"}, "expect": "no_claims"})
    cases.append({"id": "N-word-signs", "group": "negative", "seed": next(seeds),
                  "script": {"orthography": "logographic"}, "expect": "no_claims"})
    return {
        "name": "spelling-families-v1",
        "frozen_on": "2026-12-16",
        "purpose": "Does the decoder read scripts whose spelling it was not told, when the spelling is a "
                   "random point of the general family (coda handling, doubled consonants, vowel sequences, "
                   "mergers and lost sounds), and does it still refuse wrong languages and non-language?",
        "defaults": {"n_inscriptions": 600, "n_reference_texts": 3000, "restarts": 4, "iters": 50000,
                     "null_runs": 19, "decoy_runs": 19, "infer_orthography": True, "language": LANGUAGE},
        "pass_rules": {
            "read": "verdict is not inconclusive, at least 80% of sound signs are read right (readings "
                    "expanded through each side's sound changes; over-merging counts as wrong), and claimed "
                    "signs are at least 95% right",
            "no_claims": "no sign value is claimed and the verdict is not consistent",
        },
        "cases": cases,
    }


def draw_spelling_families_v2() -> dict:
    """Second set, drawn after the first held-out real-corpus failure: same kinds of positive
    cases on new seeds, and more wrong-language cases, one of them on a large corpus (the real
    failure was a wrong reading accepted on a large corpus)."""
    from glyphognosis.spelling import Spelling
    from glyphognosis.synth.language import LanguageConfig, SyntheticLanguage

    rng = random.Random("frozen-spelling-families-v2")
    seeds = iter(range(HELD_OUT_SEED_BASE + 2000, HELD_OUT_SEED_BASE + 3000))
    lang_of = lambda seed: SyntheticLanguage(LanguageConfig(seed=seed, **LANGUAGE))
    cases = []
    for name in ("alphabetic", "abjad", "syllabic_cv/drop", "syllabic_cv/echo"):
        cases.append({"id": f"P-{name.replace('/', '-')}", "group": "named convention", "seed": next(seeds),
                      "script": {"spelling": Spelling.preset(name).to_dict()}, "expect": "read"})
    for i in range(7):
        s = next(seeds)
        L = lang_of(s)
        cases.append({"id": f"F{i + 1}-syllabic", "group": "family draw", "seed": s,
                      "script": {"spelling": _random_spelling(rng, "syllabic_cv", L.consonants, L.vowels)},
                      "expect": "read"})
    for kind in ("alphabetic", "abjad"):
        s = next(seeds)
        L = lang_of(s)
        sp = _random_spelling(rng, kind, L.consonants, L.vowels)
        if not sp["sound_map"]:
            a, b = rng.sample(L.consonants, 2)
            sp["sound_map"] = {a: b}
        cases.append({"id": f"F-{kind}", "group": "family draw", "seed": s, "script": {"spelling": sp},
                      "expect": "read"})
    for i, n in enumerate((600, 600, 2000)):
        s = next(seeds)
        L = lang_of(s)
        c = {"id": f"N-unrelated-{i + 1}" + ("-large" if n > 600 else ""), "group": "negative", "seed": s,
             "reference": {"unrelated": True},
             "script": {"spelling": _random_spelling(rng, "syllabic_cv", L.consonants, L.vowels)},
             "expect": "no_claims"}
        if n != 600:
            c["overrides"] = {"n_inscriptions": n}
        cases.append(c)
    for ctl in ("iid_powerlaw", "chain_random", "slots"):
        cases.append({"id": f"N-control-{ctl}", "group": "negative", "seed": next(seeds), "control": ctl,
                      "script": {"orthography": "syllabic_cv"}, "expect": "no_claims"})
    cases.append({"id": "N-word-signs", "group": "negative", "seed": next(seeds),
                  "script": {"orthography": "logographic"}, "expect": "no_claims"})
    spec = draw_spelling_families_v1()
    spec.update(name="spelling-families-v2", frozen_on="2026-12-17", cases=cases)
    return spec


DRAWERS = {"spelling-families-v1": draw_spelling_families_v1, "spelling-families-v2": draw_spelling_families_v2}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_registry() -> dict:
    return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}


# ---------------------------------------------------------------------------
# running sets
# ---------------------------------------------------------------------------

def judge(rule: str, row: dict) -> bool:
    if row.get("error"):
        return False
    if rule == "read":
        ra, ca = row["reading_accuracy"], row["claimed_accuracy"]
        return (row["verdict"] != "inconclusive" and ra is not None and ra >= 0.8
                and (row["claimed"] == 0 or (ca is not None and ca >= 0.95)))
    if rule == "complete":
        return row["verdict"] == "consistent" and row["claimed"] > 0 and judge("read", row)
    if rule == "no_claims":
        return row["claimed"] == 0 and row["verdict"] != "consistent"
    raise ValueError(rule)


def run_case(args: tuple[dict, dict, str]) -> dict:
    case, defaults, out = args
    from glyphognosis.experiments.runner import ExperimentConfig, run_experiment

    d = {**defaults, **case.get("overrides", {})}
    lang = dict(d.pop("language", {}))
    cfg = ExperimentConfig(name=case["id"], seed=case["seed"], language=lang, script=dict(case.get("script", {})),
                           reference=dict(case.get("reference", {})), control=case.get("control"), **d)
    row = {"id": case["id"], "group": case["group"], "expect": case["expect"]}
    try:
        r = run_experiment(cfg, Path(out) / "runs" / case["id"])
        m, s = r["metrics"], r["solver"]
        rd = m.get("readings", {})
        sol = json.loads((Path(out) / "runs" / case["id"] / "results" / "solver_output.json").read_text())
        n_claimed = len(sol["hypotheses"][0]["sign_values"]) - len(sol["underdetermined_signs"])
        inf = s.get("orthography_inference") or {}
        row.update(
            verdict=s["verdict"], reason=s["verdict_reason"],
            true_spelling=rd.get("true_spelling"), solver_spelling=rd.get("solver_spelling"),
            chosen=inf.get("chosen_hypothesis"),
            reading_accuracy=rd.get("all_signs", {}).get("type_accuracy") if rd.get("applicable") else None,
            reading_token_accuracy=rd.get("all_signs", {}).get("token_accuracy") if rd.get("applicable") else None,
            claimed=n_claimed,
            claimed_accuracy=rd.get("claimed_signs", {}).get("type_accuracy") if rd.get("applicable") else None,
            exact_accuracy=m["best_hypothesis_exact"].get("type_accuracy"),
            p_null=s["null"].get("p_value"), p_decoy=s["decoys"].get("p_value"),
            minutes=r["elapsed_seconds"] / 60)
    except Exception as e:  # a crash is a failure and is reported like one
        row.update(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-2000:],
                   verdict="error", claimed=0)
    row["passed"] = judge(case["expect"], row)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("draw")
    a1.add_argument("name")
    a2 = sub.add_parser("register")
    a2.add_argument("name")
    a3 = sub.add_parser("run")
    a3.add_argument("name")
    a3.add_argument("out")
    a3.add_argument("--workers", type=int, default=4)
    a3.add_argument("--label", default="")
    a = ap.parse_args()
    path = HERE / f"{a.name}.json"
    if a.cmd == "draw":
        if path.exists():
            raise SystemExit(f"{path} exists: frozen sets are never redrawn; draw a new name")
        HERE.mkdir(exist_ok=True)
        path.write_text(json.dumps(DRAWERS[a.name](), indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {path}")
    elif a.cmd == "register":
        reg = load_registry()
        if a.name in reg:
            raise SystemExit(f"{a.name} is already registered")
        reg[a.name] = {"sha256": sha256(path), "file": path.name}
        REGISTRY.write_text(json.dumps(reg, indent=1) + "\n")
        print(f"registered {a.name} {reg[a.name]['sha256']}")
    else:
        reg = load_registry()
        if a.name not in reg:
            raise SystemExit(f"{a.name} is not registered: register (and commit) it before running")
        if sha256(path) != reg[a.name]["sha256"]:
            raise SystemExit(f"{path} does not match its registered hash: frozen sets cannot be edited")
        spec = json.loads(path.read_text())
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        try:
            commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                    cwd=Path(__file__).parent).stdout.strip()
        except OSError:
            commit = "unknown"
        jobs = [(c, spec["defaults"], str(out)) for c in spec["cases"]]
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(run_case, jobs))
        import glyphognosis
        result = {"set": a.name, "sha256": reg[a.name]["sha256"], "label": a.label, "commit": commit,
                  "version": glyphognosis.__version__, "rows": rows,
                  "passed": sum(r["passed"] for r in rows), "total": len(rows)}
        (out / "result.json").write_text(json.dumps(result, indent=1, default=float))
        f = lambda x: "n/a" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))
        lines = [f"Set `{a.name}` ({reg[a.name]['sha256'][:12]}), code {commit} ({glyphognosis.__version__}): "
                 f"{result['passed']} of {result['total']} cases pass.", "",
                 "| case | expected | passed | verdict | spelling found | reading accuracy (type / token) "
                 "| signs claimed (accuracy) |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['id']} | {r['expect']} | {'yes' if r['passed'] else '**no**'} | {r['verdict']} | "
                         f"{f(r.get('solver_spelling') or r.get('chosen'))} | {f(r.get('reading_accuracy'))} / "
                         f"{f(r.get('reading_token_accuracy'))} | {r.get('claimed', 0)} "
                         f"({f(r.get('claimed_accuracy'))}) |")
        (out / "result.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
