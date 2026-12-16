"""First tests on real, already-deciphered corpora (local data only).

    python benchmarks/real_scripts.py data/real/manifest.json data/real/results [--only classify|decipher]

Everything this reads and writes stays under the git-ignored data/ folder.
Corpora are reported under the neutral labels given in the manifest; source
names and texts never appear in the output tables.

Manifest (JSON):

    {
      "corpora": [
        {"label": "A", "known_type": "logosyllabic", "format": "transliteration",
         "path": "data/real/a.tsv"},
        {"label": "B", "known_type": "alphabetic", "format": "plain",
         "path": "data/real/b.txt", "options": {"dividers": true}},
        ...
      ],
      "references": {
        "R1": {"format": "letters", "path": "data/real/r1.txt"},
        "R2": {"format": "greek_phonemes", "path": "data/real/r2.txt"},
        "R3": {"format": "greek_phonemes", "path": "data/real/r2.txt",
               "options": {"long_digraphs": true, "split_doubles": true, "merge": {"l": "r", "F": "p"}}}
      },
      "decipher": [
        {"label": "B-vs-R1", "cipher": "B", "reference": "R1", "max_inscriptions": 600},
        {"label": "A-vs-R2", "cipher": "A", "reference": "R2",
         "drop_readings": "[A-Z#].*", "consonant_equivalents": {"r": ["r", "l"]},
         "convention": "syllabic_cv/drop"},   # optional: give the spelling instead of inferring it
        {"label": "A-vs-R3", "cipher": "A", "reference": "R3", "convention": "syllabic_cv/cluster",
         "spelling": {"cluster_drop": ["l", "r", "m", "n", "s"], "offglides": ["i"],
                      "glides": {"i": "j", "u": "w"}}}
      ]
    }

Formats:
- "transliteration": UTF-8 TSV, one text per line, "<id>\\t<transliteration>".
  Words separated by spaces, signs within a word by hyphens; "[ ]" restored
  (treated as lost), "•" lost sign, underdot or "?" uncertain; uppercase
  tokens are word signs; digits are numbers (written as additive numeral signs).
- "plain": UTF-8 running text in its own script; every letter is a sign.
  options: dividers (spaces are word dividers; false for scripts written
  without spaces), remove_marks (drop vowel points / accents), keep (Unicode
  categories kept, default letters), words_per_inscription,
  chars_per_inscription, lowercase.
- references: "letters" (running text; words of letters, marks removed) or
  "greek_phonemes" (Greek text; phonemes, spelling convention withheld). Optional
  "options" are passed to greek_phonemes (long_digraphs, split_doubles, merge).
- decipher "spelling": extra arguments for the given convention (see
  glyphognosis.spelling.to_units: cluster_drop, offglides, glides), used with
  "syllabic_cv/cluster".
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from glyphognosis.classify.features import features
from glyphognosis.classify.model import ScriptTypeModel
from glyphognosis.corpus.importers import (GREEK_VOWELS, from_plain_text, from_transliteration, greek_phonemes,
                                           words_as_units)
from glyphognosis.corpus.schema import Corpus
from glyphognosis.experiments.real import RealExperimentConfig, run_real_experiment
from glyphognosis.spelling import to_units

LABEL_OF = {"syllabic_cv": "syllabic"}


def load_corpus_entry(e: dict) -> tuple[Corpus, dict[str, str]]:
    path = Path(e["path"])
    opts = e.get("options", {})
    if e["format"] == "transliteration":
        rows = [ln.split("\t", 1) for ln in path.read_text(encoding="utf-8").splitlines() if "\t" in ln]
        return from_transliteration(((i.strip(), t) for i, t in rows), corpus_id=e["label"],
                                    numerals=opts.get("numerals", True))
    if e["format"] == "plain":
        return from_plain_text(path.read_text(encoding="utf-8"), corpus_id=e["label"], **opts)
    raise ValueError(f"unknown format {e['format']!r}")


def drop_readings(corpus: Corpus, key: dict[str, str], pattern: str) -> tuple[Corpus, dict[str, str]]:
    """Remove signs whose reading matches ``pattern`` (e.g. word signs and numerals that a
    reader would set apart by their form). Applied before blinding; reported."""
    rx = re.compile(pattern)
    drop = {s for s, v in key.items() if rx.fullmatch(v)}
    for ins in corpus.inscriptions:
        for seg in ins.segments:
            seg.tokens = [t for t in seg.tokens if t.sign not in drop]
        ins.segments = [g for g in ins.segments if g.tokens]
    corpus.inscriptions = [i for i in corpus.inscriptions if i.segments]
    return corpus, {s: v for s, v in key.items() if s not in drop}


def take(corpus: Corpus, n: int, seed: int) -> Corpus:
    if n >= len(corpus.inscriptions):
        return corpus
    rng = random.Random(seed)
    keep = sorted(rng.sample(range(len(corpus.inscriptions)), n))
    return Corpus(corpus.corpus_id, [corpus.inscriptions[i] for i in keep], catalogue=corpus.catalogue)


def classify_all(manifest: dict, out: Path) -> list[dict]:
    model = ScriptTypeModel.load()
    rows = []
    for e in manifest["corpora"]:
        corpus, key = load_corpus_entry(e)
        for n in e.get("sizes", [25, 100, 400, None]):
            c = corpus if n is None else take(corpus, n, seed=1)
            if n is not None and n > len(corpus.inscriptions):
                continue
            r = model.classify(features(c))
            toks = sum(len(q) for q in c.sequences())
            rows.append({"label": e["label"], "known_type": e["known_type"], "inscriptions": len(c.inscriptions),
                         "sign_tokens": toks, "sign_types": len({s for q in c.sequences() for s in q if s}),
                         "decision": r["decision"], "best": r["best"],
                         "p_best": r["probabilities"][r["best"]],
                         "p_true": r["probabilities"].get(LABEL_OF.get(e["known_type"], e["known_type"])),
                         "familiar": r.get("familiar"), "candidates": r.get("candidates")})
    lines = ["| corpus | true type | inscriptions | sign tokens | sign types | answer | top guess (p) | p(true type) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ans = r["decision"] if r["decision"] != "undetermined" else (
            "undetermined" + ("" if r["familiar"] is not False else " (unfamiliar)"))
        lines.append(f"| {r['label']} | {r['known_type']} | {r['inscriptions']} | {r['sign_tokens']} | "
                     f"{r['sign_types']} | {ans} | {r['best']} ({r['p_best']:.2f}) | "
                     f"{'n/a' if r['p_true'] is None else format(r['p_true'], '.2f')} |")
    (out / "classify.json").write_text(json.dumps(rows, indent=1))
    (out / "classify.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rows


def load_reference(r: dict) -> dict:
    text = Path(r["path"]).read_text(encoding="utf-8")
    if r["format"] == "letters":
        return {"units": words_as_units(text)}
    if r["format"] == "greek_phonemes":
        return {"phonemes": greek_phonemes(text, **r.get("options", {})), "vowels": GREEK_VOWELS}
    raise ValueError(f"unknown reference format {r['format']!r}")


def decipher_all(manifest: dict, out: Path) -> list[dict]:
    corpora = {e["label"]: e for e in manifest["corpora"]}
    rows = []
    for d in manifest.get("decipher", []):
        corpus, key = load_corpus_entry(corpora[d["cipher"]])
        if d.get("drop_readings"):
            corpus, key = drop_readings(corpus, key, d["drop_readings"])
        if d.get("max_inscriptions"):
            corpus = take(corpus, d["max_inscriptions"], seed=2)
        ref = load_reference(manifest["references"][d["reference"]])
        if d.get("convention") and "phonemes" in ref:
            # Spelling convention given instead of inferred (e.g. "syllabic_cv/drop"): tests the
            # search on its own, apart from convention choice.
            kind, _, coda = d["convention"].partition("/")
            vowels = set(ref["vowels"])
            extra = d.get("spelling", {})
            ref = {"units": [[u for u in (to_units(w, kind, vowels.__contains__, coda=coda or "drop", **extra)
                                          for w in t) if u] for t in ref["phonemes"]]}
        cfg = RealExperimentConfig(name=d["label"], seed=d.get("seed", 0),
                                   consonant_equivalents=d.get("consonant_equivalents", {}),
                                   **{k: d[k] for k in ("restarts", "iters", "null_runs", "decoy_runs", "phonetic_pattern",
                                                        "max_restarts") if k in d})
        rec = run_real_experiment(corpus, key, ref, cfg, out / "runs" / d["label"])
        m = rec["metrics"]
        inf = rec["solver"].get("orthography_inference") or {}
        rows.append({"label": d["label"], "verdict": rec["solver"]["verdict"],
                     "reason": rec["solver"]["verdict_reason"], "p_null": rec["p_null"], "p_decoy": rec["p_decoy"],
                     "convention": inf.get("chosen_hypothesis") or (d.get("convention", "given") + " (given)"),
                     "accuracy": m["best_hypothesis"].get("type_accuracy"),
                     "token_accuracy": m["best_hypothesis"].get("token_accuracy"),
                     "baseline": m["frequency_rank_baseline"].get("type_accuracy"),
                     "claimed": m["claimed_signs"].get("n_signs_evaluated", 0),
                     "claimed_accuracy": m["claimed_signs"].get("type_accuracy"),
                     "phonetic_signs": rec["data"]["phonetic_sign_types"],
                     "inscriptions": rec["data"]["inscriptions"], "minutes": rec["elapsed_seconds"] / 60})
    f = lambda x: "n/a" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))
    lines = ["| run | inscriptions | sound signs | verdict | p null | p decoy | convention | accuracy (type / token) "
             "| frequency baseline | signs claimed (accuracy) |", "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['label']} | {r['inscriptions']} | {r['phonetic_signs']} | {r['verdict']} | {f(r['p_null'])} | "
              f"{f(r['p_decoy'])} | {f(r['convention'])} | {f(r['accuracy'])} / {f(r['token_accuracy'])} | "
              f"{f(r['baseline'])} | {r['claimed']} ({f(r['claimed_accuracy'])}) |" for r in rows]
    (out / "decipher.json").write_text(json.dumps(rows, indent=1))
    (out / "decipher.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--only", choices=["classify", "decipher"])
    a = ap.parse_args()
    if not Path(a.out).resolve().is_relative_to(Path("data").resolve()):
        raise SystemExit("write results under data/ (git-ignored): real corpora must stay local")
    manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.only in (None, "classify"):
        classify_all(manifest, out)
    if a.only in (None, "decipher"):
        decipher_all(manifest, out)


if __name__ == "__main__":
    main()
