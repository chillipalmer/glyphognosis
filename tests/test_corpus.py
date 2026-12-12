import json

import pytest

from glyphognosis.corpus.io import (corpus_hash, exact_duplicates, load_corpus, load_jsonl, load_text,
                                    near_duplicate_groups, save_corpus, sequence_to_text, validate)
from glyphognosis.corpus.schema import Corpus, Inscription, Segment, SignToken, TokenStatus
from glyphognosis.corpus.transform import blind, grouped_split, neutral_relabel


def rich_corpus() -> Corpus:
    data = {
        "corpus_id": "c1",
        "provenance": {"source": "test fixture", "license": "CC0-1.0"},
        "catalogue": [{"sign_id": "A"}, {"sign_id": "B"}, {"sign_id": "C", "allograph_of": "A"},
                      {"sign_id": "D", "custom_field": [1, 2]}],
        "inscriptions": [
            {"inscription_id": "I1", "corpus_id": "c1", "original_transcription": "a b ? c",
             "reading_direction": "rtl", "date_range": [-1400, -1200], "site": "site-1",
             "segments": [
                 {"kind": "word", "tokens": ["A", {"sign": "B", "status": "uncertain", "alternatives": ["D"]}],
                  "divider_after": True},
                 {"kind": "block", "children": [
                     {"kind": "sub", "tokens": [{"sign": None, "status": "missing"}]},
                     {"kind": "sub", "tokens": [{"sign": "C", "status": "damaged",
                                                 "bbox": {"x": 1, "y": 2, "w": 3, "h": 4}}]}],
                  "reading_order": [1, 0]},
             ],
             "unknown_key": {"kept": True}},
            {"inscription_id": "I2", "corpus_id": "c1", "signs": ["A", "B", "A"]},
        ],
        "corpus_extra": "kept",
    }
    return Corpus.from_dict(data)


def test_roundtrip_is_lossless(tmp_path):
    c = rich_corpus()
    p = tmp_path / "c.json"
    save_corpus(c, p)
    c2 = load_corpus(p)
    assert c2 == c
    assert c2.to_dict() == c.to_dict()
    assert corpus_hash(c2) == corpus_hash(c)
    assert c2.inscriptions[0].extra == {"unknown_key": {"kept": True}}
    assert c2.extra == {"corpus_extra": "kept"}
    assert c2.catalogue["D"].extra == {"custom_field": [1, 2]}


def test_reading_order_and_sequence():
    ins = rich_corpus().inscriptions[0]
    # block children are read in order [1, 0]: C (damaged) then the missing sign
    assert ins.sequence() == ["A", "B", "C", None]
    assert ins.sequence(include_uncertain=False) == ["A", None, None, None]
    assert ins.words() == [["A", "B"], ["C", None]]


def test_original_transcription_preserved_verbatim():
    c = load_text("X1\tA B? | C# [?] X\n", "t")
    assert c.inscriptions[0].original_transcription == "A B? | C# [?] X"
    toks = c.inscriptions[0].tokens()
    assert [t.status for t in toks] == [TokenStatus.CERTAIN, TokenStatus.UNCERTAIN, TokenStatus.DAMAGED,
                                       TokenStatus.MISSING, TokenStatus.UNREADABLE]
    assert sequence_to_text(c.inscriptions[0]) == "A B? | C# [?] X"


def test_jsonl_brief_example():
    line = json.dumps({"inscription_id": "INS0001", "corpus_id": "experimental_corpus",
                       "signs": ["G001", "G024", "G017", "G001", "G039"], "reading_direction": "unknown",
                       "object_type": None, "material": None, "findspot": None, "date_range": None, "source": None})
    c = load_jsonl(line, "experimental_corpus")
    assert c.inscriptions[0].sequence() == ["G001", "G024", "G017", "G001", "G039"]
    assert validate(c).ok


def test_validation_catches_errors():
    c = rich_corpus()
    assert validate(c).ok
    c.inscriptions[1].inscription_id = "I1"
    c.inscriptions[0].segments[1].reading_order = [0, 0]
    c.inscriptions[0].date_range = [-1000, -1200]
    c.inscriptions[1].segments[0].tokens.append(SignToken(sign="Z"))
    errs = " ".join(validate(c).errors)
    assert "duplicate inscription_id" in errs
    assert "reading_order" in errs
    assert "date_range" in errs
    assert "not in catalogue" in errs


def test_duplicates():
    c = Corpus.from_sequences("d", [list("ABCDEFG"), list("ABCDEFG"), list("ABCDEFX"), list("QRSTUVW")])
    assert exact_duplicates(c) == [["INS0001", "INS0002"]]
    groups = sorted(map(sorted, near_duplicate_groups(c, k=3, threshold=0.5)))
    assert ["INS0001", "INS0002", "INS0003"] in groups


def test_neutral_relabel_is_bijective_and_deterministic():
    c = rich_corpus()
    a, m1 = neutral_relabel(c, seed=5)
    b, m2 = neutral_relabel(c, seed=5)
    assert m1 == m2 and a == b
    assert len(set(m1.values())) == len(m1)
    inv = {v: k for k, v in m1.items()}
    assert [inv.get(s) if s else None for s in a.inscriptions[0].sequence()] == c.inscriptions[0].sequence()
    assert a.catalogue[m1["C"]].allograph_of == m1["A"]


def test_blind_strips_metadata():
    c = rich_corpus()
    bl, key = blind(c, seed=1)
    d = json.dumps(bl.to_dict())
    for leak in ("site-1", "a b ? c", "unknown_key", "-1400", "test fixture", '"I1"'):
        assert leak not in d
    assert set(key["sign_map"]) == c.sign_ids()


def test_grouped_split_keeps_groups_together():
    seqs = [[f"S{(i * 7 + j) % 23}" for j in range(8)] for i in range(60)]
    c = Corpus.from_sequences("g", seqs)
    for k, ins in enumerate(c.inscriptions):
        ins.group = f"fam{k // 4}"
    sp = grouped_split(c, seed=0)
    assert sorted(sp.dev + sp.val + sp.test) == sorted(i.inscription_id for i in c.inscriptions)
    part = {i: n for n, ids in enumerate((sp.dev, sp.val, sp.test)) for i in ids}
    for ins in c.inscriptions:
        same = [j for j in c.inscriptions if j.group == ins.group]
        assert len({part[j.inscription_id] for j in same}) == 1
    assert grouped_split(c, seed=0) == sp
