import math
import random
from collections import Counter

import pytest

from glyphognosis.stats import baselines, core


def test_ngrams_do_not_cross_gaps_or_inscriptions():
    seqs = [["A", "B", None, "C", "D"], ["E", "F"]]
    bi = core.ngram_counts(seqs, 2)
    assert bi == {("A", "B"): 1, ("C", "D"): 1, ("E", "F"): 1}


def test_entropy_known_values():
    assert core.entropy([["A", "B", "C", "D"]]) == pytest.approx(2.0)
    assert core.entropy([["A", "A", "A"]]) == pytest.approx(0.0)
    # bias correction adds (K-1)/(2N ln2)
    assert core.entropy([["A", "B"]], bias_correct=True) == pytest.approx(1 + 1 / (4 * math.log(2)))


def test_conditional_entropy_deterministic_chain_is_zero():
    seqs = [list("ABCABCABCABC")] * 3
    assert core.conditional_entropy(seqs, 1) == pytest.approx(0.0, abs=1e-12)
    # bigram marginals differ slightly at run edges, so MI is just under log2(3)
    assert core.adjacent_mutual_information(seqs) == pytest.approx(math.log2(3), rel=0.02)


def test_transition_matrix_rows_sum_to_one():
    signs, p = core.transition_matrix([list("ABAB"), list("BAAB")])
    for i, row in enumerate(p):
        if row.sum() > 0:
            assert row.sum() == pytest.approx(1.0)


def test_positional_profile_respects_gaps():
    prof = core.positional_profile([["A", "B", "C"], ["A", None, "C"], ["Z"]])
    assert prof["A"]["initial"] == 1 and prof["A"]["adjacent_gap"] == 1
    assert prof["C"]["final"] == 1 and prof["B"]["medial"] == 1
    assert prof["Z"]["singleton"] == 1


def test_repeated_sequences_are_maximal():
    seqs = [list("XABCY"), list("QABCR"), list("ABCZ")]
    reps = core.repeated_sequences(seqs, min_len=2, max_len=5)
    grams = [tuple(r["ngram"]) for r in reps]
    assert ("A", "B", "C") in grams
    assert ("A", "B") not in grams and ("B", "C") not in grams


def test_statistics_are_reproducible():
    rng = random.Random(0)
    seqs = [[rng.choice("ABCDE") for _ in range(10)] for _ in range(30)]
    a = core.bootstrap_ci(seqs, lambda s: core.conditional_entropy(s, 1), n_boot=50, seed=3)
    b = core.bootstrap_ci(seqs, lambda s: core.conditional_entropy(s, 1), n_boot=50, seed=3)
    assert a == b and a[1] <= a[2]


@pytest.mark.parametrize("kind", baselines.SURROGATES)
def test_surrogates_preserve_shape_and_gaps(kind):
    seqs = [["A", "B", None, "C"], ["D", "A"]]
    out = baselines.surrogate(seqs, kind, random.Random(1))
    if kind in ("chain1_edges", "pairs_exact"):  # run lengths change; run count and gaps are kept
        assert len(out) == 2 and sum(x is None for x in out[0]) == 1
        return
    assert [len(s) for s in out] == [4, 2]
    assert out[0][2] is None
    if kind == "shuffle_within":
        assert sorted(x for x in out[0] if x) == ["A", "B", "C"]


def test_pairs_exact_keeps_every_pair_start_and_end():
    rng = random.Random(4)
    seqs = [[rng.choice("ABCDEFGHIJ") for _ in range(rng.randint(1, 6))] for _ in range(200)]
    seqs[3] = seqs[3][:1] + [None] + seqs[3][1:] + ["K"]

    def pairs(ss):
        out = Counter()
        for r in core.runs(ss):
            p = ["^", *r, "$"]
            out.update(zip(p, p[1:]))
        return out

    for seed in range(5):
        out = baselines.surrogate(seqs, "pairs_exact", random.Random(seed))
        assert pairs(out) == pairs(seqs)
        assert [sum(x is None for x in s) for s in out] == [sum(x is None for x in s) for s in seqs]
    assert out != seqs


def test_structured_sequence_differs_from_shuffles():
    seqs = [list("ABCDABCDABCD") for _ in range(20)]
    res = baselines.compare_to_baselines(seqs, lambda s: core.conditional_entropy(s, 1),
                                         kinds=("shuffle_within",), n=30, seed=0)
    r = res["shuffle_within"]
    assert r["observed"] < r["surrogate_mean"]
    assert r["p_two_sided"] <= 2 / 31 + 1e-9


def test_stepdown_adjust_monotone():
    adj = baselines.stepdown_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)


def test_edge_chain_reproduces_slot_structure():
    rng = random.Random(0)
    seqs = [[rng.choice("AB"), rng.choice("CD"), rng.choice("EF")] for _ in range(200)]
    out = baselines.surrogate(seqs, "chain1_edges", random.Random(1))
    starts = {s[0] for s in out}
    ends = {s[-1] for s in out}
    assert starts <= set("AB") and ends <= set("EF")
