"""Sign and sequence statistics.

Conventions
-----------
* Input is a list of sequences (one per inscription); ``None`` marks a missing or
  unreadable sign. N-grams never span a ``None`` or an inscription boundary.
* Entropies are in bits. Plug-in estimates are biased low for small samples;
  ``bias_correct`` adds the standard first-order bias correction (number of observed types minus one, over twice the sample size). Neither is a proof
  of linguistic structure: compare against baselines (``baselines.py``).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Iterable, Sequence

import numpy as np

Seqs = Sequence[Sequence[str | None]]

BOS = "<s>"
EOS = "</s>"


def runs(seqs: Seqs) -> Iterable[list[str]]:
    """Maximal gap-free runs."""
    for seq in seqs:
        cur: list[str] = []
        for s in seq:
            if s is None:
                if cur:
                    yield cur
                cur = []
            else:
                cur.append(s)
        if cur:
            yield cur


def ngram_counts(seqs: Seqs, n: int, boundaries: bool = False) -> Counter:
    c: Counter = Counter()
    for seq in seqs:
        # boundary markers only attach to fully preserved inscription edges
        full = list(seq)
        if boundaries:
            full = [BOS] * (n - 1) + full + [EOS] if n > 1 else full
        cur: list[str] = []
        for s in full + [None]:
            if s is None:
                for i in range(len(cur) - n + 1):
                    c[tuple(cur[i:i + n])] += 1
                cur = []
            else:
                cur.append(s)
    return c


def unigram_counts(seqs: Seqs) -> Counter:
    return Counter(s for seq in seqs for s in seq if s is not None)


def entropy_from_counts(counts: Iterable[int], bias_correct: bool = False) -> float:
    arr = np.array([c for c in counts if c > 0], dtype=float)
    if arr.size == 0:
        return 0.0
    n = arr.sum()
    p = arr / n
    h = float(-(p * np.log2(p)).sum())
    if bias_correct:
        h += (arr.size - 1) / (2 * n * math.log(2))
    return h


def entropy(seqs: Seqs, bias_correct: bool = False) -> float:
    return entropy_from_counts(unigram_counts(seqs).values(), bias_correct)


def block_entropy(seqs: Seqs, n: int) -> float:
    return entropy_from_counts(ngram_counts(seqs, n).values())


def conditional_entropy(seqs: Seqs, order: int = 1) -> float:
    """H(X_t | previous ``order`` signs), estimated from (order+1)-gram counts only.

    Computed as the weighted mean entropy of the next-sign distribution in each
    observed context, so it is never negative (unlike H_{n+1} - H_n computed from
    separately counted blocks, which disagree at run edges).
    """
    grams = ngram_counts(seqs, order + 1)
    by_ctx: dict[tuple, list[int]] = {}
    for g, c in grams.items():
        by_ctx.setdefault(g[:-1], []).append(c)
    total = sum(grams.values())
    if not total:
        return 0.0
    return sum(sum(cs) / total * entropy_from_counts(cs) for cs in by_ctx.values())


def entropy_rate_profile(seqs: Seqs, max_n: int = 4) -> list[float]:
    """Block entropy per symbol H_n / n for n = 1..max_n."""
    return [block_entropy(seqs, n) / n for n in range(1, max_n + 1)]


def adjacent_mutual_information(seqs: Seqs) -> float:
    """I(X_t; X_{t+1}) from bigram counts, in bits."""
    bi = ngram_counts(seqs, 2)
    total = sum(bi.values())
    if not total:
        return 0.0
    left: Counter = Counter()
    right: Counter = Counter()
    for (a, b), c in bi.items():
        left[a] += c
        right[b] += c
    mi = 0.0
    for (a, b), c in bi.items():
        mi += (c / total) * math.log2(c * total / (left[a] * right[b]))
    return mi


def transition_matrix(seqs: Seqs) -> tuple[list[str], np.ndarray]:
    """Row-normalised P(next | current) over observed signs (no smoothing)."""
    signs = sorted(unigram_counts(seqs))
    idx = {s: i for i, s in enumerate(signs)}
    m = np.zeros((len(signs), len(signs)))
    for (a, b), c in ngram_counts(seqs, 2).items():
        m[idx[a], idx[b]] += c
    rows = m.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(rows > 0, m / rows, 0.0)
    return signs, p


def pmi_table(seqs: Seqs, min_count: int = 2) -> list[tuple[str, str, int, float]]:
    bi = ngram_counts(seqs, 2)
    uni = unigram_counts(seqs)
    total_bi = sum(bi.values())
    total_uni = sum(uni.values())
    out = []
    for (a, b), c in bi.items():
        if c < min_count:
            continue
        pmi = math.log2((c / total_bi) / ((uni[a] / total_uni) * (uni[b] / total_uni)))
        out.append((a, b, c, pmi))
    return sorted(out, key=lambda r: -r[3])


def positional_profile(seqs: Seqs) -> dict[str, dict[str, int]]:
    """Counts of each sign in initial, medial, final and singleton position.

    Only complete runs at true inscription edges count as initial/final: a sign
    next to a lacuna is counted as ``adjacent_gap`` instead.
    """
    prof: dict[str, dict[str, int]] = {}
    for seq in seqs:
        n = len(seq)
        for i, s in enumerate(seq):
            if s is None:
                continue
            d = prof.setdefault(s, {"initial": 0, "medial": 0, "final": 0, "singleton": 0, "adjacent_gap": 0})
            prev_gap = i > 0 and seq[i - 1] is None
            next_gap = i < n - 1 and seq[i + 1] is None
            if prev_gap or next_gap:
                d["adjacent_gap"] += 1
            elif n == 1:
                d["singleton"] += 1
            elif i == 0:
                d["initial"] += 1
            elif i == n - 1:
                d["final"] += 1
            else:
                d["medial"] += 1
    return prof


def repeated_sequences(seqs: Seqs, min_len: int = 2, max_len: int = 8, min_count: int = 2,
                       min_inscriptions: int = 2) -> list[dict]:
    """N-grams recurring across inscriptions; non-maximal ones are pruned.

    An n-gram is dropped if a longer recurring n-gram contains it with the same
    inscription support (it adds no information).
    """
    found: dict[tuple, tuple[int, set[int]]] = {}
    for n in range(min_len, max_len + 1):
        for k, seq in enumerate(seqs):
            for run in runs([seq]):
                for i in range(len(run) - n + 1):
                    g = tuple(run[i:i + n])
                    cnt, ins = found.get(g, (0, set()))
                    ins.add(k)
                    found[g] = (cnt + 1, ins)
    keep = {g: v for g, v in found.items() if v[0] >= min_count and len(v[1]) >= min_inscriptions}
    dominated: set[tuple] = set()
    for h, (_, ins_h) in keep.items():
        for sub in (h[:-1], h[1:]):
            if sub in keep and len(keep[sub][1]) == len(ins_h):
                dominated.add(sub)
    maximal = [{"ngram": list(g), "count": cnt, "inscriptions": len(ins)}
               for g, (cnt, ins) in keep.items() if g not in dominated]
    return sorted(maximal, key=lambda r: (-r["inscriptions"], -len(r["ngram"]), r["ngram"]))


def rank_frequency_slope(seqs: Seqs) -> float:
    """Least-squares slope of log(frequency) on log(rank)."""
    freqs = sorted(unigram_counts(seqs).values(), reverse=True)
    if len(freqs) < 3:
        return float("nan")
    x = np.log(np.arange(1, len(freqs) + 1))
    y = np.log(np.array(freqs, dtype=float))
    return float(np.polyfit(x, y, 1)[0])


def summary(seqs: Seqs, max_n: int = 3) -> dict:
    uni = unigram_counts(seqs)
    tokens = sum(uni.values())
    lengths = [len(s) for s in seqs]
    missing = sum(1 for seq in seqs for s in seq if s is None)
    return {
        "inscriptions": len(seqs),
        "tokens": tokens,
        "missing_or_unreadable": missing,
        "types": len(uni),
        "hapax_types": sum(1 for c in uni.values() if c == 1),
        "type_token_ratio": len(uni) / tokens if tokens else float("nan"),
        "mean_length": float(np.mean(lengths)) if lengths else float("nan"),
        "median_length": float(np.median(lengths)) if lengths else float("nan"),
        "max_length": max(lengths) if lengths else 0,
        "H1": entropy(seqs),
        "H1_bias_corrected": entropy(seqs, bias_correct=True),
        "H_cond_1": conditional_entropy(seqs, 1),
        "block_entropy_per_symbol": entropy_rate_profile(seqs, max_n),
        "adjacent_MI": adjacent_mutual_information(seqs),
        "rank_frequency_slope": rank_frequency_slope(seqs),
    }


def bootstrap_ci(seqs: Seqs, stat: Callable[[Seqs], float], n_boot: int = 500, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap over inscriptions. Returns (point, low, high)."""
    rng = np.random.default_rng(seed)
    point = stat(seqs)
    n = len(seqs)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(stat([seqs[i] for i in idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)
