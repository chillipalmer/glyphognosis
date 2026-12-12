"""Language-free structural features of a sign corpus.

These use only the sign sequences (and attested word dividers, if any). No
sign values or reference language are needed, so they apply to undeciphered
corpora. Each feature is a classical heuristic for script type; none decides
on its own, and several depend strongly on corpus size, so the size itself is
a feature and the classifier is trained across sizes.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ..corpus.schema import Corpus
from ..stats import core

FEATURE_NAMES = [
    "log_tokens",              # corpus size
    "log_types",               # observed inventory
    "log_types_est",           # inventory with an unseen-sign estimate (singletons and doubletons)
    "types_per_log_tokens",    # inventory relative to size
    "hapax_share",             # share of sign types seen once
    "growth_exponent",         # slope of log(types) on log(tokens) over the second half of the corpus
    "h1_norm",                 # unigram entropy / log2(types)
    "h_cond_ratio",            # conditional entropy / unigram entropy
    "rank_slope",              # slope of log frequency on log rank
    "top10_share",             # token share of the 10 most frequent signs
    "mean_ins_len_log",        # log mean inscription length in signs
    "has_dividers",            # 1 if word dividers are attested
    "mean_word_len",           # mean word length in signs (dividers only; else inscription length)
    "word_len_cv",             # coefficient of variation of word length
    "repeat_bigram_share",     # share of bigram tokens whose bigram occurs at least twice
    "initial_kl",              # divergence of word/inscription-initial sign distribution from overall
    "final_kl",                # same for final position
    "adjacent_repeat",         # share of positions where a sign repeats its predecessor
    "alt_class_share",         # token share of the smaller class in the best two-class alternation split
    "alt_crossing",            # share of adjacent pairs that cross that split
    "alt_gain",                # crossing share minus what random classes of the same sizes would give
]


def alternation_split(units: list[list[str | None]], max_types: int = 80) -> tuple[float, float, float]:
    """Split signs into two classes that tend to alternate (as vowels and consonants do).

    Greedy: start with every sign in one class and repeatedly move the sign
    with the strongest net adjacency to that class, while the move increases
    the number of adjacent pairs crossing the split. Uses only adjacency
    counts, so it is language-free. Returns (token share of the moved class,
    crossing share, crossing share minus its expectation for random classes
    of the same token shares).
    """
    uni = Counter(s for u in units for s in u if s is not None)
    keep = [s for s, _ in uni.most_common(max_types)]
    idx = {s: i for i, s in enumerate(keep)}
    m = len(keep)
    if m < 3:
        return 0.0, 0.0, 0.0
    A = np.zeros((m, m))
    for u in units:
        for a, b in zip(u, u[1:]):
            if a is not None and b is not None and a != b and a in idx and b in idx:
                A[idx[a], idx[b]] += 1
                A[idx[b], idx[a]] += 1
    total = A.sum() / 2
    if total == 0:
        return 0.0, 0.0, 0.0
    sums = A.sum(axis=1).copy()
    in_c = np.ones(m, bool)
    while True:
        cand = np.where(in_c, sums, -np.inf)
        i = int(np.argmax(cand))
        if cand[i] <= 0 or in_c.sum() <= 1:
            break
        in_c[i] = False
        sums -= 2 * A[i]  # neighbours of i now gain less by moving
    v = ~in_c
    cross = A[v][:, in_c].sum() / total
    freq = np.array([uni[s] for s in keep], float)
    share = freq[v].sum() / freq.sum()
    return float(min(share, 1 - share)), float(cross), float(cross - 2 * share * (1 - share))


def _kl(p: Counter, q: Counter) -> float:
    tp, tq = sum(p.values()), sum(q.values())
    if not tp or not tq:
        return 0.0
    return sum((c / tp) * math.log((c / tp) / (q[s] / tq)) for s, c in p.items() if q[s] > 0)


def corpus_units(corpus: Corpus) -> tuple[list[list[str | None]], bool]:
    """Words if dividers are attested anywhere, otherwise whole inscriptions."""
    has_div = any(seg.divider_after for ins in corpus.inscriptions for seg in ins.segments)
    units: list[list[str | None]] = []
    for ins in corpus.inscriptions:
        units.extend(ins.words() if has_div else [ins.sequence()])
    return [u for u in units if u], has_div


def features(corpus: Corpus) -> dict[str, float]:
    seqs = corpus.sequences()
    units, has_div = corpus_units(corpus)
    uni = core.unigram_counts(seqs)
    n = sum(uni.values())
    k = len(uni)
    f1 = sum(1 for c in uni.values() if c == 1)
    f2 = sum(1 for c in uni.values() if c == 2)
    k_est = k + (f1 * f1 / (2 * f2) if f2 else f1 * (f1 - 1) / 2)
    # type growth over the corpus, inscription order as given
    flat = [s for q in seqs for s in q if s is not None]
    seen: set[str] = set()
    pts = []
    for i, s in enumerate(flat, 1):
        seen.add(s)
        if i >= max(10, len(flat) // 2) and (i % max(1, len(flat) // 40) == 0 or i == len(flat)):
            pts.append((math.log(i), math.log(len(seen))))
    growth = float(np.polyfit(*zip(*pts), 1)[0]) if len(pts) >= 3 else 1.0
    h1 = core.entropy(seqs)
    hc = core.conditional_entropy(seqs, 1)
    freqs = sorted(uni.values(), reverse=True)
    lens = [len(u) for u in units]
    bi = core.ngram_counts(seqs, 2)
    bt = sum(bi.values())
    init = Counter(u[0] for u in units if u[0] is not None)
    fin = Counter(u[-1] for u in units if u[-1] is not None)
    adj = sum(1 for q in seqs for a, b in zip(q, q[1:]) if a is not None and a == b)
    adj_tot = sum(1 for q in seqs for a, b in zip(q, q[1:]) if a is not None and b is not None)
    alt_share, alt_cross, alt_gain = alternation_split(units)
    out = {
        "alt_class_share": alt_share,
        "alt_crossing": alt_cross,
        "alt_gain": alt_gain,
        "log_tokens": math.log(max(n, 1)),
        "log_types": math.log(max(k, 1)),
        "log_types_est": math.log(max(k_est, 1)),
        "types_per_log_tokens": k / math.log(max(n, 2)),
        "hapax_share": f1 / k if k else 0.0,
        "growth_exponent": growth,
        "h1_norm": h1 / math.log2(k) if k > 1 else 0.0,
        "h_cond_ratio": hc / h1 if h1 > 0 else 0.0,
        "rank_slope": core.rank_frequency_slope(seqs) if k >= 3 else 0.0,
        "top10_share": sum(freqs[:10]) / n if n else 0.0,
        "mean_ins_len_log": math.log(max(1e-9, float(np.mean([len(q) for q in seqs])))) if seqs else 0.0,
        "has_dividers": float(has_div),
        "mean_word_len": float(np.mean(lens)) if lens else 0.0,
        "word_len_cv": float(np.std(lens) / np.mean(lens)) if lens and np.mean(lens) > 0 else 0.0,
        "repeat_bigram_share": sum(c for c in bi.values() if c >= 2) / bt if bt else 0.0,
        "initial_kl": _kl(init, uni),
        "final_kl": _kl(fin, uni),
        "adjacent_repeat": adj / adj_tot if adj_tot else 0.0,
    }
    return {k2: float(out[k2]) for k2 in FEATURE_NAMES}
