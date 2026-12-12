from glyphognosis.classify.features import alternation_split


def test_alternation_split_finds_alternating_classes():
    # strict alternation between {a, e} and {p, t, k}
    units = [list("pataketapekapa"), list("tekapata"), list("katepa")] * 5
    share, cross, gain = alternation_split(units)
    assert cross == 1.0
    assert 0.4 < share <= 0.5
    assert gain > 0.4


def test_alternation_split_degenerate_input():
    assert alternation_split([["a"], ["b"]]) == (0.0, 0.0, 0.0)
