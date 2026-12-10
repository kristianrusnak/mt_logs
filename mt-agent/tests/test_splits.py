from collections import Counter

from mt_agent.splits import build_assignments


def pool(n_normal, n_abnormal, start=0):
    return [(f"n{start + i}", "normal") for i in range(n_normal)] + [
        (f"a{start + i}", "abnormal") for i in range(n_abnormal)
    ]


def counts(assignments, p):
    return Counter((assignments[i], label) for i, label in p)


def test_split_is_stratified_per_class():
    p = pool(40, 20)
    c = counts(build_assignments(p, {}, 0.25, seed=0), p)
    assert c[("holdout", "normal")] == 10 and c[("dev", "normal")] == 30
    assert c[("holdout", "abnormal")] == 5 and c[("dev", "abnormal")] == 15


def test_split_is_deterministic():
    p = pool(40, 20)
    assert build_assignments(p, {}, 0.25, 0) == build_assignments(p, {}, 0.25, 0)


def test_growth_keeps_existing_assignments_and_ratio():
    p = pool(40, 20)
    first = build_assignments(p, {}, 0.25, 0)
    grown = p + pool(60, 8, start=1000)
    second = build_assignments(grown, first, 0.25, 0)
    assert all(second[i] == s for i, s in first.items())
    c = counts(second, grown)
    assert c[("holdout", "normal")] == 25 and c[("holdout", "abnormal")] == 7
