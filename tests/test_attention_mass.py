from itertools import combinations

import numpy as np
import pytest

from opkv_reproduction.attention_mass import mass_bounds


@pytest.mark.parametrize("k", range(6))
def test_mass_ceilings_match_exhaustive_choices_including_current(k):
    rng = np.random.default_rng(592)
    p = rng.random((4, 6))
    p /= p.sum(axis=1, keepdims=True)
    ids = np.arange(k)
    bounds = mass_bounds(p, ids)
    choices = np.stack([p[:, list(s) + [5]].sum(1) for s in combinations(range(5), k)])
    assert bounds["actual"] == pytest.approx(choices[0].mean())
    assert bounds["best_shared"] == pytest.approx(choices.mean(1).max())
    assert bounds["best_per_head"] == pytest.approx(choices.max(0).mean())


def test_sharing_cost_and_ranking_gap_are_distinct():
    p = np.array([[0.7, 0.1, 0.05, 0.15], [0.1, 0.7, 0.05, 0.15]])
    bounds = mass_bounds(p, [2])
    assert list(bounds.values()) == pytest.approx([0.20, 0.55, 0.85, 0.15])
    for ids in ([3], [1, 1], [-1]):
        with pytest.raises(ValueError):
            mass_bounds(p, ids)
