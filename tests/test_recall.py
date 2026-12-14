import math
import random

import numpy as np
import pytest

from opkv_reproduction.recall import Page, plan_recall


def test_threshold_rounds_up_and_rechecks_uncovered_tokens():
    pages = [Page(0, (0, 1, 2, 9)), Page(1, (0, 1, 3, 4))]
    plan = plan_recall(range(5), pages, block_size=4, threshold_ratio=0.6)
    assert plan.reused_pages == (pages[0],)
    assert plan.reused_masks == ((True, True, True, False),)
    assert plan.aggregated_tokens == ((3, 4),)


def test_gpu_precedes_cpu_and_overlapping_slots_are_masked():
    cpu = Page(0, (0, 2, 3, 9), "cpu")
    gpu = Page(1, (0, 1, 8, 7))
    plan = plan_recall(range(4), [cpu, gpu], block_size=4, threshold_ratio=0.5)
    assert plan.reused_pages == (gpu, cpu)
    assert plan.reused_masks == ((True, True, False, False), (False, True, True, False))
    assert sorted(plan.active_tokens) == list(range(4))


def test_partial_pages_use_full_capacity_threshold():
    plan = plan_recall([2, 2], [Page(0, (2,))], block_size=4)
    assert plan.reused_pages == ()
    assert plan.aggregated_tokens == ((2,),)
    assert plan_recall([], []).active_tokens == ()


def test_duplicate_only_mode_includes_extras_once():
    plan = plan_recall(
        [0, 1, 2, 3],
        [Page(0, (0, 1, 9)), Page(1, (2, 3, 9))],
        block_size=4,
        threshold_ratio=0.5,
        strict_selection=False,
    )
    assert plan.active_tokens == (0, 1, 9, 2, 3)


def attention(query, keys, values):
    scores = keys @ query / math.sqrt(query.size)
    weights = np.exp(scores - scores.max())
    return (weights / weights.sum()) @ values


@pytest.mark.parametrize("seed", range(20))
def test_randomized_coverage_and_attention_equivalence(seed):
    rng = random.Random(seed)
    arrays = np.random.default_rng(seed)
    keys, values = arrays.normal(size=(2, 64, 16))
    query = arrays.normal(size=16)
    pages = [
        Page(
            i,
            tuple(rng.sample(range(64), rng.randint(1, 8))),
            rng.choice(["gpu", "cpu"]),
        )
        for i in range(30)
    ]
    selected = rng.sample(range(64), rng.randint(1, 64))
    plan = plan_recall(
        selected, pages, block_size=8, threshold_ratio=rng.choice([0.25, 0.6, 1.0])
    )
    active = list(plan.active_tokens)
    assert len(active) == len(set(active))
    assert set(active) == set(selected)
    assert all(0 < len(p) <= 8 for p in plan.aggregated_tokens)
    # Materialize physical pages, including poisoned padding, then apply masks.
    physical, masks = [], []
    for page, mask in zip(plan.reused_pages, plan.reused_masks):
        physical.extend(page.tokens)
        masks.extend(mask)
        physical.extend([0] * (8 - len(page.tokens)))
        masks.extend([False] * (8 - len(page.tokens)))
    for page in plan.aggregated_tokens:
        physical.extend(page)
        masks.extend([True] * len(page))
        physical.extend([0] * (8 - len(page)))
        masks.extend([False] * (8 - len(page)))
    page_keys, page_values = keys[physical].copy(), values[physical].copy()
    page_keys[np.logical_not(masks)] = np.nan
    page_values[np.logical_not(masks)] = np.nan
    np.testing.assert_allclose(
        attention(query, page_keys[masks], page_values[masks]),
        attention(query, keys[selected], values[selected]),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"block_size": 0},
        {"block_size": 1.5},
        {"threshold_ratio": 0},
        {"threshold_ratio": 1.1},
        {"threshold_ratio": float("nan")},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        plan_recall([0], [], **kwargs)


@pytest.mark.parametrize(
    "selected,pages",
    [
        ([-1], []),
        ([1.5], []),
        ([0], [Page(0, (0, 0))]),
        ([0], [Page(0, ())]),
        ([0], [Page(0, (0,), "disk")]),
        ([0], [Page(0, (0,)), Page(0, (1,))]),
    ],
)
def test_invalid_metadata(selected, pages):
    with pytest.raises(ValueError):
        plan_recall(selected, pages)
