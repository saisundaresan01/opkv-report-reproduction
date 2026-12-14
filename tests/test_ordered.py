import random

import numpy as np
import pytest

from opkv_reproduction.ordered import (
    _finish_ordered_pass,
    direct_ordered_pass,
    plan_mixed_recall,
)
from opkv_reproduction.page_index import PageIndex
from opkv_reproduction.recall import Page


def test_dense_ordered_coverage_precedes_residual_aggregation():
    plan = plan_mixed_recall([*range(10), 31, 32], [], token_count=33)
    assert plan.reused_pages == (Page(-1, tuple(range(16)), "cpu"),)
    assert plan.reused_masks == ((True,) * 10 + (False,) * 6,)
    assert plan.aggregated_tokens == ((31, 32),)


def test_type_first_priority_explicitly_prefers_cpu_op_to_gpu_ordered():
    page = Page(0, tuple(range(10)), "cpu")
    plan = plan_mixed_recall(range(10), [page], token_count=32, gpu_ordered=[0])
    assert plan.reused_pages == (page,)
    assert plan.aggregated_tokens == ()


def test_ordered_masks_exclude_tokens_already_covered_by_op_pages():
    op = Page(0, (0, 1, 4, 5))
    plan = plan_mixed_recall(
        range(8),
        [op],
        token_count=8,
        block_size=4,
        threshold_ratio=0.5,
        gpu_ordered=[0],
    )
    assert plan.reused_pages == (
        op,
        Page(-1, (0, 1, 2, 3)),
        Page(-2, (4, 5, 6, 7), "cpu"),
    )
    assert plan.reused_masks == (
        (True, True, True, True),
        (False, False, True, True),
        (False, False, True, True),
    )
    assert sorted(plan.active_tokens) == list(range(8))


def test_no_aggregation_fetches_original_pages_with_no_op_duplication():
    plan = plan_mixed_recall(
        [1, 3, 9], [], token_count=10, block_size=4, gpu_ordered=[2], aggregate=False
    )
    assert plan.reused_pages == (
        Page(-3, (8, 9)),
        Page(-1, (0, 1, 2, 3), "cpu"),
    )
    assert plan.reused_masks == ((False, True), (False, True, False, True))
    assert not plan.aggregated_tokens
    assert sorted(plan.active_tokens) == [1, 3, 9]


def test_partial_ordered_pages_use_full_capacity_threshold_in_full_path():
    full = plan_mixed_recall([4, 5], [], token_count=6, block_size=4)
    assert not full.reused_pages and full.aggregated_tokens == ((4, 5),)
    ablated = plan_mixed_recall(
        [4, 5], [], token_count=6, block_size=4, aggregate=False
    )
    assert ablated.reused_pages == (Page(-2, (4, 5), "cpu"),)
    assert not ablated.aggregated_tokens
    assert not plan_mixed_recall([], [], token_count=0).active_tokens


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("aggregate", [True, False])
def test_randomized_mixed_pages_preserve_exact_selected_attention(seed, aggregate):
    rng = random.Random(seed)
    arrays = np.random.default_rng(seed)
    count, block = rng.randrange(1, 65), rng.choice([4, 8, 16])
    selected = rng.sample(range(count), rng.randrange(1, count + 1))
    pages = (
        [
            Page(
                i,
                tuple(
                    rng.sample(range(count), rng.randrange(1, min(count, block) + 1))
                ),
                rng.choice(["cpu", "gpu"]),
            )
            for i in range(20)
        ]
        if aggregate
        else []
    )
    ordered = [i for i in range((count + block - 1) // block) if rng.random() < 0.5]
    plan = plan_mixed_recall(
        selected,
        pages,
        token_count=count,
        block_size=block,
        threshold_ratio=rng.choice([0.25, 0.6, 1]),
        gpu_ordered=ordered,
        aggregate=aggregate,
    )
    assert len(plan.active_tokens) == len(set(plan.active_tokens))
    assert set(plan.active_tokens) == set(selected)
    if not aggregate:
        assert not plan.aggregated_tokens
        assert all(page.page_id < 0 for page in plan.reused_pages)
    keys, values = arrays.normal(size=(2, count, 16))
    query = arrays.normal(size=16)
    physical, keep = [], []
    for page, mask in zip(plan.reused_pages, plan.reused_masks, strict=True):
        physical.extend(page.tokens + (0,) * (block - len(page.tokens)))
        keep.extend(mask + (False,) * (block - len(mask)))
    for tokens in plan.aggregated_tokens:
        physical.extend(tokens + (0,) * (block - len(tokens)))
        keep.extend((True,) * len(tokens) + (False,) * (block - len(tokens)))
    material_k, material_v = keys[physical].copy(), values[physical].copy()
    keep = np.asarray(keep)
    material_k[~keep] = np.nan
    material_v[~keep] = np.nan

    def attention(k, v):
        scores = k @ query / 4
        weights = np.exp(scores - scores.max())
        return (weights / weights.sum()) @ v

    np.testing.assert_allclose(
        attention(material_k[keep], material_v[keep]),
        attention(keys[selected], values[selected]),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "options",
    [
        dict(token_count=-1),
        dict(token_count=True),
        dict(token_count=1.5),
        dict(block_size=0),
        dict(threshold_ratio=0),
        dict(threshold_ratio=float("nan")),
        dict(gpu_ordered=[-1]),
        dict(gpu_ordered=[1]),
        dict(gpu_ordered=[0.0]),
    ],
)
def test_rejects_invalid_ordered_parameters(options):
    with pytest.raises(ValueError):
        plan_mixed_recall([], [], **(dict(token_count=4) | options))


@pytest.mark.parametrize(
    "selected,pages,extra",
    [
        ([-1], [], {}),
        ([4], [], {}),
        ([0.5], [], {}),
        ([0], [Page(-1, (0,))], {}),
        ([0], [Page(0, (4,))], {}),
        ([0], [Page(0, (0,))], dict(aggregate=False)),
    ],
)
def test_rejects_invalid_selection_or_op_metadata(selected, pages, extra):
    with pytest.raises(ValueError):
        plan_mixed_recall(selected, pages, token_count=4, **extra)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("aggregate", [True, False])
def test_indexed_op_then_ordered_pass_matches_reference_through_cache_churn(
    seed, aggregate
):
    rng = random.Random(seed)
    size = rng.choice([8, 16, 32])
    index = PageIndex(capacity=12, block_size=size)
    for step in range(100):
        count = 64 + step
        if aggregate and rng.random() < 0.8:
            index.append(
                Page(step, tuple(rng.sample(range(count), rng.randint(1, size))))
            )
        gpu = {p.page_id for p in index if rng.random() < 0.5}
        gpu_ordered = {
            i for i in range((count + size - 1) // size) if rng.random() < 0.5
        }
        selected = rng.sample(range(count), rng.randint(0, count))
        ratio = rng.choice([0.5, 0.6, 0.8, 1])
        options = dict(
            token_count=count,
            block_size=size,
            threshold_ratio=ratio,
            gpu_ordered=gpu_ordered,
            aggregate=aggregate,
        )
        expected = plan_mixed_recall(
            selected,
            [
                Page(p.page_id, p.tokens, "gpu" if p.page_id in gpu else "cpu")
                for p in index
            ],
            **options,
        )
        first = index.plan(
            selected, token_count=count, threshold_ratio=ratio, is_gpu=gpu.__contains__
        )
        actual = _finish_ordered_pass(first, **options)
        direct = direct_ordered_pass(
            first,
            token_count=count,
            block_size=size,
            threshold_ratio=ratio,
            aggregate=aggregate,
            is_gpu=gpu_ordered.__contains__,
        )
        assert direct == expected
        assert actual == expected


def test_full_prefetch_accepts_single_remaining_slot_and_masks_other_coverage():
    gpu = Page(5, (3, 4, 5, 6), "gpu")
    cpu = Page(1, (3, 8, 9, 10), "cpu")
    ids = [3, 8, 14]
    normal = plan_mixed_recall(ids, [cpu, gpu], token_count=16, block_size=4)
    coarse = plan_mixed_recall(
        ids, [cpu, gpu], token_count=16, block_size=4, full_prefetch=True
    )
    assert normal.aggregated_tokens == (tuple(ids),)
    assert coarse.reused_pages == (gpu, cpu)
    assert coarse.reused_masks == (
        (True, False, False, False),
        (False, True, False, False),
    )
    assert coarse.aggregated_tokens == ((14,),)
    assert sorted(coarse.active_tokens) == ids
