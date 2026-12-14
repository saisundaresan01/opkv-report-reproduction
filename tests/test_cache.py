import random

import pytest

from opkv_reproduction.cache import CacheCapacityError, LayerCache


def make_cache(**kwargs):
    return LayerCache(
        token_count=32,
        gpu_pages=2,
        cpu_pages=2,
        block_size=4,
        threshold_ratio=0.5,
        **kwargs,
    )


def test_reuse_does_not_refresh_fifo_and_cpu_pages_are_promoted():
    cache = make_cache()
    first = cache.recall(range(8))
    assert first.aggregated_tokens == 8
    cache.release(first)
    reused = cache.recall(range(4))
    assert reused.gpu_hits == 1
    cache.release(reused)
    added = cache.recall(range(8, 12))
    assert added.evicted_gpu_ids == (0,)  # FIFO, even though page 0 just hit.
    cache.release(added)
    promoted = cache.recall(range(4))
    assert promoted.cpu_hits == 1 and promoted.aggregated_tokens == 0
    assert promoted.evicted_gpu_ids == (1,)
    assert all(
        p.tier == "gpu" for p in cache.pages if p.page_id in promoted.gpu_page_ids
    )


def test_over_budget_is_atomic_and_requires_complete_working_set():
    cache = make_cache()
    lease = cache.recall(range(8))
    cache.release(lease)
    before = cache.pages
    with pytest.raises(CacheCapacityError):
        cache.recall(range(12))
    assert cache.pages == before
    after = cache.recall(range(8))
    assert after.generation == lease.generation + 1
    assert after.gpu_hits == 2


def test_active_lease_protects_pages_and_owner_identity():
    cache, other = make_cache(), make_cache()
    lease, foreign = cache.recall([0]), other.recall([0])
    for operation in (lambda: cache.recall([1]), cache.append, cache.close):
        with pytest.raises(RuntimeError):
            operation()
    with pytest.raises(RuntimeError):
        cache.release(foreign)
    cache.release(lease)
    with pytest.raises(RuntimeError):
        cache.release(lease)
    cache.close()
    assert cache.pages == ()
    with pytest.raises(RuntimeError):
        cache.recall([0])


def test_cpu_eviction_preserves_canonical_access_and_append():
    cache = LayerCache(token_count=4, gpu_pages=1, cpu_pages=0, block_size=2)
    for tokens in ([0, 1], [2, 3], [0, 1]):
        lease = cache.recall(tokens)
        assert lease.aggregated_tokens == 2
        cache.release(lease)
    with pytest.raises(ValueError):
        cache.recall([4])
    cache.append()
    lease = cache.recall([4])
    assert lease.plan.active_tokens == (4,)


@pytest.mark.parametrize("seed", range(10))
def test_randomized_lifecycle_invariants(seed):
    rng = random.Random(seed)
    cache = LayerCache(
        token_count=64, gpu_pages=8, cpu_pages=4, block_size=4, threshold_ratio=0.5
    )
    for _ in range(100):
        selected = rng.sample(range(cache.token_count), rng.randint(0, 12))
        lease = cache.recall(selected)
        active = lease.plan.active_tokens
        assert set(active) == set(selected) and len(active) == len(set(active))
        gpu = [p for p in cache.pages if p.tier == "gpu"]
        cpu = [p for p in cache.pages if p.tier == "cpu"]
        assert len(gpu) <= 8 and len(cpu) <= 4
        assert set(lease.gpu_page_ids) <= {p.page_id for p in gpu}
        assert len({p.page_id for p in cache.pages}) == len(cache.pages)
        cache.release(lease)
        cache.append(rng.randint(0, 1))
    cache.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gpu_pages": 0},
        {"cpu_pages": -1},
        {"token_count": -1},
        {"block_size": 0},
    ],
)
def test_invalid_capacity(kwargs):
    params = dict(token_count=4, gpu_pages=2, cpu_pages=2)
    params.update(kwargs)
    with pytest.raises(ValueError):
        LayerCache(**params)
