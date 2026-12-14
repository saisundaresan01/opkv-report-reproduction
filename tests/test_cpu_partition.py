from random import Random

from opkv_reproduction.cpu_partition import CPUPagePartition
from opkv_reproduction.page_index import PageIndex
from opkv_reproduction.recall import Page


def test_global_slots_request_fairness_and_sequence_retirement():
    rng = Random(592)
    pool = CPUPagePartition(13)
    live = {}
    slots = {}
    indices = {}
    for pid in range(800):
        owner = ((rng.randrange(3), rng.randrange(2)), rng.randrange(4))
        if pid % 31 == 0:
            seq = owner[0]
            pool.retire({seq})
            for key in list(live):
                if key[0][0] == seq:
                    del slots[live.pop(key)]
            indices = {k: v for k, v in indices.items() if k[0] != seq}
        expected = None
        if len(live) == pool.capacity:
            counts = {k[0][0][0]: 0 for k in live}
            for k in live:
                counts[k[0][0][0]] += 1
            expected = min(live, key=lambda k: (-counts[k[0][0][0]], k[1]))
        slot, expired = pool.admit(owner, pid)
        assert expired == expected
        if expected:
            assert live.pop(expected) == slot
            del slots[slot]
            assert indices[expected[0]].pop_oldest().page_id == expected[1]
        assert slot not in slots and 0 <= slot < pool.capacity
        slots[slot] = (owner, pid)
        live[owner, pid] = slot
        idx = indices.setdefault(owner, PageIndex(capacity=1, block_size=2))
        idx.append_growing(Page(pid, (pid,)), pool.capacity)
        assert [p.page_id for p in idx] == [i for o, i in live if o == owner]
        assert sorted([*pool.free, *slots]) == list(range(pool.capacity))
    assert 0 < pool.cross_request_evictions < pool.evictions
    pool.reset()
    assert len(pool.free) == pool.capacity and not pool.requests


def test_global_layer_can_borrow_more_than_its_initial_ring():
    idx = PageIndex(capacity=2, block_size=2)
    for pid in range(8):
        if pid in (2, 3):
            idx.pop_oldest()
        idx.append_growing(Page(pid, (pid,)), 6)
    assert [p.page_id for p in idx] == list(range(2, 8))
    plan = idx.plan(
        [2, 4, 7], token_count=8, threshold_ratio=0.5, is_gpu=lambda i: i == 4
    )
    assert [p.page_id for p in plan.reused_pages] == [4, 2, 7]
