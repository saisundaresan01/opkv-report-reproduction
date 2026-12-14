from collections import OrderedDict

import pytest

pytest.importorskip("torch")

from opkv_reproduction.op_pool import OPPool
from opkv_reproduction.page_leases import PageReadLeases


class Event:
    def __init__(self):
        self.done = False

    def query(self):
        return self.done

    def synchronize(self):
        self.done = True


def pool(resident, free=()):
    p = OPPool.__new__(OPPool)
    p.resident = OrderedDict(resident)
    p.free = list(free)
    p.deferred_reader_slots = []
    p.reader_leases = PageReadLeases()
    p.evictor = None
    p.eviction_policy = "global_mru"
    p.stats = {"evictions": 0}
    return p


def test_slot_preserves_active_reader_and_batch_protection_when_evicting():
    p = pool([("reader", 1), ("batch", 2), ("victim", 3)])
    lease = p.reader_leases.acquire(["reader"])
    event = Event()
    p.reader_leases.release_after(lease, event)
    assert p._slot("new", {"batch"}) == 3
    assert set(p.resident) == {"reader", "batch", "new"}
    assert not event.done


def test_slot_reclaims_only_completed_deferred_slots_before_eviction():
    p = pool([("resident", 1)])
    lease = p.reader_leases.acquire(["deferred"])
    event = Event()
    p.reader_leases.release_after(lease, event)
    p.deferred_reader_slots = [("deferred", 2)]
    assert p._slot("first", set()) == 1
    assert p.deferred_reader_slots == [("deferred", 2)]
    event.done = True
    assert p._slot("second", set()) == 2
    assert p.deferred_reader_slots == []
    assert p.stats["evictions"] == 1


def test_slot_waits_when_every_victim_has_a_reader():
    p = pool([("reader", 1)])
    lease = p.reader_leases.acquire(["reader"])
    event = Event()
    p.reader_leases.release_after(lease, event)
    assert p._slot("new", set()) == 1
    assert event.done


def test_slot_observes_reader_acquired_between_allocations():
    p = pool([("first", 1), ("second", 2), ("third", 3)])
    protected = {"first", "new1", "new2"}
    assert p._slot("new1", protected) == 3
    lease = p.reader_leases.acquire(["second"])
    event = Event()
    p.reader_leases.release_after(lease, event)
    assert p._slot("new2", protected) == 2
    assert event.done
    assert protected == {"first", "new1", "new2"}


@pytest.mark.parametrize("policy,victim_slot", [("global_fifo", 1), ("global_lru", 2)])
def test_hit_changes_lru_victim_without_changing_fifo(policy, victim_slot):
    p = pool([("first", 1), ("second", 2)])
    p.eviction_policy = policy
    assert p._slot("first", set()) == 1
    assert p._slot("replacement", set()) == victim_slot
    assert p.stats["evictions"] == 1
