import pytest

from opkv_reproduction.page_leases import (
    PageReadLeases,
    reclaim_completed_slots,
    release_page_slot,
)


class Event:
    def __init__(self):
        self.done = False
        self.synchronized = False

    def query(self):
        return self.done

    def synchronize(self):
        self.synchronized = True
        self.done = True


def test_page_lease_protects_until_its_event_completes():
    leases = PageReadLeases()
    page = ("request", 4)
    lease = leases.acquire([page])
    event = Event()

    assert leases.protected_keys() == {page}
    leases.release_after(lease, event)
    assert leases.protected_keys() == {page}
    event.done = True
    assert leases.protected_keys() == set()


def test_shared_page_remains_protected_until_every_reader_completes():
    leases = PageReadLeases()
    page = ("request", 9)
    first, second = leases.acquire([page]), leases.acquire([page])
    first_event, second_event = Event(), Event()

    leases.release_after(first, first_event)
    leases.release_after(second, second_event)
    first_event.done = True
    assert leases.protected_keys() == {page}
    second_event.done = True
    assert leases.protected_keys() == set()


def test_wait_requires_released_leases_and_synchronizes_all_readers():
    leases = PageReadLeases()
    lease = leases.acquire([("request", 1)])
    with pytest.raises(RuntimeError, match="before it is released"):
        leases.wait()

    event = Event()
    leases.release_after(lease, event)
    leases.wait()
    assert event.synchronized
    assert leases.protected_keys() == set()


def test_rejects_double_release_and_unknown_lease():
    leases = PageReadLeases()
    lease = leases.acquire([("request", 2)])
    event = Event()
    leases.release_after(lease, event)
    with pytest.raises(ValueError, match="already has"):
        leases.release_after(lease, event)
    event.done = True
    leases.protected_keys()
    with pytest.raises(KeyError, match="unknown"):
        leases.release_after(lease, event)


def test_retired_reader_slot_is_not_recycled_before_completion():
    leases = PageReadLeases()
    deferred, free = [], []
    page = ("request", 3)
    lease = leases.acquire([page])
    deferred.append((page, 17))
    event = Event()
    leases.release_after(lease, event)

    deferred = reclaim_completed_slots(leases, deferred, free)
    assert free == []
    assert deferred == [(page, 17)]
    event.done = True
    deferred = reclaim_completed_slots(leases, deferred, free)
    assert free == [17]
    assert deferred == []


def test_invalidation_defers_a_leased_slot_and_immediately_frees_an_unleased_slot():
    leases = PageReadLeases()
    leased_key, free_key = ("request", 1), ("request", 2)
    lease = leases.acquire([leased_key])
    event = Event()
    leases.release_after(lease, event)
    deferred, free = [], []

    release_page_slot(leases, leased_key, 3, deferred, free)
    release_page_slot(leases, free_key, 4, deferred, free)
    assert deferred == [(leased_key, 3)]
    assert free == [4]

    event.done = True
    assert reclaim_completed_slots(leases, deferred, free) == []
    assert free == [4, 3]
