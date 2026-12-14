"""Event-backed leases for GPU pages that an attention kernel may still read."""

from threading import RLock


class PageReadLeases:
    def __init__(self):
        self._lock = RLock()
        self._next_id = 0
        self._leases = {}

    def acquire(self, keys):
        keys = frozenset(keys)
        with self._lock:
            lease = self._next_id
            self._next_id += 1
            self._leases[lease] = (keys, None)
        return lease

    def release_after(self, lease, event):
        with self._lock:
            if lease not in self._leases:
                raise KeyError("unknown or completed page-read lease")
            keys, previous = self._leases[lease]
            if previous is not None:
                raise ValueError("page-read lease already has a completion event")
            self._leases[lease] = (keys, event)

    def protected_keys(self):
        with self._lock:
            completed = [
                lease
                for lease, (_, event) in self._leases.items()
                if event is not None and event.query()
            ]
            for lease in completed:
                del self._leases[lease]
            return set().union(*(keys for keys, _ in self._leases.values()))

    def wait(self):
        with self._lock:
            if any(event is None for _, event in self._leases.values()):
                raise RuntimeError("cannot wait for a page lease before it is released")
            events = [event for _, event in self._leases.values()]
        for event in events:
            event.synchronize()
        self.protected_keys()


def reclaim_completed_slots(leases, deferred, free):
    protected = leases.protected_keys()
    keep = []
    for key, slot in deferred:
        if key in protected:
            keep.append((key, slot))
        else:
            free.append(slot)
    return keep


def release_page_slot(leases, key, slot, deferred, free):
    if key in leases.protected_keys():
        deferred.append((key, slot))
    else:
        free.append(slot)
