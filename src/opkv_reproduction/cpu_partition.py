"""Fixed-size CPU OP partition with OPKV §3.4.2 request arbitration."""

from collections import deque
from heapq import heapify


class CPUPagePartition:
    def __init__(self, capacity):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("CPU OP partition requires a positive page capacity")
        self.capacity = capacity
        self.reset()

    def reset(self):
        self.free = list(reversed(range(self.capacity)))
        self.requests = {}
        self.evictions = 0
        self.cross_request_evictions = 0

    def admit(self, owner, page_id):
        """Return the physical slot and any (owner, page ID) removed.

        An owner is ((request ID, sequence ID), layer). Global page IDs are
        strictly increasing. Oldest page ID breaks equal request-size ties.
        """
        request = owner[0][0]
        expired = None
        if self.free:
            slot = self.free.pop()
        else:
            # The heap has one entry per active request. Rebuild at saturation
            # to avoid accumulating stale priorities during variable arrivals.
            heap = [(-len(q), q[0][1], r) for r, q in self.requests.items()]
            heapify(heap)
            victim = heap[0][2]
            queue = self.requests[victim]
            old_owner, old_id, slot = queue.popleft()
            expired = old_owner, old_id
            self.evictions += 1
            self.cross_request_evictions += victim != request
            if not queue:
                del self.requests[victim]
        self.requests.setdefault(request, deque()).append((owner, page_id, slot))
        return slot, expired

    def retire(self, sequences):
        for request in {seq[0] for seq in sequences}:
            kept = deque()
            for entry in self.requests.pop(request, ()):
                if entry[0][0] in sequences:
                    self.free.append(entry[2])
                else:
                    kept.append(entry)
            if kept:
                self.requests[request] = kept
