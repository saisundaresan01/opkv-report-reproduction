"""Per-request hit-rate priority with FIFO pages and a soft resident floor."""

from collections import OrderedDict
from dataclasses import dataclass, field
import math


def global_victim(resident, protected, *, newest_first=False):
    """Choose an unprotected page in insertion order, or reverse insertion order."""
    pages = reversed(resident) if newest_first else iter(resident)
    return next((key for key in pages if key not in protected), None)


@dataclass
class RequestPages:
    hits: int = 0
    recalled: int = 0
    pages: OrderedDict = field(default_factory=OrderedDict)


class RequestHitRateEvictor:
    def __init__(self, *, capacity, fair_share_fraction=0.25):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("positive integer GPU page capacity is required")
        if not math.isfinite(fair_share_fraction) or not 0 <= fair_share_fraction <= 1:
            raise ValueError("fair share fraction must lie in [0,1]")
        self.capacity = capacity
        self.fair_share_fraction = fair_share_fraction
        self.requests = {}
        self.page_requests = {}
        self.ordinal = 0
        self.fairness_relaxations = 0

    def register(self, request):
        if request not in self.requests:
            self.requests[request] = RequestPages()

    def observe(self, request, *, gpu_hits, recalled_pages):
        if (
            type(gpu_hits) is not int
            or type(recalled_pages) is not int
            or not 0 <= gpu_hits <= recalled_pages
        ):
            raise ValueError("page hits must be integers within recalled-page count")
        self.register(request)
        state = self.requests[request]
        state.hits += gpu_hits
        state.recalled += recalled_pages

    def admit(self, key, request):
        """Record one new GPU residency; hits do not refresh FIFO order."""
        if key in self.page_requests:
            raise ValueError("page is already resident")
        if len(self.page_requests) >= self.capacity:
            raise RuntimeError("evict a page before admitting beyond capacity")
        self.register(request)
        self.requests[request].pages[key] = self.ordinal
        self.page_requests[key] = request
        self.ordinal += 1

    def discard(self, key):
        if key not in self.page_requests:
            return False
        request = self.page_requests.pop(key)
        del self.requests[request].pages[key]
        return True

    @property
    def resident_floor(self):
        if not self.requests:
            return 0
        return int(self.capacity * self.fair_share_fraction / len(self.requests))

    def victim(self, protected):
        """Lowest-hit request, then its oldest unprotected page.

        Equal hit fractions are compared with integer products and break ties by
        oldest admission. Relax the floor only if every candidate is at/below it;
        a soft fairness rule must not make a fitting attention working set fail.
        """
        candidates = []
        for state in self.requests.values():
            page = next(((key,) for key in state.pages if key not in protected), None)
            if page is not None:
                candidates.append((page[0], state))
        if not candidates:
            raise RuntimeError("no unprotected GPU page can be evicted")
        eligible = [
            pair for pair in candidates if len(pair[1].pages) > self.resident_floor
        ]
        if not eligible:
            eligible = candidates
            self.fairness_relaxations += 1
        best_key, best = eligible[0]
        for key, state in eligible[1:]:
            left = state.hits * max(best.recalled, 1)
            right = best.hits * max(state.recalled, 1)
            if left < right or (
                left == right and state.pages[key] < best.pages[best_key]
            ):
                best_key, best = key, state
        return best_key

    def retire(self, request):
        state = self.requests.pop(request, None)
        if state is not None:
            for key in state.pages:
                del self.page_requests[key]

    def clear_pages(self):
        for state in self.requests.values():
            state.pages.clear()
        self.page_requests.clear()

    def clear(self):
        self.requests.clear()
        self.page_requests.clear()
        self.ordinal = self.fairness_relaxations = 0
