"""Synchronous, bounded OP-cache oracle for one request and attention layer.

Token IDs stand in for immutable KV entries in an always-available ordered CPU
store. This tests ownership/lifetime semantics, not transfer performance. Shared
worker allocation, Ordered-page reuse and asynchronous events remain separate.
"""

from collections import OrderedDict
from dataclasses import dataclass

from .recall import Page, RecallPlan, plan_recall


class CacheCapacityError(RuntimeError):
    """The complete attention working set cannot fit without evicting active pages."""


@dataclass(frozen=True)
class RecallLease:
    generation: int
    plan: RecallPlan
    gpu_page_ids: tuple[int, ...]
    gpu_hits: int
    cpu_hits: int
    aggregated_tokens: int
    evicted_gpu_ids: tuple[int, ...]


class LayerCache:
    """One-owner FIFO reference, with one outstanding recall lease at a time.

    A recall either fits entirely and commits, or leaves cache state untouched.
    Hits do not refresh FIFO order. GPU victims are demoted to bounded CPU OP
    storage; CPU victims can be regenerated from the canonical ordered store.
    """

    def __init__(
        self,
        *,
        token_count: int,
        gpu_pages: int,
        cpu_pages: int,
        block_size: int = 16,
        threshold_ratio: float = 0.6,
    ):
        for name, value in (("token_count", token_count), ("cpu_pages", cpu_pages)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(gpu_pages) is not int or gpu_pages < 1:
            raise ValueError("gpu_pages must be positive")
        # Reuse the planner's parameter validation.
        plan_recall([], [], block_size=block_size, threshold_ratio=threshold_ratio)
        self.token_count = token_count
        self.gpu_capacity = gpu_pages
        self.cpu_capacity = cpu_pages
        self.block_size = block_size
        self.threshold_ratio = threshold_ratio
        self._gpu: OrderedDict[int, Page] = OrderedDict()
        self._cpu: OrderedDict[int, Page] = OrderedDict()
        self._next_id = 0
        self._generation = 0
        self._active: RecallLease | None = None
        self._closed = False

    @property
    def pages(self) -> tuple[Page, ...]:
        return tuple(self._gpu.values()) + tuple(self._cpu.values())

    def _require_idle(self):
        if self._closed:
            raise RuntimeError("request has been closed")
        if self._active is not None:
            raise RuntimeError("release the active recall before changing cache state")

    def append(self, count: int = 1):
        self._require_idle()
        if type(count) is not int or count < 0:
            raise ValueError("count must be a nonnegative integer")
        self.token_count += count

    def recall(self, selected) -> RecallLease:
        self._require_idle()
        selected = tuple(selected)
        if any(type(t) is not int or not 0 <= t < self.token_count for t in selected):
            raise ValueError("selected ID is outside the canonical ordered store")
        plan = plan_recall(
            selected,
            self.pages,
            block_size=self.block_size,
            threshold_ratio=self.threshold_ratio,
        )
        required = len(plan.reused_pages) + len(plan.aggregated_tokens)
        if required > self.gpu_capacity:
            raise CacheCapacityError(
                f"recall needs {required} pages; budget is {self.gpu_capacity}"
            )
        # Plan on copies, including CPU promotions, before committing any state.
        gpu, cpu = self._gpu.copy(), self._cpu.copy()
        protected = {p.page_id for p in plan.reused_pages}
        gpu_hits = sum(p.tier == "gpu" for p in plan.reused_pages)
        cpu_hits = len(plan.reused_pages) - gpu_hits
        for page in plan.reused_pages:
            if page.tier == "cpu":
                del cpu[page.page_id]
                gpu[page.page_id] = Page(page.page_id, page.tokens, "gpu")
        next_id = self._next_id
        created = []
        for tokens in plan.aggregated_tokens:
            page = Page(next_id, tokens, "gpu")
            gpu[next_id] = page
            protected.add(next_id)
            created.append(next_id)
            next_id += 1
        evicted = []
        for page_id in tuple(gpu):
            if len(gpu) <= self.gpu_capacity:
                break
            if page_id in protected:
                continue
            page = gpu.pop(page_id)
            cpu[page_id] = Page(page_id, page.tokens, "cpu")
            evicted.append(page_id)
        while len(cpu) > self.cpu_capacity:
            cpu.popitem(last=False)
        assert len(gpu) <= self.gpu_capacity
        self._generation += 1
        lease = RecallLease(
            self._generation,
            plan,
            tuple(p.page_id for p in plan.reused_pages) + tuple(created),
            gpu_hits,
            cpu_hits,
            sum(map(len, plan.aggregated_tokens)),
            tuple(evicted),
        )
        self._gpu, self._cpu, self._next_id = gpu, cpu, next_id
        self._active = lease
        return lease

    def release(self, lease: RecallLease):
        # Identity prevents another cache's equal-looking lease being accepted.
        if self._active is not lease:
            raise RuntimeError("lease is stale or belongs to another cache")
        self._active = None

    def close(self):
        self._require_idle()
        self._gpu.clear()
        self._cpu.clear()
        self._closed = True
