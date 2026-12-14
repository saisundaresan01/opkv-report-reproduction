"""Opt-in native metadata engine for fixed-cohort batched FIFO/LRU recall."""

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch

from .op_pool import OPPool


class NativeOPPool(OPPool):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        library = Path(os.environ["OPKV_NATIVE_POOL_LIBRARY"])
        receipt = json.loads(library.with_suffix(".json").read_text())
        source = Path(__file__).parent / "native/pool.cpp"
        if (
            receipt["source_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest()
            or receipt["binary_sha256"]
            != hashlib.sha256(library.read_bytes()).hexdigest()
        ):
            raise ValueError("native pool binary/source mismatch")
        if len(receipt["cases"]) < 3 or any(
            c["frames_compared"] < 1 for c in receipt["cases"]
        ):
            raise ValueError(
                "native pool lacks independent capacity-pressure validation"
            )
        spec = importlib.util.spec_from_file_location("_opkv_pool", library)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.core = None
        self.owner_ids = {}
        self.request_ids = {}
        self.batch_active = False

    def prepare(self, owners):
        if (
            not (
                (self.cpu_partition or not self.aggregate)
                and self.ordered_reuse
                and self.movement == "staged"
                and self.eviction_policy in ("global_fifo", "global_lru")
            )
            or self.cache_cpu_payloads
            or self.exact_short_reuse
        ):
            raise ValueError(
                "native pool requires FIFO/LRU mixed recall and no CPU payload cache"
            )
        if self.core is None:
            keep_threshold = os.getenv("OPKV_PREFETCH_KEEP_THRESHOLD", "0")
            if keep_threshold not in ("0", "1"):
                raise ValueError("OPKV_PREFETCH_KEEP_THRESHOLD must be 0 or 1")
            extra = (True,) if self.full_prefetch and keep_threshold == "1" else ()
            self.core = self.module.Pool(
                self.hot_pages,
                self.block_size,
                self.threshold_ratio,
                self.cpu_partition.capacity if self.cpu_partition else 1,
                self.eviction_policy == "global_lru",
                self.aggregate,
                self.hot_reuse,
                self.full_prefetch,
                *extra,
            )
        for owner in owners:
            if owner in self.owner_ids:
                raise ValueError("native pool requires a single fixed prefill cohort")
            request = self.request_ids.setdefault(owner[0], len(self.request_ids))
            self.owner_ids[owner] = len(self.owner_ids), request
            self.pages[owner] = None

    def retire(self, owners):
        if owners:
            raise ValueError(
                "native pool does not support mid-cohort request retirement"
            )

    @contextmanager
    def protect_batch(self, *, coalesce=False):
        if self.batch_active or (coalesce and self.full_prefetch):
            raise ValueError("native pool requires non-overlapping compatible batches")
        self.batch_active = True
        self.batch_transfers = [] if coalesce else None
        self.core.begin()
        try:
            yield
            if self.batch_transfers:
                self._transfer(self.batch_transfers)
        finally:
            self.core.end()
            self.batch_transfers = None
            self.batch_active = False

    def recall(
        self,
        owner,
        selected,
        store,
        *,
        history_length=None,
        host_tables=False,
        return_keys=False,
    ):
        if not self.batch_active or not host_tables or return_keys:
            raise ValueError(
                "native recall requires batched host tables without reader leases"
            )
        count = store.count if history_length is None else history_length
        if not 0 < count <= store.count:
            raise ValueError("invalid canonical history")
        owner_id, request_id = self.owner_ids[owner]
        result = self._plan_native(owner_id, request_id, selected, count)
        slots = result.slots
        if len(slots) > self.host_capacity:
            raise RuntimeError("native miss row exceeds host staging")
        if (
            self.batch_transfers is not None
            and len(self.batch_transfers) + len(slots) > self.host_capacity
        ):
            self._transfer(self.batch_transfers)
            self.batch_transfers.clear()
        start = len(self.batch_transfers) if self.batch_transfers is not None else 0
        moved = 0
        if self.full_prefetch:
            from .recall import Page

            tokens = result.tokens
            misses = [
                (
                    Page(
                        pid,
                        tuple(
                            t
                            for t in tokens[
                                i * self.block_size : (i + 1) * self.block_size
                            ]
                            if t >= 0
                        ),
                    ),
                    slot,
                )
                for i, (pid, slot) in enumerate(
                    zip(result.miss_ids, slots, strict=True)
                )
            ]
            moved = self._prefetch_pages(
                owner,
                store,
                count,
                misses,
                dict(zip(result.source_blocks, result.source_slots, strict=True)),
                set(result.created_ids),
            )
        elif slots:
            if not start:
                self._wait_host()
            ids = torch.tensor(result.tokens, dtype=torch.int64)
            if store.host_packer is None:
                raise ValueError("native pool requires the validated host packer")
            moved = store.pack_native(ids, self.host[:, start : start + len(slots)])
            transfers = [(start + i, slot) for i, slot in enumerate(slots)]
            if self.batch_transfers is None:
                self._transfer(transfers)
            else:
                self.batch_transfers.extend(transfers)
        c = result.counts
        names = ("gpu_hits", "cpu_hits", "aggregated_pages", "recalled_pages")
        layer = self.layer_stats.setdefault(
            owner[1], dict.fromkeys((*names, "h2d_bytes"), 0)
        )
        for name, value in zip(names, c[:4], strict=True):
            self.stats[name] += value
            layer[name] += value
        self.stats["h2d_bytes"] += moved
        layer["h2d_bytes"] += moved
        page_bytes = self.host.shape[-1] * 2 * self.host.element_size()
        if not self.full_prefetch:
            assert moved == c[4] * page_bytes
        self.ordered_stats["gpu_hits"] += c[5]
        self.ordered_stats["cpu_hits"] += c[6]
        self.ordered_stats["recalled_pages"] += c[5] + c[6]
        self.ordered_stats["h2d_bytes"] += c[6] * page_bytes
        evictions, cpu, cross, invalidations = self.core.counters()
        self.stats["evictions"] = evictions
        if self.cpu_partition is not None:
            self.cpu_partition.evictions = cpu
            self.cpu_partition.cross_request_evictions = cross
        self.forced_demotions = self.core.forced_demotions()
        self.ordered_stats["invalidations"] = invalidations
        return result.table, result.mask, moved

    def _plan_native(self, owner, request, selected, count):
        return self.core.recall(owner, request, selected.tolist(), count)

    def close(self):
        super().close()
        self.core = None
        self.owner_ids.clear()
        self.request_ids.clear()
