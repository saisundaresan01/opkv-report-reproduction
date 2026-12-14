"""Physical global FIFO hot-page pool over canonical CPU KV."""

from collections import OrderedDict
from contextlib import contextmanager

import torch

from .recall import Page, plan_recall
from .page_index import PageIndex


class OPPool:
    def __init__(
        self,
        *,
        hot_pages,
        scratch_pages,
        heads,
        dim,
        block_size=16,
        dtype=torch.float16,
        device="cuda",
        threshold_ratio=0.6,
        cpu_pages_per_owner=128,
        global_cpu_pages=None,
        movement="native",
        planner="indexed",
        ordered_pass="generic",
        packing="batch",
        cache_cpu_payloads=False,
        hot_reuse=True,
        eviction_policy="global_fifo",
        fair_share_fraction=0.25,
        ordered_reuse=False,
        aggregate=True,
        full_prefetch=False,
        exact_short_reuse=False,
        refresh_short_hits=False,
    ):
        from vllm.attention.ops.paged_attn import PagedAttention

        if hot_pages < 1 or scratch_pages < 1:
            raise ValueError("hot and scratch pools must be nonempty")
        if eviction_policy not in (
            "global_fifo",
            "global_lru",
            "global_mru",
            "request_hit_rate",
        ):
            raise ValueError("unknown GPU page eviction policy")
        from .eviction import RequestHitRateEvictor

        self.eviction_policy = eviction_policy
        self.evictor = (
            RequestHitRateEvictor(
                capacity=hot_pages, fair_share_fraction=fair_share_fraction
            )
            if eviction_policy == "request_hit_rate"
            else None
        )
        if movement not in ("native", "staged"):
            raise ValueError("unknown page movement implementation")
        self.movement = movement
        if planner not in ("indexed", "reference"):
            raise ValueError("unknown page planner")
        if ordered_pass not in ("generic", "direct", "native") or (
            ordered_pass != "generic" and not (ordered_reuse and planner == "indexed")
        ):
            raise ValueError("direct Ordered pass requires the indexed mixed planner")
        if ordered_pass == "native":
            import os
            from .native_retrieval import load_retrieval

            self.native_retrieval = load_retrieval(os.environ["OPKV_RETRIEVAL_LIBRARY"])
        self.ordered_pass = ordered_pass
        self.planner = planner
        if packing not in ("batch", "page"):
            raise ValueError("unknown CPU packing implementation")
        self.packing = packing
        if ordered_reuse and packing != "batch":
            raise ValueError("Ordered-page recall currently requires batch packing")
        if not aggregate and (not ordered_reuse or cache_cpu_payloads):
            raise ValueError(
                "no aggregation requires Ordered recall and no CPU OP cache"
            )
        if full_prefetch and not (
            ordered_reuse
            and aggregate
            and cache_cpu_payloads
            and hot_reuse
            and movement == "staged"
        ):
            raise ValueError(
                "full prefetch requires staged mixed recall with saved hot OP pages"
            )
        self.full_prefetch = full_prefetch
        if exact_short_reuse and not ordered_reuse:
            raise ValueError("short-selection reuse requires mixed Ordered/OP recall")
        self.exact_short_reuse = exact_short_reuse
        if refresh_short_hits and not (
            exact_short_reuse and eviction_policy == "global_fifo"
        ):
            raise ValueError(
                "refreshing short hits requires exact short coverage and FIFO"
            )
        self.refresh_short_hits = refresh_short_hits
        self.source_counts = dict(cpu_pages=0, gpu_pages=0, gathered_slots=0)
        self.ordered_reuse, self.aggregate = ordered_reuse, aggregate
        if ordered_reuse:
            self.planner = f"mixed_{planner}"
        self.ordered_counts = {}
        self.ordered_stats = dict(
            gpu_hits=0, cpu_hits=0, recalled_pages=0, h2d_bytes=0, invalidations=0
        )
        self.hot_pages, self.block_size = hot_pages, block_size
        self.heads, self.dim, self.threshold_ratio = heads, dim, threshold_ratio
        from .cpu_partition import CPUPagePartition

        if global_cpu_pages is not None and not cache_cpu_payloads:
            raise ValueError("global CPU partition requires saved OP payloads")
        self.cpu_partition = (
            CPUPagePartition(global_cpu_pages) if global_cpu_pages is not None else None
        )
        self.cpu_limit = cpu_pages_per_owner
        self.cache_cpu_payloads = cache_cpu_payloads
        if not hot_reuse and not cache_cpu_payloads:
            raise ValueError("disabling GPU reuse requires saved CPU OP payloads")
        self.hot_reuse, self.forced_demotions = hot_reuse, 0
        self.payloads, self.payload_slots = {}, {}
        self.cpu_payload_read_bytes = self.cpu_payload_write_bytes = 0
        self.peak_cpu_payload_bytes = 0
        shape = PagedAttention.get_kv_cache_shape(
            hot_pages + scratch_pages, block_size, heads, dim
        )
        self.arena = torch.empty(shape, dtype=dtype, device=device)
        self.scratch = self.arena[:, hot_pages:]
        self.host_capacity = min(hot_pages, scratch_pages)
        self.mapping_host = torch.empty(
            self.host_capacity, 2, dtype=torch.int64, pin_memory=True
        )
        self.mapping_gpu = torch.empty_like(self.mapping_host, device=device)
        self.pending_copy = None
        self.host = torch.zeros(
            PagedAttention.get_kv_cache_shape(
                self.host_capacity, block_size, heads, dim
            ),
            dtype=dtype,
            pin_memory=True,
        )
        self.stage_k = torch.zeros(block_size, heads, dim, dtype=dtype, pin_memory=True)
        self.stage_v = torch.zeros_like(self.stage_k, pin_memory=True)
        self.batch_k = torch.zeros(
            self.host_capacity * block_size, heads, dim, dtype=dtype, pin_memory=True
        )
        self.batch_v = torch.zeros_like(self.batch_k, pin_memory=True)
        self.batch_keys = None
        from .page_leases import PageReadLeases

        self.reader_leases = PageReadLeases()
        self.deferred_reader_slots = []
        self.batch_transfers = None
        self.transfer_submissions = 0
        self.free = list(range(hot_pages - 1, -1, -1))
        self.resident = OrderedDict()  # (owner, page_id) -> physical slot
        self.pages, self.next_id = {}, 0
        self.stats = dict(
            gpu_hits=0,
            cpu_hits=0,
            aggregated_pages=0,
            h2d_bytes=0,
            recalled_pages=0,
            evictions=0,
        )
        self.layer_stats = {}

    def prepare(self, owners):
        """Reserve per-owner CPU state during prefill, outside decode timing."""
        changed = False
        for owner in owners:
            if owner in self.pages:
                continue
            self.pages[owner] = PageIndex(
                capacity=min(self.cpu_limit, self.cpu_partition.capacity)
                if self.cpu_partition
                else self.cpu_limit,
                block_size=self.block_size,
            )
            changed = True
            if self.evictor is not None:
                self.evictor.register(owner[0])
            if self.cache_cpu_payloads:
                key = None if self.cpu_partition else owner
                if key not in self.payloads:
                    self.payloads[key] = torch.empty(
                        2,
                        self.cpu_partition.capacity
                        if self.cpu_partition
                        else self.cpu_limit,
                        self.host.shape[-1],
                        dtype=self.host.dtype,
                        pin_memory=True,
                    )
                self.payload_slots[owner] = {}
        if changed:
            self.peak_cpu_payload_bytes = max(
                self.peak_cpu_payload_bytes,
                sum(t.numel() * t.element_size() for t in self.payloads.values()),
            )

    def retire(self, owners):
        owners = set(owners)
        reader_keys = self.reader_leases.protected_keys()

        def release_slot(key):
            slot = self.resident.pop(key)
            if key in reader_keys:
                self.deferred_reader_slots.append((key, slot))
            else:
                self.free.append(slot)

        if self.cpu_partition:
            self.cpu_partition.retire(owners)
        for owner in tuple(self.pages):
            if owner[0] in owners:
                self.ordered_counts.pop(owner, None)
                self.payloads.pop(owner, None)
                self.payload_slots.pop(owner, None)
                for page in self.pages.pop(owner):
                    key = (owner, page.page_id)
                    if key in self.resident:
                        release_slot(key)
                        if self.evictor is not None:
                            self.evictor.discard(key)
        # Ordered GPU pages are independent of the bounded OP metadata ring.
        for key in tuple(self.resident):
            if key[0][0] in owners:
                release_slot(key)
                if self.evictor is not None:
                    self.evictor.discard(key)
        if self.evictor is not None:
            for owner in owners:
                self.evictor.retire(owner)
        self._reclaim_reader_slots()

    def _transfer(self, transfers):
        import os

        direct_limit = int(os.getenv("OPKV_DIRECT_UPLOAD_RUNS", "0"))
        if direct_limit:
            from .direct_upload import contiguous_runs, upload_runs

            runs = contiguous_runs(transfers)
            if len(runs) <= direct_limit:
                upload_runs(self.host, self.arena, runs)
                self.transfer_submissions += 1
                self.pending_copy = torch.cuda.current_stream(
                    self.arena.device
                ).record_event()
                return
        self.transfer_submissions += 1
        if self.movement == "native":
            from vllm.attention.ops.paged_attn import PagedAttention

            PagedAttention.swap_blocks(
                self.host, self.arena, torch.tensor(transfers, dtype=torch.int64)
            )
        else:
            from .page_copy import scatter_pages

            count = len(transfers)
            for plane in (0, 1):
                self.scratch[plane, :count].copy_(
                    self.host[plane, :count], non_blocking=True
                )
            self.mapping_host[:count].copy_(
                torch.tensor(
                    [(self.hot_pages + source, target) for source, target in transfers]
                )
            )
            self.mapping_gpu[:count].copy_(self.mapping_host[:count], non_blocking=True)
            scatter_pages(self.arena, self.mapping_gpu[:count])
        self.pending_copy = torch.cuda.Event()
        self.pending_copy.record(torch.cuda.current_stream(self.arena.device))

    def _slot(self, key, protected):
        if key in self.resident:
            if self.eviction_policy == "global_lru":
                self.resident.move_to_end(key)
            return self.resident[key]
        if self.deferred_reader_slots:
            self._reclaim_reader_slots()
        if not self.free:
            local_protected = protected
            readers = self.reader_leases.protected_keys()
            protected = local_protected | readers if readers else local_protected

            def choose_victim(blocked):
                if self.evictor is not None:
                    try:
                        return self.evictor.victim(blocked)
                    except RuntimeError as exc:
                        if "no unprotected GPU page" not in str(exc):
                            raise
                        return None
                from .eviction import global_victim

                return global_victim(
                    self.resident,
                    blocked,
                    newest_first=self.eviction_policy == "global_mru",
                )

            victim = choose_victim(protected)
            if victim is None:
                # The next-layer working set can transiently overlap a live
                # reader. Wait only on this capacity-pressure path, then retry.
                self.reader_leases.wait()
                self._reclaim_reader_slots()
                protected = local_protected.union(self.reader_leases.protected_keys())
                victim = choose_victim(protected)
                if victim is None:
                    raise RuntimeError(
                        "attention working set exceeds the hot-page pool"
                    )
            self.free.append(self.resident.pop(victim))
            if self.evictor is not None:
                self.evictor.discard(victim)
            self.stats["evictions"] += 1
        slot = self.free.pop()
        self.resident[key] = slot
        if self.evictor is not None:
            self.evictor.admit(key, key[0][0])
        return slot

    def _pack(self, store, tokens, host_index):
        from vllm.attention.ops.paged_attn import PagedAttention

        n = len(tokens)
        ids = torch.tensor(tokens, dtype=torch.int64)
        self.stage_k.zero_()
        self.stage_v.zero_()
        torch.index_select(store.keys, 0, ids, out=self.stage_k[:n])
        torch.index_select(store.values, 0, ids, out=self.stage_v[:n])
        kc, vc = PagedAttention.split_kv_cache(self.host, self.heads, self.dim)
        packing = 16 // self.stage_k.element_size()
        kc[host_index].copy_(
            self.stage_k.view(
                self.block_size, self.heads, self.dim // packing, packing
            ).permute(1, 2, 0, 3)
        )
        vc[host_index].copy_(self.stage_v.permute(1, 2, 0))
        return self.host[:, host_index].numel() * self.host.element_size()

    def _native_pack(self, store, pages, host_start):
        flat = []
        for row in pages:
            flat.extend(row)
            flat.extend([-1] * (self.block_size - len(row)))
        ids = torch.tensor(flat, dtype=torch.int64)
        return store.pack_native(
            ids, self.host[:, host_start : host_start + len(pages)]
        )

    def _pack_batch(self, store, pages, host_start=0):
        from vllm.attention.ops.paged_attn import PagedAttention

        if store.host_packer is not None:
            return self._native_pack(store, pages, host_start)
        flat, valid = [], []
        for tokens in pages:
            padding = self.block_size - len(tokens)
            flat.extend(tokens + (0,) * padding)
            valid.extend([True] * len(tokens) + [False] * padding)
        count, padded = len(pages), len(flat)
        ids = torch.tensor(flat, dtype=torch.int64)
        keys, values = self.batch_k[:padded], self.batch_v[:padded]
        torch.index_select(store.keys, 0, ids, out=keys)
        torch.index_select(store.values, 0, ids, out=values)
        if not all(valid):
            invalid = ~torch.tensor(valid, dtype=torch.bool)
            keys[invalid] = 0
            values[invalid] = 0
        kc, vc = PagedAttention.split_kv_cache(self.host, self.heads, self.dim)
        packing = 16 // keys.element_size()
        kc[host_start : host_start + count].copy_(
            keys.view(
                count, self.block_size, self.heads, self.dim // packing, packing
            ).permute(0, 2, 3, 1, 4)
        )
        vc[host_start : host_start + count].copy_(
            values.view(count, self.block_size, self.heads, self.dim).permute(
                0, 2, 3, 1
            )
        )
        return self.host[:, :count].numel() * self.host.element_size()

    def _load_payloads(self, owner, slots, host_start=0):
        count = len(slots)
        torch.index_select(
            self.payloads[None if self.cpu_partition else owner],
            1,
            torch.tensor(slots),
            out=self.host[:, host_start : host_start + count],
        )
        moved = self.host[:, :count].numel() * self.host.element_size()
        self.cpu_payload_read_bytes += moved
        return moved

    def _pack_ordered_batch(self, store, pages, host_start):
        """Copy whole sequential CPU pages; perform no selected-token gather."""
        from vllm.attention.ops.paged_attn import PagedAttention

        if store.host_packer is not None:
            return self._native_pack(store, pages, host_start)
        count = len(pages)
        padded = count * self.block_size
        keys, values = self.batch_k[:padded], self.batch_v[:padded]
        for i, tokens in enumerate(pages):
            start, n = tokens[0], len(tokens)
            target = i * self.block_size
            keys[target : target + n].copy_(store.keys[start : start + n])
            values[target : target + n].copy_(store.values[start : start + n])
            keys[target + n : target + self.block_size].zero_()
            values[target + n : target + self.block_size].zero_()
        kc, vc = PagedAttention.split_kv_cache(self.host, self.heads, self.dim)
        packing = 16 // keys.element_size()
        kc[host_start : host_start + count].copy_(
            keys.view(
                count, self.block_size, self.heads, self.dim // packing, packing
            ).permute(0, 2, 3, 1, 4)
        )
        vc[host_start : host_start + count].copy_(
            values.view(count, self.block_size, self.heads, self.dim).permute(
                0, 2, 3, 1
            )
        )
        return self.host[:, :count].numel() * self.host.element_size()

    def _invalidate_ordered_tail(self, owner, count):
        previous = self.ordered_counts.get(owner)
        if previous is not None:
            if count < previous:
                raise RuntimeError(
                    "canonical history shrank without request retirement"
                )
            if count != previous and previous % self.block_size:
                key = (owner, -1 - (previous - 1) // self.block_size)
                if key in self.resident:
                    slot = self.resident.pop(key)
                    from .page_leases import release_page_slot

                    release_page_slot(
                        self.reader_leases,
                        key,
                        slot,
                        self.deferred_reader_slots,
                        self.free,
                    )
                    if self.evictor is not None:
                        self.evictor.discard(key)
                    self.ordered_stats["invalidations"] += 1
        self.ordered_counts[owner] = count

    def _save_payload(self, owner, page_id, position, host_index):
        self.payloads[None if self.cpu_partition else owner][:, position].copy_(
            self.host[:, host_index]
        )
        self.payload_slots[owner][page_id] = position
        self.cpu_payload_write_bytes += (
            self.host[:, 0].numel() * self.host.element_size()
        )

    def _plan(self, owner, selected, token_count):
        previous = self.pages[owner]
        if self.ordered_reuse:
            from .ordered import (
                _finish_ordered_pass,
                direct_ordered_pass,
                plan_mixed_recall,
            )

            self._invalidate_ordered_tail(owner, token_count)
            ratio = self.threshold_ratio
            if self.exact_short_reuse:
                # A short request may reuse a page only if it can cover all
                # of its IDs. Masks still expose exactly the selected tokens.
                ratio = min(ratio, len(selected) / self.block_size)
            options = dict(
                token_count=token_count,
                block_size=self.block_size,
                threshold_ratio=ratio,
                aggregate=self.aggregate,
            )
            if self.planner == "mixed_indexed":
                if not self.aggregate and previous.count:
                    raise RuntimeError("no-aggregation recall contains OP metadata")
                if self.ordered_pass == "native":
                    from .native_retrieval import native_plan

                    return native_plan(
                        self.native_retrieval,
                        previous,
                        selected,
                        token_count=token_count,
                        threshold_ratio=ratio,
                        owner=owner,
                        resident=self.resident,
                        aggregate=self.aggregate,
                        full_prefetch=self.full_prefetch,
                    )
                op_plan = previous.plan(
                    selected,
                    token_count=token_count,
                    threshold_ratio=1 / self.block_size
                    if self.full_prefetch
                    else ratio,
                    is_gpu=lambda pid: (owner, pid) in self.resident,
                )
                if self.ordered_pass == "direct":
                    return direct_ordered_pass(
                        op_plan,
                        is_gpu=lambda block: (owner, -1 - block) in self.resident,
                        **options,
                    )
            options["gpu_ordered"] = [
                block
                for block in range(
                    (token_count + self.block_size - 1) // self.block_size
                )
                if (owner, -1 - block) in self.resident
            ]
            if self.planner == "mixed_indexed":
                return _finish_ordered_pass(op_plan, **options)
            return plan_mixed_recall(
                selected,
                [
                    Page(
                        p.page_id,
                        p.tokens,
                        "gpu" if (owner, p.page_id) in self.resident else "cpu",
                    )
                    for p in previous
                ],
                full_prefetch=self.full_prefetch,
                **options,
            )
        elif self.planner == "indexed":
            return previous.plan(
                selected,
                token_count=token_count,
                threshold_ratio=self.threshold_ratio,
                is_gpu=lambda pid: (owner, pid) in self.resident,
            )
        else:
            candidates = [
                Page(
                    p.page_id,
                    p.tokens,
                    "gpu" if (owner, p.page_id) in self.resident else "cpu",
                )
                for p in previous
            ]
            return plan_recall(
                selected,
                candidates,
                block_size=self.block_size,
                threshold_ratio=self.threshold_ratio,
            )

    def _wait_host(self):
        if self.pending_copy is not None:
            self.pending_copy.synchronize()

    def _prefetch_pages(self, owner, store, count, misses, source_slots, created):
        """Move whole source pages; assemble residual OP pages entirely on device."""
        from itertools import groupby
        from vllm.attention.ops.paged_attn import PagedAttention
        from .page_copy import gather_slots

        size = self.block_size
        moved = 0
        cached = [(p, slot) for p, slot in misses if p.page_id not in created]
        for ordered, run in groupby(cached, key=lambda item: item[0].page_id < 0):
            run = list(run)
            for start in range(0, len(run), self.host_capacity):
                chunk = run[start : start + self.host_capacity]
                self._wait_host()
                if ordered:
                    moved += self._pack_ordered_batch(
                        store, [p.tokens for p, _ in chunk], 0
                    )
                elif self.cache_cpu_payloads:
                    moved += self._load_payloads(
                        owner, [self.payload_slots[owner][p.page_id] for p, _ in chunk]
                    )
                else:
                    moved += self._pack_batch(store, [p.tokens for p, _ in chunk], 0)
                self._transfer([(i, slot) for i, (_, slot) in enumerate(chunk)])

        # Destination OP pages and borrowed Ordered pages are protected during
        # admission. Scratch copies may be overwritten after their gather.
        by_block = {}
        for p, slot in misses:
            if p.page_id in created:
                for i, token in enumerate(p.tokens):
                    block, offset = divmod(token, size)
                    by_block.setdefault(block, []).append((offset, slot * size + i))
        kc, vc = PagedAttention.split_kv_cache(self.arena, self.heads, self.dim)

        def gather(sources):
            pairs = [
                (slot * size + offset, dst)
                for block, slot in sources
                for offset, dst in by_block[block]
            ]
            mapping = torch.tensor(pairs, dtype=torch.int32, pin_memory=True).to(
                device=self.arena.device, non_blocking=True
            )
            gather_slots(kc, vc, mapping)
            self.source_counts["gathered_slots"] += len(pairs)

        if source_slots:
            gather(source_slots.items())
        cold = [block for block in by_block if block not in source_slots]
        for start in range(0, len(cold), self.host_capacity):
            blocks = cold[start : start + self.host_capacity]
            self._wait_host()
            pages = [
                tuple(range(block * size, min((block + 1) * size, count)))
                for block in blocks
            ]
            moved += self._pack_ordered_batch(store, pages, 0)
            for plane in range(2):
                self.scratch[plane, : len(blocks)].copy_(
                    self.host[plane, : len(blocks)], non_blocking=True
                )
            gather((block, self.hot_pages + i) for i, block in enumerate(blocks))
            self.pending_copy = torch.cuda.Event()
            self.pending_copy.record(torch.cuda.current_stream(self.arena.device))
        self.source_counts["cpu_pages"] += len(cold)
        self.source_counts["gpu_pages"] += len(source_slots)
        return moved

    def _demote_op_pages(self):
        protected_readers = self.reader_leases.protected_keys()

        def free_or_defer(key, slot):
            if key in protected_readers:
                self.deferred_reader_slots.append((key, slot))
            else:
                self.free.append(slot)

        if self.ordered_reuse:
            for key in tuple(self.resident):
                if key[1] >= 0:
                    free_or_defer(key, self.resident.pop(key))
                    self.forced_demotions += 1
                    if self.evictor is not None:
                        self.evictor.discard(key)
        else:
            self.forced_demotions += len(self.resident)
            for key, slot in tuple(self.resident.items()):
                free_or_defer(key, slot)
            self.resident.clear()
            if self.evictor is not None:
                self.evictor.clear_pages()

    def _reclaim_reader_slots(self):
        from .page_leases import reclaim_completed_slots

        self.deferred_reader_slots = reclaim_completed_slots(
            self.reader_leases, self.deferred_reader_slots, self.free
        )

    @contextmanager
    def protect_batch(self, *, coalesce=False):
        """Keep every row's slots valid until the batch of tables is constructed.

        Consumers run before the next pool write (a stream event enforces this
        for lookahead). Expiring a live metadata entry cannot release its slot
        to another row while these tables are being built.
        """
        if self.batch_keys is not None:
            raise ValueError("overlapping batch construction")
        if not self.hot_reuse:
            # Previous readers precede this group's writes. OP slots allocated
            # by this batch remain protected until all its rows have attended.
            self._demote_op_pages()
        if coalesce and (self.full_prefetch or self.movement != "staged"):
            raise ValueError("coalesced uploads require selective staged movement")
        self.batch_transfers = [] if coalesce else None
        self.batch_keys = set()
        self.deferred_slots = []
        try:
            yield
            if self.batch_transfers:
                self._transfer(self.batch_transfers)
        finally:
            self.batch_transfers = None
            self.free.extend(self.deferred_slots)
            self.deferred_slots = []
            self.batch_keys = None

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
        from vllm.attention.ops.paged_attn import PagedAttention

        count = store.count if history_length is None else history_length
        if not 0 < count <= store.count:
            raise ValueError("history length outside canonical state")
        selected = selected.tolist()
        if (
            not selected
            or len(set(selected)) != len(selected)
            or min(selected) < 0
            or max(selected) >= count
        ):
            raise ValueError("OP selection must contain unique valid canonical IDs")
        if owner not in self.pages:
            self.prepare([owner])
        if not self.hot_reuse and self.batch_keys is None:
            self._demote_op_pages()
        previous = self.pages[owner]
        plan = self._plan(owner, selected, count)
        if (
            self.refresh_short_hits
            and len(selected) < self.threshold_ratio * self.block_size
        ):
            for page in plan.reused_pages:
                if page.tier == "gpu":
                    self.resident.move_to_end((owner, page.page_id))

        new_pages = []
        for tokens in plan.aggregated_tokens:
            new_pages.append(Page(self.next_id, tokens))
            self.next_id += 1
        used = list(plan.reused_pages) + new_pages
        masks = list(plan.reused_masks) + [
            tuple(True for _ in p.tokens) for p in new_pages
        ]
        if len(used) > self.hot_pages:
            raise RuntimeError("OP plan cannot fit the configured physical pool")
        gpu_hits = sum(p.tier == "gpu" for p in plan.reused_pages)
        if self.evictor is not None:
            self.evictor.observe(owner[0], gpu_hits=gpu_hits, recalled_pages=len(used))
        protected = {(owner, p.page_id) for p in used}
        if self.batch_keys is not None:
            self.batch_keys.update(protected)
            protected = self.batch_keys
        if self.full_prefetch:
            source_blocks = {
                t // self.block_size for page in new_pages for t in page.tokens
            }
            source_slots = {
                b: self.resident[owner, -1 - b]
                for b in source_blocks
                if (owner, -1 - b) in self.resident
            }
            protected = protected.union((owner, -1 - b) for b in source_slots)
        coarse_misses = []
        table, valid, moved = [], [], 0
        host_start = 0
        if self.batch_transfers is not None:
            misses = len(used) - gpu_hits
            if misses > self.host_capacity:
                raise RuntimeError("one row exceeds host staging capacity")
            if len(self.batch_transfers) + misses > self.host_capacity:
                self._transfer(self.batch_transfers)
                self.batch_transfers.clear()
            host_start = len(self.batch_transfers)
        transfers = []
        missing_pages = []
        cached_slots, host_locations = [], {}
        for page, mask in zip(used, masks):
            key = (owner, page.page_id)
            hit = key in self.resident
            slot = self._slot(key, protected)
            if not hit and self.full_prefetch:
                coarse_misses.append((page, slot))
            elif not hit:
                if not transfers and not host_start and self.pending_copy is not None:
                    self.pending_copy.synchronize()
                if len(transfers) >= self.host_capacity:
                    raise RuntimeError(
                        "OP miss batch exceeds the reserved host staging capacity"
                    )
                host_index = host_start + len(transfers)
                if (
                    self.cache_cpu_payloads
                    and page.page_id in self.payload_slots[owner]
                ):
                    cached_slots.append(self.payload_slots[owner][page.page_id])
                else:
                    host_locations[page.page_id] = host_index
                    if self.packing == "page":
                        moved += self._pack(store, page.tokens, host_index)
                    missing_pages.append((page.tokens, host_index, page.page_id < 0))
                transfers.append((host_index, slot))
            table.append(slot)
            valid.extend(mask + (False,) * (self.block_size - len(mask)))
        if transfers:
            if cached_slots:
                moved += self._load_payloads(owner, cached_slots, host_start)
            if self.packing == "batch" and missing_pages:
                from itertools import groupby

                # Type-first planning keeps cached payloads at the front. Pack
                # consecutive miss runs separately so Ordered pages use whole-
                # page copies and only OP pages use token-level gathers.
                for ordered, run in groupby(missing_pages, key=lambda item: item[2]):
                    run = list(run)
                    pack = self._pack_ordered_batch if ordered else self._pack_batch
                    moved += pack(store, [item[0] for item in run], run[0][1])
            if self.batch_transfers is None:
                self._transfer(transfers)
            else:
                self.batch_transfers.extend(transfers)
        if self.full_prefetch:
            moved = self._prefetch_pages(
                owner,
                store,
                count,
                coarse_misses,
                source_slots,
                {p.page_id for p in new_pages},
            )
        counts = dict(
            gpu_hits=gpu_hits,
            cpu_hits=sum(p.tier == "cpu" for p in plan.reused_pages),
            aggregated_pages=len(new_pages),
            recalled_pages=len(used),
            h2d_bytes=moved,
        )
        used_keys = tuple((owner, page.page_id) for page in used)
        if self.ordered_reuse:
            ordered_gpu = sum(
                p.page_id < 0 and p.tier == "gpu" for p in plan.reused_pages
            )
            ordered_cpu = sum(
                p.page_id < 0 and p.tier == "cpu" for p in plan.reused_pages
            )
            self.ordered_stats["gpu_hits"] += ordered_gpu
            self.ordered_stats["cpu_hits"] += ordered_cpu
            self.ordered_stats["recalled_pages"] += ordered_gpu + ordered_cpu
            self.ordered_stats["h2d_bytes"] += (
                ordered_cpu * self.host[:, 0].numel() * self.host.element_size()
            )
        layer_stats = self.layer_stats.setdefault(owner[1], dict.fromkeys(counts, 0))
        for name, value in counts.items():
            self.stats[name] += value
            layer_stats[name] += value
        for i, new_page in enumerate(new_pages):
            if self.full_prefetch:
                # Save the same CPU OP cache as selective recall. Its local
                # write is independent of the GPU source-page transfer.
                host_index = i % self.host_capacity
                if host_index == 0:
                    self._wait_host()
                    self._pack_batch(
                        store, [p.tokens for p in new_pages[i : i + self.host_capacity]]
                    )
                host_locations[new_page.page_id] = host_index
            if self.cpu_partition:
                position, key = self.cpu_partition.admit(owner, new_page.page_id)
                if key is not None:
                    old_owner, old_id = key
                    if self.pages[old_owner].pop_oldest().page_id != old_id:
                        raise RuntimeError("global CPU FIFO and layer index disagree")
                previous.append_growing(new_page, self.cpu_partition.capacity)
            else:
                position = (previous.start + previous.count) % self.cpu_limit
                expired = previous.append(new_page)
                key = (owner, expired.page_id) if expired is not None else None
            if self.cache_cpu_payloads:
                self._save_payload(
                    owner, new_page.page_id, position, host_locations[new_page.page_id]
                )
            if key is not None:
                if self.cache_cpu_payloads:
                    del self.payload_slots[key[0]][key[1]]
                if key in self.resident:
                    slot = self.resident.pop(key)
                    if key in self.reader_leases.protected_keys():
                        self.deferred_reader_slots.append((key, slot))
                    else:
                        slots = (
                            self.deferred_slots
                            if self.batch_keys is not None and key in protected
                            else self.free
                        )
                        slots.append(slot)
                    if self.evictor is not None:
                        self.evictor.discard(key)
        if host_tables:
            return (
                (table, valid, moved, used_keys)
                if return_keys
                else (table, valid, moved)
            )
        device = self.arena.device
        kc, vc = PagedAttention.split_kv_cache(self.arena, self.heads, self.dim)

        def metadata(values, dtype):
            if self.batch_keys is None:
                return torch.tensor([values], device=device, dtype=dtype)
            return torch.tensor([values], pin_memory=True, dtype=dtype).to(
                device, non_blocking=True
            )

        result = (
            kc,
            vc,
            metadata(table, torch.int32),
            metadata(valid, torch.bool),
            moved,
        )
        return (*result, used_keys) if return_keys else result

    def close(self):
        self.reader_leases.wait()
        self._reclaim_reader_slots()
        if self.pending_copy is not None:
            self.pending_copy.synchronize()
            self.pending_copy = None
        self.transfer_submissions = 0
        self.source_counts = dict.fromkeys(self.source_counts, 0)
        self.pages.clear()
        if self.deferred_reader_slots:
            raise RuntimeError("GPU page slots remain leased during pool cleanup")
        self.ordered_counts.clear()
        self.ordered_stats = dict.fromkeys(self.ordered_stats, 0)
        if self.cpu_partition:
            self.cpu_partition.reset()
        self.payloads.clear()
        self.payload_slots.clear()
        self.cpu_payload_read_bytes = self.cpu_payload_write_bytes = 0
        self.peak_cpu_payload_bytes = 0
        self.forced_demotions = 0
        self.resident.clear()
        if self.evictor is not None:
            self.evictor.clear()
        self.layer_stats.clear()
        self.free = list(range(self.hot_pages - 1, -1, -1))
