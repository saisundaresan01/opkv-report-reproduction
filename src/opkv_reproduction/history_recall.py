"""One-layer lookahead for fixed-cohort eager OPT, with a demand-time control."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from dataclasses import dataclass

import torch

from .masked_attention import masked_paged_attention
from .batch_tables import pad_page_rows


@dataclass
class BatchPages:
    keys: torch.Tensor
    values: torch.Tensor
    tables: torch.Tensor
    masks: torch.Tensor
    moved: list[int]


class HistoryRecall:
    def __init__(
        self,
        canonical,
        plugin,
        pool,
        schedule,
        *,
        batched=False,
        coalesce=False,
        overlap_active_pages=False,
        join_at_attention=False,
        attention=masked_paged_attention,
    ):
        self.canonical, self.plugin, self.pool = canonical, plugin, pool
        self.schedule = schedule
        self.overlap_active_pages = overlap_active_pages
        if overlap_active_pages and (schedule != "worker" or pool is None):
            raise ValueError("active-page overlap requires an OP recall worker")
        self.previous_selection_event_mode = plugin.record_selection_events
        plugin.record_selection_events = overlap_active_pages
        self.join_at_attention = join_at_attention
        if join_at_attention and (
            schedule != "worker" or not coalesce or canonical.async_append
        ):
            raise ValueError(
                "attention-time join requires coalesced worker recall and blocking append"
            )
        self.attention = attention
        self.batched = batched
        self.batch_launches = 0
        self.coalesce = coalesce
        if coalesce and not batched:
            raise ValueError("coalesced history transfers require batched attention")
        self.uploads = 0
        self.cpu_stage = None
        self.cpu_upload_done = None
        if coalesce and pool is None:
            arena = canonical.shared_buffer
            self.cpu_stage = torch.empty(
                arena.shape, dtype=arena.dtype, pin_memory=True
            )
        self.stream = torch.cuda.Stream() if schedule != "demand" else None
        self.executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="opkv-recall")
            if schedule == "worker"
            else None
        )
        self.future = None
        self.last_read = None
        self.ready = None
        self.pending = None
        self.active_reader_lease = None
        self.handles = []
        self.prepared_layers = 0
        self.prepared_rows = 0

    def install(self):
        self.canonical.capture_current = True
        if self.executor is not None and not self.join_at_attention:
            # The FFN can issue while host planning and packing run. Join before
            # the target projection appends to any of the worker's CPU stores.
            for layer in self.plugin.layers[2:]:
                self.handles.append(
                    layer.self_attn.qkv_proj.register_forward_pre_hook(
                        self._before_projection
                    )
                )
        if self.schedule == "lookahead":
            for i, layer in enumerate(self.plugin.layers):
                if 2 <= i + 1 < len(self.plugin.layers):
                    self.handles.append(
                        layer.fc2.register_forward_hook(partial(self._after_ffn, i + 1))
                    )

    def _after_ffn(self, target, module, inputs, output):
        if not self.canonical.step.decode:
            return
        self._start_transfer(target)

    def _before_projection(self, module, inputs):
        self._join_worker()

    def _join_worker(self):
        if self.future is not None:
            self.future.result()
            self.future = None

    @torch.inference_mode()
    def _start_transfer(self, target, lengths=None):
        if self.last_read is None:
            raise RuntimeError("prefetch requires a completed attention dispatch")
        # CPU recall shares a single staging arena with attention; OP recall
        # uses event-backed page leases so it may fill disjoint hot slots.
        with torch.cuda.stream(self.stream):
            if self.overlap_active_pages:
                self.stream.wait_event(self.plugin.selection_event(target))
            else:
                self.stream.wait_event(self.last_read)
            self._prepare(target, early=True, lengths=lengths)
            self.ready = self.stream.record_event()

    def finish_attention(self):
        if self.stream is not None:
            self.last_read = torch.cuda.current_stream().record_event()
            if self.overlap_active_pages and self.active_reader_lease is not None:
                self.pool.reader_leases.release_after(
                    self.active_reader_lease, self.last_read
                )
                self.active_reader_lease = None
            target = self.canonical.current_layer + 1
            if 2 <= target < len(self.plugin.layers):
                if self.executor is not None:
                    if self.future is not None:
                        raise RuntimeError("previous history preparation still active")
                    lengths = None
                    if self.join_at_attention:
                        # Snapshot before the next QKV hook appends a token.
                        # The worker reads IDs in the old prefix; blocking
                        # append writes a disjoint slot in the existing store.
                        lengths = [
                            self.canonical.stores[owner, target].count + 1
                            for owner in self.canonical.step.decode
                        ]
                    self.future = self.executor.submit(
                        self._start_transfer, target, lengths
                    )
                elif self.schedule == "before_ffn":
                    self._start_transfer(target)

    def _prepare(self, layer, *, early, lengths=None):
        from vllm.attention.ops.paged_attn import PagedAttention

        if self.pending is not None:
            raise RuntimeError("unconsumed historical recall")
        owners = self.canonical.step.decode
        stores = [self.canonical.stores[owner, layer] for owner in owners]
        # At demand the current projection has already appended one token.
        if lengths is None:
            lengths = [store.count + int(early) for store in stores]
        selected = self.plugin.host_indices(lengths, layer=layer)
        rows = []
        used_keys = []
        offset = 0
        protection = (
            self.pool.protect_batch(coalesce=self.coalesce)
            if self.pool is not None
            else nullcontext()
        )
        with protection:
            for ids, store, owner, length in zip(
                selected, stores, owners, lengths, strict=True
            ):
                history = ids[:-1]
                if not history.numel():
                    rows.append(None)
                elif self.pool is not None:
                    kwargs = dict(
                        history_length=length - 1,
                        host_tables=self.batched,
                    )
                    if self.overlap_active_pages:
                        recalled = self.pool.recall(
                            (owner, layer),
                            history,
                            store,
                            return_keys=True,
                            **kwargs,
                        )
                        if self.batched:
                            table, mask, moved, keys = recalled
                            rows.append((table, mask, moved))
                        else:
                            kc, vc, table, mask, moved, keys = recalled
                            rows.append((kc, vc, table, mask, moved))
                        used_keys.extend(keys)
                    else:
                        rows.append(
                            self.pool.recall((owner, layer), history, store, **kwargs)
                        )
                else:
                    size = store.block_size
                    blocks = (len(history) + size - 1) // size
                    pages = self.canonical.shared_buffer[:, offset : offset + blocks]
                    if self.cpu_stage is not None:
                        if self.cpu_upload_done is not None:
                            self.cpu_upload_done.synchronize()
                            self.cpu_upload_done = None
                        _, moved = store.pack_selected(
                            history, self.cpu_stage[:, offset : offset + blocks]
                        )
                    else:
                        pages, table, _, moved = store.recall(
                            history,
                            destination=pages,
                            non_blocking=True,
                            device_metadata=not self.batched,
                        )
                        self.uploads += 1
                    if self.batched:
                        rows.append(
                            (
                                list(range(offset, offset + blocks)),
                                [True] * len(history)
                                + [False] * (blocks * size - len(history)),
                                moved,
                            )
                        )
                        offset += blocks
                        continue
                    kc, vc = PagedAttention.split_kv_cache(
                        pages, store.heads, store.dim
                    )
                    mask = (
                        torch.arange(blocks * size, device=pages.device) < len(history)
                    )[None]
                    rows.append((kc, vc, table, mask, moved))
                    offset += blocks
        if self.cpu_stage is not None and offset:
            self._upload_cpu_batch(offset)
        self.prepared_layers += 1
        self.prepared_rows += len(owners)
        if self.batched:
            rows = self._batch_pages(rows, stores[0])
        lease = (
            self.pool.reader_leases.acquire(used_keys)
            if self.overlap_active_pages
            else None
        )
        self.pending = (layer, owners, lengths, selected, rows, lease)

    def _upload_cpu_batch(self, blocks):
        for plane in (0, 1):
            self.canonical.shared_buffer[plane, :blocks].copy_(
                self.cpu_stage[plane, :blocks], non_blocking=True
            )
        self.cpu_upload_done = torch.cuda.current_stream(
            self.canonical.shared_buffer.device
        ).record_event()
        self.uploads += 1

    def _batch_pages(self, rows, store):
        from vllm.attention.ops.paged_attn import PagedAttention

        arena = (
            self.pool.arena if self.pool is not None else self.canonical.shared_buffer
        )
        keys, values = PagedAttention.split_kv_cache(arena, store.heads, store.dim)
        normalized = [row if row is not None else ([], [], 0) for row in rows]
        tables, masks = pad_page_rows(
            [(t, m) for t, m, _ in normalized], store.block_size
        )

        def upload(data, dtype):
            return torch.tensor(data, dtype=dtype, pin_memory=True).to(
                arena.device, non_blocking=True
            )

        return BatchPages(
            keys,
            values,
            upload(tables, torch.int32),
            upload(masks, torch.bool),
            [moved for _, _, moved in normalized],
        )

    def attend_batch(self, pages, query, scale, verify):
        if not pages.tables.shape[1]:
            return self.canonical.current_kv[1]
        self.batch_launches += 1
        return self.attention(
            query,
            pages.keys,
            pages.values,
            pages.tables,
            pages.masks,
            scale=scale,
            validate=verify,
            current_kv=self.canonical.current_kv,
        )

    def consume(self, layer, lengths):
        if self.join_at_attention:
            self._join_worker()
        if self.future is not None:
            raise RuntimeError("target projection did not join the recall worker")
        if self.stream is None:
            self._prepare(layer, early=False)
        elif self.pending is None or self.ready is None:
            raise RuntimeError("missing next-layer historical recall")
        target, owners, expected_lengths, ids, rows, lease = self.pending
        if (target, owners, expected_lengths) != (
            layer,
            self.canonical.step.decode,
            lengths,
        ):
            raise RuntimeError("stale next-layer historical recall")
        if self.stream is not None:
            current = torch.cuda.current_stream()
            current.wait_event(self.ready)
            # Table/mask allocations originate on the transfer stream and can
            # be destroyed by Python before asynchronous attention finishes.
            if self.batched:
                rows.tables.record_stream(current)
                rows.masks.record_stream(current)
            else:
                for row in rows:
                    if row is not None:
                        row[2].record_stream(current)
                        row[3].record_stream(current)
        self.active_reader_lease = lease
        self.pending = self.ready = None
        return ids, rows

    def attend(self, row, prepared, query, scale, verify):
        key, value = (t[row : row + 1] for t in self.canonical.current_kv)
        if prepared is None:
            return value, 0
        kc, vc, table, mask, moved = prepared
        return self.attention(
            query,
            kc,
            vc,
            table,
            mask,
            scale=scale,
            validate=verify,
            current_kv=(key, value),
        ), moved

    def close(self):
        for handle in self.handles:
            handle.remove()
        if self.executor is not None:
            self.executor.shutdown(wait=True)
        if self.stream is not None:
            self.stream.synchronize()
        if self.pool is not None:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream())
            if self.active_reader_lease is not None:
                self.pool.reader_leases.release_after(self.active_reader_lease, event)
                self.active_reader_lease = None
            if self.pending is not None and self.pending[-1] is not None:
                self.pool.reader_leases.release_after(self.pending[-1], event)
            self.pool.reader_leases.wait()
        self.plugin.record_selection_events = self.previous_selection_event_mode
        if self.cpu_upload_done is not None:
            self.cpu_upload_done.synchronize()
        self.pending = self.ready = self.last_read = None
        self.canonical.capture_current = False
