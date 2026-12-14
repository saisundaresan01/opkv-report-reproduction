"""Capture canonical CPU KV from actual OPT projections during prefill/decode."""

from contextlib import nullcontext

import torch

from .budget import resident_dense_count
from .cpu_recall import CPURecallStore


class CanonicalCPU:
    def __init__(
        self,
        model,
        *,
        capacity=2048,
        recall_tokens=2048,
        block_size=16,
        gpu_buffer=None,
        keep_full_layers=False,
        dense_cpu_pages=False,
        async_append=False,
    ):
        self.model, self.capacity = model, capacity
        self.recall_tokens, self.block_size = recall_tokens, block_size
        self.resident_full_layers = resident_dense_count(keep_full_layers)
        self.dense_cpu_pages = dense_cpu_pages
        self.async_append = async_append
        self.append_stream = None
        self.async_append_bytes = self.async_append_batches = 0
        self.peak_resident_full_bytes = 0
        self.stores, self.handles = {}, []
        self.buffers = {}
        self.shared_buffer = gpu_buffer
        self.step = self.metadata = self.current_layer = None
        self.capture_current = False
        self.current_kv = None
        self.retired_native_packed_bytes = 0
        self.retired = 0
        self.peak_gpu_bytes = 0
        self.prepared_stores = None

    def prepare_fixed_cohort(self, batch):
        """Allocate the fixed-cohort cache before timing, as stock FlexGen does."""
        from vllm.attention.ops.paged_attn import PagedAttention

        if self.prepared_stores is not None or self.stores or batch < 1:
            raise ValueError("fixed-cohort stores must be prepared once before prefill")
        if self.resident_full_layers:
            raise ValueError(
                "fixed-cohort preparation currently requires CPU-resident KV"
            )
        layers = self.model.model.decoder.layers
        first = layers[0].self_attn
        heads, dim = first.num_heads, first.head_dim
        weight = first.qkv_proj.weight
        shape = PagedAttention.get_kv_cache_shape(
            (self.capacity + self.block_size - 1) // self.block_size,
            self.block_size,
            heads,
            dim,
        )
        self.shared_buffer = torch.empty(
            shape, dtype=weight.dtype, device=weight.device
        )
        self.prepared_stores = {}
        for layer_id, layer in enumerate(layers):
            attention = layer.self_attn
            if attention.num_heads != heads or attention.head_dim != dim:
                raise ValueError("fixed-cohort preparation requires uniform heads")
            allowance = (
                self.recall_tokens(layer_id)
                if callable(self.recall_tokens)
                else self.recall_tokens
            )
            for row in range(batch):
                self.prepared_stores[layer_id, row] = CPURecallStore(
                    capacity=self.capacity,
                    max_recall_tokens=allowance,
                    heads=heads,
                    dim=dim,
                    block_size=self.block_size,
                    dtype=weight.dtype,
                    device=weight.device,
                    gpu_pages=self.shared_buffer,
                    dense_cpu_pages=self.dense_cpu_pages and layer_id < 2,
                )

    def begin_step(self, step, metadata):
        self.step, self.metadata = step, metadata
        for owner in step.retired:
            self.buffers.pop(owner, None)
        for key in tuple(self.stores):
            if key[0] in step.retired:
                self.stores[key].wait_for_append()
                self.retired_native_packed_bytes += self.stores[key].native_packed_bytes
                del self.stores[key]
                self.retired += 1

    def install(self):
        if self.handles:
            raise RuntimeError("canonical hooks are already installed")
        for layer_id, layer in enumerate(self.model.model.decoder.layers):

            def capture(
                module, args, output, layer_id=layer_id, attention=layer.self_attn
            ):
                qkv = output[0]
                # InfiniGen calibration calls this projection with a 3D input.
                # Actual packed vLLM execution uses [tokens, hidden].
                if qkv.ndim != 2:
                    return
                self._capture(layer_id, attention, qkv)

            self.handles.append(layer.self_attn.qkv_proj.register_forward_hook(capture))

    @torch.inference_mode()
    def _capture(self, layer_id, attention, qkv):
        if self.step is None:
            raise RuntimeError("canonical projection has no request context")
        self.current_layer = layer_id
        heads, dim = attention.num_heads, attention.head_dim
        _, keys, values = qkv.chunk(3, -1)
        keys, values = keys.reshape(-1, heads, dim), values.reshape(-1, heads, dim)
        starts = self.metadata.query_start_loc.tolist() if self.step.prefill else []
        for row, owner in enumerate(self.step.prefill):
            if (owner, layer_id) in self.stores:
                raise RuntimeError(
                    "chunked prefill is not supported by canonical capture"
                )
            from vllm.attention.ops.paged_attn import PagedAttention

            if owner not in self.buffers:
                shape = PagedAttention.get_kv_cache_shape(
                    (self.capacity + self.block_size - 1) // self.block_size,
                    self.block_size,
                    heads,
                    dim,
                )
                if self.shared_buffer is None:
                    self.shared_buffer = torch.empty(
                        shape, dtype=keys.dtype, device=keys.device
                    )
                self.buffers[owner] = self.shared_buffer
            self.peak_gpu_bytes = max(
                self.peak_gpu_bytes,
                sum(
                    t.numel() * t.element_size()
                    for t in {t.data_ptr(): t for t in self.buffers.values()}.values()
                ),
            )
            allowance = (
                self.recall_tokens(layer_id)
                if callable(self.recall_tokens)
                else self.recall_tokens
            )
            keep_full = layer_id < self.resident_full_layers
            if self.prepared_stores is not None:
                try:
                    store = self.prepared_stores.pop((layer_id, row))
                except KeyError as exc:
                    raise ValueError(
                        "prepared cache requires one fixed prefill cohort"
                    ) from exc
            else:
                store = CPURecallStore(
                    capacity=self.capacity,
                    max_recall_tokens=allowance,
                    heads=heads,
                    dim=dim,
                    block_size=self.block_size,
                    dtype=keys.dtype,
                    device=keys.device,
                    gpu_pages=None if keep_full else self.buffers[owner],
                    keep_full=keep_full,
                    dense_cpu_pages=self.dense_cpu_pages
                    and layer_id < 2
                    and not keep_full,
                )
            store.append(
                keys[starts[row] : starts[row + 1]],
                values[starts[row] : starts[row + 1]],
            )
            self.stores[owner, layer_id] = store
            if keep_full:
                self.peak_resident_full_bytes = max(
                    self.peak_resident_full_bytes,
                    sum(
                        s.gpu_pages.numel() * s.gpu_pages.element_size()
                        for s in self.stores.values()
                        if s.keep_full
                    ),
                )
        offset = self.metadata.num_prefill_tokens
        if self.capture_current:
            self.current_kv = keys[offset:], values[offset:]
        async_batch = self.async_append and layer_id >= 2 and bool(self.step.decode)
        completion = None
        if async_batch:
            if self.append_stream is None:
                self.append_stream = torch.cuda.Stream(device=qkv.device)
            self.append_stream.wait_stream(torch.cuda.current_stream(qkv.device))
            qkv.record_stream(self.append_stream)
            completion = torch.cuda.Event()
        context = (
            torch.cuda.stream(self.append_stream) if async_batch else nullcontext()
        )
        with context:
            try:
                for row, owner in enumerate(self.step.decode):
                    self.stores[owner, layer_id].append(
                        keys[offset + row : offset + row + 1],
                        values[offset + row : offset + row + 1],
                        completion=completion,
                    )
            finally:
                if completion is not None:
                    completion.record(self.append_stream)
        if async_batch:
            self.async_append_batches += 1
            self.async_append_bytes += (
                2 * len(self.step.decode) * heads * dim * keys.element_size()
            )

    def logical_lengths(self):
        return [
            self.stores[owner, self.current_layer].count for owner in self.step.decode
        ]

    def lengths(self, device):
        return torch.tensor(self.logical_lengths(), device=device, dtype=torch.int32)

    def close(self):
        if self.append_stream is not None:
            self.append_stream.synchronize()
            self.append_stream = None
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.current_kv = None
        self.prepared_stores = None
        self.stores.clear()
        self.buffers.clear()
        self.shared_buffer = None
        self.step = self.metadata = None
