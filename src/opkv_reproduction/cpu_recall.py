"""Synchronous CPU KV recall primitive for one request/layer."""

import os

import torch

from .host_pack import load_packer, pack


class CPURecallStore:
    def __init__(
        self,
        *,
        capacity,
        max_recall_tokens,
        heads,
        dim,
        block_size=16,
        dtype=torch.float16,
        device="cuda",
        gpu_pages=None,
        keep_full=False,
        dense_cpu_pages=False,
    ):
        from vllm.attention.ops.paged_attn import PagedAttention

        if any(
            type(n) is not int or n <= 0
            for n in (capacity, max_recall_tokens, heads, dim)
        ):
            raise ValueError("positive integer capacities and dimensions are required")
        if block_size not in (8, 16, 32) or dim % (
            16 // torch.empty((), dtype=dtype).element_size()
        ):
            raise ValueError("unsupported native page layout")
        self.capacity, self.max_recall_tokens = capacity, max_recall_tokens
        self.heads, self.dim, self.block_size = heads, dim, block_size
        self.dtype, self.count = dtype, 0
        path = os.environ.get("OPKV_HOST_PACK_LIBRARY")
        self.native_packed_bytes = 0
        self.host_packer = load_packer(path) if path else None
        self.pending_append = None
        self._keys = torch.empty(capacity, heads, dim, dtype=dtype, pin_memory=True)
        self._values = torch.empty_like(self._keys, pin_memory=True)
        blocks = (max_recall_tokens + block_size - 1) // block_size
        padded = blocks * block_size
        self.keep_full = keep_full
        self.dense_cpu_pages = dense_cpu_pages
        if dense_cpu_pages and (keep_full or max_recall_tokens != capacity):
            raise ValueError("dense CPU pages require full-capacity CPU recall")
        if keep_full and (max_recall_tokens != capacity or gpu_pages is not None):
            raise ValueError(
                "resident full history needs private maximum-context pages"
            )
        shape = PagedAttention.get_kv_cache_shape(blocks, block_size, heads, dim)
        if keep_full:
            self.slots = torch.arange(padded, dtype=torch.int64, device=device)
            self.table = torch.arange(blocks, dtype=torch.int32, device=device)[None]
            self.cache_scale = torch.ones((), dtype=torch.float32, device=device)
        else:
            self.stage_keys = torch.zeros(
                padded, heads, dim, dtype=dtype, pin_memory=True
            )
            self.stage_values = torch.zeros_like(self.stage_keys, pin_memory=True)
            self.cpu_pages = torch.zeros(shape, dtype=dtype, pin_memory=True)
        if gpu_pages is None:
            self.gpu_pages = torch.empty(shape, dtype=dtype, device=device)
        else:
            if (
                gpu_pages.ndim != 3
                or gpu_pages.shape[0] != 2
                or gpu_pages.shape[1] < blocks
                or gpu_pages.shape[2] != shape[2]
                or gpu_pages.dtype != dtype
                or gpu_pages.device != torch.device(device)
            ):
                raise ValueError("shared GPU page buffer has an incompatible layout")
            self.gpu_pages = gpu_pages
        self.transfer_bytes = 0
        self.pending_upload = None

    def wait_for_append(self):
        if self.pending_append is not None:
            self.pending_append.synchronize()
            self.pending_append = None

    @property
    def keys(self):
        self.wait_for_append()
        return self._keys

    @property
    def values(self):
        self.wait_for_append()
        return self._values

    @torch.inference_mode()
    def append(self, keys, values, *, completion=None):
        if self.dense_cpu_pages and completion is not None:
            raise ValueError("dense CPU pages do not support asynchronous appends")
        if (
            keys.shape != values.shape
            or keys.ndim != 3
            or keys.shape[1:] != (self.heads, self.dim)
        ):
            raise ValueError("append expects matching [tokens,heads,dim] tensors")
        if keys.dtype != self.dtype or values.dtype != self.dtype:
            raise ValueError("append precision differs from store precision")
        end = self.count + keys.shape[0]
        if end > self.capacity:
            raise ValueError("canonical CPU capacity exceeded")
        if self.keep_full:
            from vllm.attention.ops.paged_attn import PagedAttention

            kc, vc = PagedAttention.split_kv_cache(self.gpu_pages, self.heads, self.dim)
            PagedAttention.write_to_paged_cache(
                keys,
                values,
                kc,
                vc,
                self.slots[self.count : end],
                "auto",
                self.cache_scale,
                self.cache_scale,
            )
        if completion is None:
            self.wait_for_append()
        # All asynchronous writes to this store use one ordered D2H stream.
        # The caller records the layer event after enqueueing both planes of all rows.
        self._keys[self.count : end].copy_(keys, non_blocking=completion is not None)
        self._values[self.count : end].copy_(
            values, non_blocking=completion is not None
        )
        start = self.count
        self.pending_append = completion
        self.count = end
        if self.dense_cpu_pages:
            if start == 0:
                self.pack_selected(torch.arange(end, dtype=torch.int64), self.cpu_pages)
            else:
                from vllm.attention.ops.paged_attn import PagedAttention

                kc, vc = PagedAttention.split_kv_cache(
                    self.cpu_pages, self.heads, self.dim
                )
                packing = 16 // self._keys.element_size()
                for pos in range(start, end):
                    block, offset = divmod(pos, self.block_size)
                    kc[block, :, :, offset, :].copy_(
                        self._keys[pos].view(self.heads, self.dim // packing, packing)
                    )
                    vc[block, :, :, offset].copy_(self._values[pos])

    def _ids(self, selected):
        ids = torch.as_tensor(selected, device="cpu")
        if ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("selected IDs must be a one-dimensional integer sequence")
        n = ids.numel()
        if not 0 < n <= self.max_recall_tokens:
            raise ValueError("recall is empty or exceeds the configured working set")
        return ids

    def pack_native(self, ids, destination):
        moved = pack(
            self.host_packer,
            self.keys[: self.count],
            self.values[: self.count],
            ids,
            destination,
            self.block_size,
        )
        self.native_packed_bytes += moved
        return moved

    @torch.inference_mode()
    def pack_selected(self, selected, destination):
        """Pack ordered CPU K/V planes directly into a caller-owned pinned slice."""
        from vllm.attention.ops.paged_attn import PagedAttention

        ids = self._ids(selected)
        n = ids.numel()
        ids = ids.long()
        if (
            ids.min().item() < 0
            or ids.max().item() >= self.count
            or ids.unique().numel() != n
        ):
            raise ValueError("selected IDs must be unique and within canonical history")
        blocks = (n + self.block_size - 1) // self.block_size
        padded = blocks * self.block_size
        if self.host_packer is not None:
            if self.pending_upload is not None:
                self.pending_upload.synchronize()
                self.pending_upload = None
            transferred = self.pack_native(ids.contiguous(), destination[:, :blocks])
            self.transfer_bytes += transferred
            return blocks, transferred
        torch.index_select(self.keys, 0, ids, out=self.stage_keys[:n])
        torch.index_select(self.values, 0, ids, out=self.stage_values[:n])
        self.stage_keys[n:padded].zero_()
        self.stage_values[n:padded].zero_()
        if self.pending_upload is not None:
            self.pending_upload.synchronize()
            self.pending_upload = None
        if destination.shape[1] < blocks:
            raise RuntimeError("reserved CPU page buffer is too small")
        kc, vc = PagedAttention.split_kv_cache(destination, self.heads, self.dim)
        packing = 16 // self.keys.element_size()
        kc[:blocks].copy_(
            self.stage_keys[:padded]
            .view(blocks, self.block_size, self.heads, self.dim // packing, packing)
            .permute(0, 2, 3, 1, 4)
        )
        vc[:blocks].copy_(
            self.stage_values[:padded]
            .view(blocks, self.block_size, self.heads, self.dim)
            .permute(0, 2, 3, 1)
        )
        transferred = 2 * padded * self.heads * self.dim * self._keys.element_size()
        self.transfer_bytes += transferred
        return blocks, transferred

    @torch.inference_mode()
    def recall(
        self, selected, *, destination=None, non_blocking=False, device_metadata=True
    ):
        """Return (native GPU cache, block table, logical length, H2D bytes)."""
        if self.keep_full:
            ids = self._ids(selected)
            n = ids.numel()
            if n != self.count or not torch.equal(
                ids, torch.arange(n, dtype=ids.dtype)
            ):
                raise ValueError(
                    "resident full attention requires the complete ordered sequence"
                )
            pages = (n + self.block_size - 1) // self.block_size
            length = torch.tensor([n], device=self.gpu_pages.device, dtype=torch.int32)
            return self.gpu_pages, self.table[:, :pages], length, 0
        if self.dense_cpu_pages:
            if non_blocking:
                raise ValueError("dense CPU pages require synchronous recall")
            ids = self._ids(selected)
            if ids.numel() != self.count or not torch.equal(
                ids, torch.arange(self.count, dtype=ids.dtype)
            ):
                raise ValueError("dense CPU pages require full ordered recall")
            blocks = (self.count + self.block_size - 1) // self.block_size
            transferred = (
                2
                * blocks
                * self.block_size
                * self.heads
                * self.dim
                * self._keys.element_size()
            )
            self.transfer_bytes += transferred
        else:
            blocks, transferred = self.pack_selected(selected, self.cpu_pages)
        n = len(selected)
        # Two contiguous H2D transfers; no temporary token-major GPU copy.
        pages = self.gpu_pages if destination is None else destination
        if pages.shape[1] < blocks:
            raise RuntimeError("reserved history workspace is too small")
        pages[0, :blocks].copy_(self.cpu_pages[0, :blocks], non_blocking=non_blocking)
        pages[1, :blocks].copy_(self.cpu_pages[1, :blocks], non_blocking=non_blocking)
        if non_blocking:
            self.pending_upload = torch.cuda.Event()
            self.pending_upload.record(torch.cuda.current_stream(pages.device))
        if not device_metadata:
            return pages, None, None, transferred
        table = torch.arange(blocks, device=pages.device, dtype=torch.int32)[None, :]
        length = (
            torch.full((1,), n, device=pages.device, dtype=torch.int32)
            if non_blocking
            else torch.tensor([n], device=pages.device, dtype=torch.int32)
        )
        return pages, table, length, transferred
