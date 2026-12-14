"""Scoped sparse-cache allocation contract for pinned vLLM 0.7.2."""

from contextlib import contextmanager
import os


def single_tail_enabled():
    mode = os.getenv("OPKV_NATIVE_TAIL", "rolling")
    if mode not in ("rolling", "single"):
        raise ValueError("native tail must be rolling or single")
    return mode == "single"


@contextmanager
def bounded_native_cache(
    *, max_sequences, capacity=2048, block_size=16, single_tail=False
):
    if block_size not in (8, 16, 32):
        raise ValueError("bounded cache supports page sizes 8, 16 and 32")
    expected_block_size = block_size
    import vllm
    from vllm.attention.backends.xformers import XFormersImpl
    from vllm.core.block.block_table import BlockTable
    from vllm.worker import worker
    from vllm.utils import Device

    if vllm.__version__ != "0.7.2":
        raise RuntimeError("bounded allocation requires vLLM 0.7.2")
    append = BlockTable.append_token_ids
    allocate = BlockTable._allocate_blocks_for_token_ids
    if getattr(allocate, "_opkv_bounded", False):
        raise RuntimeError("nested bounded-cache contexts are unsupported")
    initialize = XFormersImpl.__init__
    validate = worker.raise_if_cache_size_invalid

    def allocate_tail(self, prev_block, token_ids, device, extra_hash=None):
        window = self._max_block_sliding_window
        if (
            window != (2 if single_tail else 3)
            or self._block_size != expected_block_size
            or device != Device.GPU
        ):
            raise RuntimeError(
                "bounded allocation requires a one-page native storage window"
            )
        chunks = (len(token_ids) + self._block_size - 1) // self._block_size
        dropped = max(0, chunks - (1 if single_tail else window))
        prefix = (
            [self._allocator.allocate_or_get_null_block()] * dropped if dropped else []
        )
        tail = allocate(
            self,
            prev_block,
            token_ids[dropped * self._block_size :],
            device,
            extra_hash,
        )
        return prefix + tail

    def append_single(
        self, token_ids, num_lookahead_slots=0, num_computed_slots=None, extra_hash=None
    ):
        # The adapter reads all previous K/V from canonical storage. Keep the
        # previous block until the allocator has linked the new mutable block.
        if (
            len(token_ids) != 1
            or num_lookahead_slots
            or num_computed_slots != self._num_full_slots
        ):
            raise ValueError(
                "single-tail storage requires complete prefill and single-step decode"
            )
        last = (num_computed_slots - 1) // self._block_size
        append(self, token_ids, num_lookahead_slots, num_computed_slots, extra_hash)
        if len(self._blocks) == last + 2:
            old = self._blocks[last]
            null = self._allocator.allocate_or_get_null_block()
            if old is null:
                raise RuntimeError("previous writable block missing at rollover")
            self._allocator.free(old)
            self._blocks[last] = null

    def initialize_full_prefill(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        # Sliding window is a storage policy in this prototype. Prefill uses
        # original full-context causal attention over its direct QKV tensors.
        self.sliding_window = None

    def validate_streaming(
        num_gpu_blocks, block_size, is_attention_free, max_model_len
    ):
        if is_attention_free:
            return validate(
                num_gpu_blocks, block_size, is_attention_free, max_model_len
            )
        # Native window=one block keeps at most four live blocks per sequence,
        # plus the allocator's global null block and an allocation reserve.
        required = max_sequences * (1 if single_tail else 4) + 2
        if (
            block_size != expected_block_size
            or max_model_len > capacity
            or num_gpu_blocks < required
        ):
            raise ValueError(
                f"streaming cache requires <= {capacity} positions and >= {required} blocks"
            )

    allocate_tail._opkv_bounded = True
    BlockTable._allocate_blocks_for_token_ids = allocate_tail
    if single_tail:
        BlockTable.append_token_ids = append_single
    XFormersImpl.__init__ = initialize_full_prefill
    worker.raise_if_cache_size_invalid = validate_streaming
    try:
        yield
    finally:
        BlockTable._allocate_blocks_for_token_ids = allocate
        BlockTable.append_token_ids = append
        XFormersImpl.__init__ = initialize
        worker.raise_if_cache_size_invalid = validate
