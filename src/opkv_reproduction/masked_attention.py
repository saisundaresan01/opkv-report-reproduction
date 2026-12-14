"""Standalone Triton OP-mask kernel for the vLLM 0.7.2 cache layout."""

import torch
import triton
import triton.language as tl


@triton.jit
def _attend(
    Q,
    K,
    V,
    TABLE,
    MASK,
    OUT,
    CURRENT_K,
    CURRENT_V,
    HAS_CURRENT: tl.constexpr,
    cs0: tl.constexpr,
    cs1: tl.constexpr,
    cs2: tl.constexpr,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    qs2: tl.constexpr,
    ks0: tl.constexpr,
    ks1: tl.constexpr,
    ks2: tl.constexpr,
    ks3: tl.constexpr,
    ks4: tl.constexpr,
    vs0: tl.constexpr,
    vs1: tl.constexpr,
    vs2: tl.constexpr,
    vs3: tl.constexpr,
    ts0: tl.constexpr,
    ts1: tl.constexpr,
    ms0: tl.constexpr,
    ms1: tl.constexpr,
    os0: tl.constexpr,
    os1: tl.constexpr,
    os2: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    SIZE: tl.constexpr,
    PACK: tl.constexpr,
    PAGES: tl.constexpr,
    SCALE: tl.constexpr,
):
    head, batch = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, WIDTH)
    t = tl.arange(0, SIZE)
    query = tl.load(Q + batch * qs0 + head * qs1 + d * qs2, d < DIM, 0).to(tl.float32)
    maximum = tl.full((), -float("inf"), tl.float32)
    normalizer = tl.full((), 0.0, tl.float32)
    accumulated = tl.full((WIDTH,), 0.0, tl.float32)
    if HAS_CURRENT:
        offset = batch * cs0 + head * cs1 + d * cs2
        current_key = tl.load(CURRENT_K + offset, d < DIM, 0).to(tl.float32)
        maximum = tl.sum(query * current_key, axis=0) * SCALE
        accumulated = tl.load(CURRENT_V + offset, d < DIM, 0).to(tl.float32)
        normalizer = tl.full((), 1.0, tl.float32)
    for page in range(PAGES):
        physical = tl.load(TABLE + batch * ts0 + page * ts1)
        valid = tl.load(MASK + batch * ms0 + (page * SIZE + t) * ms1).to(tl.int1)
        key_offset = (
            physical * ks0
            + head * ks1
            + (d[None, :] // PACK) * ks2
            + t[:, None] * ks3
            + (d[None, :] % PACK) * ks4
        )
        key = tl.load(K + key_offset, valid[:, None] & (d[None, :] < DIM), 0).to(
            tl.float32
        )
        logits = tl.sum(key * query[None, :], axis=1) * SCALE
        logits = tl.where(valid, logits, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(logits, axis=0))
        # Leading fully masked pages must not introduce inf-inf or alter the max.
        correction = tl.exp(
            tl.where(maximum == -float("inf"), -float("inf"), maximum - next_max)
        )
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        probabilities = tl.exp(logits - safe_max)
        value_offset = physical * vs0 + head * vs1 + d[None, :] * vs2 + t[:, None] * vs3
        value = tl.load(V + value_offset, valid[:, None] & (d[None, :] < DIM), 0).to(
            tl.float32
        )
        accumulated = accumulated * correction + tl.sum(
            probabilities[:, None] * value, axis=0
        )
        normalizer = normalizer * correction + tl.sum(probabilities, axis=0)
        maximum = next_max
    output = accumulated / normalizer
    tl.store(OUT + batch * os0 + head * os1 + d * os2, output, d < DIM)


@torch.inference_mode()
def masked_paged_attention(
    query,
    key_cache,
    value_cache,
    block_tables,
    valid_slots,
    *,
    scale,
    validate=True,
    current_kv=None,
):
    """Return FP16/FP32 MHA output; True slot masks include tokens.

    Value validation synchronizes the GPU. The adapter can disable it for trusted
    internal tables after correctness checks; structural checks always run.
    """
    if query.ndim != 3 or key_cache.ndim != 5 or value_cache.ndim != 4:
        raise ValueError("unexpected query/cache rank")
    batch, heads, dim = query.shape
    blocks, kv_heads, chunks, size, packing = key_cache.shape
    if (
        kv_heads != heads
        or chunks * packing != dim
        or value_cache.shape != (blocks, heads, dim, size)
    ):
        raise ValueError("query and cache layouts disagree")
    if size not in (8, 16, 32) or dim > 256:
        raise ValueError(
            "prototype supports page sizes 8/16/32 and head dimensions <=256"
        )
    if block_tables.ndim != 2 or block_tables.shape[0] != batch:
        raise ValueError("one block table row is required per query")
    if block_tables.dtype not in (torch.int32, torch.int64):
        raise ValueError("block table must contain integer indices")
    if (
        valid_slots.shape != (batch, block_tables.shape[1] * size)
        or valid_slots.dtype != torch.bool
    ):
        raise ValueError("valid_slots must mask each logical slot")
    if not query.is_cuda or any(
        t.device != query.device
        for t in (key_cache, value_cache, block_tables, valid_slots)
    ):
        raise ValueError("all inputs must be on one CUDA device")
    current_key, current_value = (query, query) if current_kv is None else current_kv
    if current_kv is not None and (
        any(
            t.shape != query.shape or t.dtype != query.dtype or t.device != query.device
            for t in current_kv
        )
        or current_key.stride() != current_value.stride()
    ):
        raise ValueError(
            "current K/V must match query shape, device and precision, with matching K/V strides"
        )
    if validate:
        if current_kv is None and not valid_slots.any(-1).all().item():
            raise ValueError("each query requires a valid token")
        if ((block_tables < 0) | (block_tables >= blocks)).any().item():
            raise ValueError("physical block ID is out of bounds")
    output = torch.empty_like(query)
    _attend[(heads, batch)](
        query,
        key_cache,
        value_cache,
        block_tables,
        valid_slots,
        output,
        current_key,
        current_value,
        current_kv is not None,
        *current_key.stride(),
        *query.stride(),
        *key_cache.stride(),
        *value_cache.stride(),
        *block_tables.stride(),
        *valid_slots.stride(),
        *output.stride(),
        dim,
        triton.next_power_of_2(dim),
        size,
        packing,
        block_tables.shape[1],
        scale,
        num_warps=4,
    )
    return output
