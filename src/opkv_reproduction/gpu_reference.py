"""Slow GPU correctness oracle for OP masks in vLLM 0.7.2's cache layout."""

import torch


@torch.inference_mode()
def masked_paged_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    valid_slots: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Attend once per unmasked physical slot, returning the query dtype.

    query: [batch, heads, dim]; key cache: [blocks, heads, dim/x, size, x];
    value cache: [blocks, heads, dim, size]; tables: [batch, pages];
    valid_slots: [batch, pages*size], True means include. OPT uses MHA, so query
    and KV head counts must match. Callers mask duplicates, extras and padding.
    An all-masked row is invalid; decoding must include the current token.
    """
    if query.ndim != 3 or key_cache.ndim != 5 or value_cache.ndim != 4:
        raise ValueError("unexpected query/cache rank")
    batch, heads, dim = query.shape
    blocks, kv_heads, key_chunks, block_size, packing = key_cache.shape
    if kv_heads != heads or key_chunks * packing != dim:
        raise ValueError("query and key head dimensions must match")
    if value_cache.shape != (blocks, heads, dim, block_size):
        raise ValueError("key and value cache layouts disagree")
    if block_tables.ndim != 2 or block_tables.shape[0] != batch:
        raise ValueError("block tables must have one row per query")
    if block_tables.dtype not in (torch.int32, torch.int64):
        raise ValueError("block tables must use integer indices")
    expected_mask = (batch, block_tables.shape[1] * block_size)
    if valid_slots.shape != expected_mask or valid_slots.dtype != torch.bool:
        raise ValueError("valid_slots must be a boolean mask for every table slot")
    if any(
        t.device != query.device
        for t in (key_cache, value_cache, block_tables, valid_slots)
    ):
        raise ValueError("all inputs must be on the same device")
    if not valid_slots.any(dim=-1).all().item():
        raise ValueError("each query requires at least one valid slot")
    if ((block_tables < 0) | (block_tables >= blocks)).any().item():
        raise ValueError("physical block ID is out of bounds")
    # Index pages before unpacking so unused cache capacity is not materialized.
    keys = (
        key_cache[block_tables.long()]
        .permute(0, 1, 4, 2, 3, 5)
        .reshape(batch, -1, heads, dim)
    )
    values = (
        value_cache[block_tables.long()]
        .permute(0, 1, 4, 2, 3)
        .reshape(batch, -1, heads, dim)
    )
    slot_mask = valid_slots[:, :, None, None]
    keys = keys.float().masked_fill(~slot_mask, 0)
    values = values.float().masked_fill(~slot_mask, 0)
    logits = torch.einsum("bhd,bthd->bht", query.float(), keys) * scale
    logits = logits.masked_fill(~valid_slots[:, None, :], -torch.inf)
    output = torch.einsum("bht,bthd->bhd", logits.softmax(-1), values)
    return output.to(query.dtype)
