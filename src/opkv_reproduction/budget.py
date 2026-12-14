"""Persistent KV capacity accounting; model weights/activations are separate."""

from dataclasses import dataclass, field
from math import ceil, isfinite


@dataclass(frozen=True)
class KVCapacity:
    original_bytes: int
    budget_bytes: int
    native_bytes: int
    partial_key_bytes: int
    scratch_pages: int
    hot_pages: int
    page_bytes: int
    query_history_bytes: int = field(default=0, kw_only=True)

    @property
    def allocated_bound_bytes(self):
        return (
            self.native_bytes
            + self.partial_key_bytes
            + self.query_history_bytes
            + (self.scratch_pages + self.hot_pages) * self.page_bytes
        )


@dataclass(frozen=True)
class ResidentKVCapacity(KVCapacity):
    resident_full_bytes: int

    @property
    def allocated_bound_bytes(self):
        return super().allocated_bound_bytes + self.resident_full_bytes


def resident_dense_count(setting, full_layers=2):
    if isinstance(setting, bool):
        return full_layers if setting else 0
    if type(setting) is not int or not 0 <= setting <= full_layers:
        raise ValueError("resident dense layer count exceeds full-attention layers")
    return setting


def dense_residency_setting(env):
    if "OPKV_RESIDENT_FULL_LAYERS" in env:
        if env.get("OPKV_KEEP_FULL_LAYERS", "0") != "0":
            raise ValueError("choose one dense layer residency setting")
        return resident_dense_count(int(env["OPKV_RESIDENT_FULL_LAYERS"]))
    return env.get("OPKV_KEEP_FULL_LAYERS", "0") == "1"


def kv_capacity(
    *,
    batch_size,
    prompt_tokens,
    max_context,
    layers,
    heads,
    head_dim,
    native_blocks,
    block_size=16,
    element_bytes=2,
    fraction=0.25,
    partial_ratio=0.2,
    full_layers=2,
    concurrent_recall_tokens=0,
    resident_sketch_layers=None,
    keep_full_layers=False,
    query_history_tokens=0,
):
    integers = (
        batch_size,
        prompt_tokens,
        max_context,
        layers,
        heads,
        head_dim,
        native_blocks,
        block_size,
        element_bytes,
    )
    if any(type(n) is not int or n <= 0 for n in integers):
        raise ValueError("positive integer dimensions are required")
    if (
        type(full_layers) is not int
        or prompt_tokens > max_context
        or not 0 <= full_layers <= layers
    ):
        raise ValueError("context or full-layer count is inconsistent")
    if not isfinite(fraction) or not 0 < fraction <= 1 or not 0 < partial_ratio <= 1:
        raise ValueError("budget and partial ratios must lie in (0,1]")
    partial_dim = int(head_dim * partial_ratio)
    if partial_dim < 1:
        raise ValueError("partial ratio retains no head dimensions")
    page_bytes = 2 * block_size * heads * head_dim * element_bytes
    original = (
        batch_size * prompt_tokens * layers * 2 * heads * head_dim * element_bytes
    )
    budget = int(original * fraction)
    native = native_blocks * page_bytes * layers
    sparse_layers = layers - full_layers
    resident = (
        sparse_layers if resident_sketch_layers is None else resident_sketch_layers
    )
    if type(resident) is not int or not 0 <= resident <= sparse_layers:
        raise ValueError("resident sketch layers must fit the sparse model")
    sketch_bytes = max_context * heads * partial_dim * element_bytes
    partial = (batch_size * resident + int(resident < sparse_layers)) * sketch_bytes
    if (
        type(concurrent_recall_tokens) is not int
        or not 0 <= concurrent_recall_tokens <= max_context
    ):
        raise ValueError("invalid per-request concurrent history allowance")
    scratch = max(
        ceil(max_context / block_size),
        batch_size * ceil(concurrent_recall_tokens / block_size),
    )
    retained = resident_dense_count(keep_full_layers, full_layers)
    dense = batch_size * retained * ceil(max_context / block_size) * page_bytes
    if (
        type(query_history_tokens) is not int
        or not 0 <= query_history_tokens <= max_context
    ):
        raise ValueError("invalid partial query history length")
    query_bytes = (
        batch_size
        * sparse_layers
        * query_history_tokens
        * heads
        * partial_dim
        * element_bytes
    )
    hot = (
        budget - native - partial - query_bytes - dense - scratch * page_bytes
    ) // page_bytes
    if hot < 1:
        raise ValueError(
            "budget cannot accommodate native tails, partial keys, workspace and a hot page"
        )
    fields = (original, budget, native, partial, scratch, hot, page_bytes)
    return (
        ResidentKVCapacity(*fields, dense, query_history_bytes=query_bytes)
        if keep_full_layers
        else KVCapacity(*fields, query_history_bytes=query_bytes)
    )
