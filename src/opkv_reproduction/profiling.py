"""Optional stage labels for short diagnostic Torch profiler captures."""

from contextlib import contextmanager
from functools import wraps
from inspect import getattr_static
import os
from threading import get_ident
from time import perf_counter_ns

import torch


class WorkerStageTimes:
    """Inclusive and exclusive nanoseconds on the single recall executor."""

    def __init__(self, include_main=False):
        self.active = False
        self.main = get_ident()
        self.worker = None
        self.include_main = include_main
        self.main_stages = {}
        self.main_children = []
        self.child_ns = []
        self.stages = {}

    def measure(self, label, original, args, kwargs):
        thread = get_ident()
        if not self.active or (thread == self.main and not self.include_main):
            return original(*args, **kwargs)
        if thread == self.main:
            children, stages = self.main_children, self.main_stages
        else:
            if self.worker is None:
                self.worker = thread
            elif thread != self.worker:
                raise RuntimeError("expected a single recall worker")
            children, stages = self.child_ns, self.stages
        children.append(0)
        start = perf_counter_ns()
        try:
            return original(*args, **kwargs)
        finally:
            duration = perf_counter_ns() - start
            nested = children.pop()
            if children:
                children[-1] += duration
            stage = stages.setdefault(
                label, dict(calls=0, inclusive_ns=0, exclusive_ns=0)
            )
            stage["calls"] += 1
            stage["inclusive_ns"] += duration
            stage["exclusive_ns"] += duration - nested


@contextmanager
def stage_labels(model=None, *, host_only=False):
    from vllm.attention.ops.paged_attn import PagedAttention
    from .canonical import CanonicalCPU
    from .cpu_recall import CPURecallStore
    from .infinigen_plugin import InfiniGenPlugin
    from .op_pool import OPPool
    from .native_pool import NativeOPPool

    from .history_recall import HistoryRecall
    from .cpu_partition import CPUPagePartition
    from .page_index import PageIndex
    from . import eviction

    targets = [
        (HistoryRecall, "_prepare", "opkv.history_prepare"),
        (PagedAttention, "forward_decode", "opkv.sparse_attention"),
        (HistoryRecall, "_upload_cpu_batch", "opkv.cpu_recall_total"),
        (HistoryRecall, "consume", "opkv.history_consume"),
        (InfiniGenPlugin, "_before_attention", "opkv.selection_and_sketch"),
        (InfiniGenPlugin, "host_indices", "opkv.selection_handoff"),
        (CanonicalCPU, "_capture", "opkv.canonical_append"),
        (CPURecallStore, "pack_selected", "opkv.cpu_pack"),
        (CPURecallStore, "pack_native", "opkv.pack_native_call"),
        (CPURecallStore, "recall", "opkv.cpu_recall_total"),
        (OPPool, "recall", "opkv.op_recall_total"),
        (NativeOPPool, "recall", "opkv.op_recall_total"),
        (NativeOPPool, "_plan_native", "opkv.native_pool_plan"),
        (OPPool, "_plan", "opkv.page_retrieval"),
        (OPPool, "_slot", "opkv.page_slot"),
        (OPPool, "_reclaim_reader_slots", "opkv.reclaim_reader_slots"),
        (eviction, "global_victim", "opkv.choose_victim"),
        (CPUPagePartition, "admit", "opkv.cpu_metadata_admit"),
        (PageIndex, "append_growing", "opkv.page_index_append"),
        (OPPool, "_pack", "opkv.object_aggregation"),
        (OPPool, "_pack_batch", "opkv.object_aggregation"),
        (OPPool, "_native_pack", "opkv.native_pack"),
        (OPPool, "_pack_ordered_batch", "opkv.ordered_layout"),
        (OPPool, "_load_payloads", "opkv.cpu_payload_read"),
        (OPPool, "_save_payload", "opkv.cpu_payload_write"),
        (PagedAttention, "swap_blocks", "opkv.block_movement"),
        (OPPool, "_transfer", "opkv.transfer_total"),
    ]
    if os.getenv("OPKV_PROFILE_DETAIL") != "1":
        detail = {
            "opkv.page_slot",
            "opkv.reclaim_reader_slots",
            "opkv.choose_victim",
            "opkv.cpu_metadata_admit",
            "opkv.page_index_append",
            "opkv.native_pack",
            "opkv.pack_native_call",
        }
        targets = [target for target in targets if target[2] not in detail]
    clock = WorkerStageTimes(include_main=host_only)
    restore = []
    for owner, name, label in targets:
        descriptor = getattr_static(owner, name)
        original = getattr(owner, name)

        def wrap(original, label):
            @wraps(original)
            def measured(*args, **kwargs):
                if host_only:
                    return clock.measure(label, original, args, kwargs)
                with torch.profiler.record_function(label):
                    return clock.measure(label, original, args, kwargs)

            return measured

        replacement = wrap(original, label)
        if isinstance(descriptor, staticmethod):
            replacement = staticmethod(replacement)
        restore.append((owner, name, descriptor))
        setattr(owner, name, replacement)
    # The hook which prepares the next layer runs after fc2.forward returns.
    # Label only the projection itself, excluding the encompassing recall hook.
    projections = []
    try:
        if model is not None and not host_only:
            for layer in model.model.decoder.layers:
                for projection in (layer.fc1, layer.fc2):
                    previous = projection.__dict__.get("forward")
                    original = projection.forward

                    def labeled(*args, _forward=original, **kwargs):
                        with torch.profiler.record_function("opkv.ffn_projection"):
                            return _forward(*args, **kwargs)

                    projections.append((projection, previous))
                    projection.forward = labeled
        yield clock
    finally:
        for projection, previous in reversed(projections):
            if previous is None:
                del projection.forward
            else:
                projection.forward = previous
        for owner, name, descriptor in reversed(restore):
            setattr(owner, name, descriptor)
