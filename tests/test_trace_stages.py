"""Only CPU annotations contribute to inclusive CPU stage service."""

import pytest

from opkv_reproduction.trace_stages import summarize_trace_stages


def test_cpu_scope_counts_ignore_gpu_annotation_spans_and_nested_ops():
    def event(category, name, start, duration):
        return dict(ph="X", cat=category, name=name, ts=start, dur=duration)

    events = [
        event("user_annotation", "opkv.selection", 10, 10),
        event("cpu_op", "aten::mm", 11, 3),
        event("kernel", "matmul", 30, 2),
        event("gpu_user_annotation", "opkv.selection", 30, 1000),
        event("user_annotation", "opkv.selection", 50, 20),
    ]
    result = summarize_trace_stages(events)["opkv.selection"]
    assert result["calls"] == 2
    assert result["cpu_total_ms"] == pytest.approx(0.030)
