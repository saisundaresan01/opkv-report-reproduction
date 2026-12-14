from types import SimpleNamespace

import pytest

from opkv_reproduction.profile_summary import summarize_stage_events


def event(label, device, *, count=1, cpu=0, self_cpu=0, gpu=0, self_gpu=0):
    return SimpleNamespace(
        key=label,
        device_type=device,
        count=count,
        cpu_time_total=cpu,
        self_cpu_time_total=self_cpu,
        device_time_total=gpu,
        self_device_time_total=self_gpu,
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_same_named_cuda_annotations_cannot_overwrite_cpu_scope(reverse):
    rows = [
        event(
            "opkv.selection", "cpu", count=224, cpu=350000, self_cpu=40000, gpu=100000
        ),
        event("opkv.selection", "cuda", count=217, gpu=281221, self_gpu=281221),
        event("opkv.retrieval", "cpu", count=420, cpu=120000, self_cpu=120000),
        event("aten::index_select", "cpu", count=100, cpu=12345),
    ]
    if reverse:
        rows.reverse()
    assert summarize_stage_events(rows, cpu_device="cpu") == {
        "opkv.selection": dict(
            calls=224,
            cpu_total_ms=350,
            self_cpu_ms=40,
            device_total_ms=100,
            self_device_ms=0,
        ),
        "opkv.retrieval": dict(
            calls=420,
            cpu_total_ms=120,
            self_cpu_ms=120,
            device_total_ms=0,
            self_device_ms=0,
        ),
    }


def test_ambiguous_duplicate_cpu_groups_are_rejected_instead_of_overwritten():
    with pytest.raises(ValueError, match="duplicate CPU stage"):
        summarize_stage_events(
            [event("opkv.same", "cpu"), event("opkv.same", "cpu")], cpu_device="cpu"
        )


def test_cpu_only_and_cuda_only_scopes_remain_distinct():
    assert (
        summarize_stage_events([event("opkv.gpu_only", "cuda")], cpu_device="cpu") == {}
    )
    assert summarize_stage_events([], cpu_device="cpu") == {}
