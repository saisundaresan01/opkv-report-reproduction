from opkv_reproduction.overlap import intersection_us


def test_intersection_unions_nested_overlapping_and_touching_intervals():
    assert (
        intersection_us([(2, 4), (3, 8), (8, 9)], [(0, 3), (4, 7), (5, 6), (9, 10)])
        == 4
    )
    assert intersection_us([], [(0, 4)]) == 0


def test_worker_plane_sequence_respects_capacity_batch_and_zero_misses():
    from opkv_reproduction.overlap import expected_plane_sizes

    rows = [1, 0, 2, 4, 3, 0]
    assert expected_plane_sizes(
        rows, batch=3, capacity=5, coalesce=True, plane_bytes=16
    ) == [48, 48, 64, 64, 48, 48]
    assert expected_plane_sizes(
        rows, batch=3, capacity=5, coalesce=False, plane_bytes=16
    ) == [16, 16, 32, 32, 64, 64, 48, 48]


def test_unannotated_worker_copies_require_replayed_order_and_dedicated_lane():
    import pytest
    from opkv_reproduction.overlap import device_overlap

    def event(name, cat, tid, ts, dur, **args):
        return dict(
            name=name, cat=cat, tid=tid, pid=1, ph="X", ts=ts, dur=dur, args=args
        )

    events = [
        event("opkv.ffn_projection", "user_annotation", 1, 0, 20),
        event("opkv.sparse_attention", "user_annotation", 1, 0, 20),
        event("kernel launch", "cuda_runtime", 1, 1, 1, correlation=1),
        event("gemm", "kernel", 0, 2, 10, device=0, correlation=1, stream=7),
    ]
    for i, size in enumerate((16, 16, 32, 32)):
        events.extend(
            [
                event(
                    "cudaMemcpyAsync", "cuda_runtime", 2, i + 1, 1, correlation=i + 2
                ),
                event(
                    "Memcpy HtoD",
                    "gpu_memcpy",
                    0,
                    i + 3,
                    1,
                    device=0,
                    correlation=i + 2,
                    stream=9,
                    bytes=size,
                ),
            ]
        )
    accepted = device_overlap(events, 16, worker_plane_sizes=[16, 16, 32, 32])
    assert (
        accepted["worker_concurrent_ffn_us"] == 4
        and accepted["worker_concurrent_attention_us"] == 4
        and accepted["concurrent_attention_us"] == 4
        and accepted["worker_payload_bytes"] == 96
    )
    with pytest.raises(ValueError, match="sequence"):
        device_overlap(events, 16, worker_plane_sizes=[32, 32, 16, 16])
    events[-2]["tid"] = 3
    with pytest.raises(ValueError, match="ambiguous"):
        device_overlap(events, 16, worker_plane_sizes=[16, 16, 32, 32])
