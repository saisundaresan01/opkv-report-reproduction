from collections import Counter

import pytest

from opkv_reproduction.recall_variants import measurement_order, recall_variants


@pytest.mark.parametrize(
    "kind", ["default", "payloads", "hot", "handoff", "aggregation", "attention"]
)
def test_every_variant_occupies_every_position_once_in_one_order_cycle(kind):
    variants = recall_variants(
        cpu_payloads=True,
        compare_cpu_payloads=kind == "payloads",
        compare_hot_reuse=kind == "hot",
        compare_selection_handoff=kind == "handoff",
        ordered_reuse=kind == "aggregation",
        compare_aggregation=kind == "aggregation",
        compare_attention=kind == "attention",
    )
    counts = Counter(
        (variant.name, position)
        for repeat in range(len(variants))
        for position, variant in enumerate(measurement_order(variants, repeat))
    )
    assert len(counts) == len(variants) ** 2 and set(counts.values()) == {1}


def test_hot_ablation_keeps_cpu_payloads_and_changes_only_gpu_retention():
    _, full, ablated = recall_variants(cpu_payloads=True, compare_hot_reuse=True)
    assert full.backend == ablated.backend == "opkv"
    assert full.cpu_payloads and ablated.cpu_payloads
    assert full.hot_reuse and not ablated.hot_reuse


def test_worker_payload_comparison_keeps_global_metadata_in_both_op_arms():
    cpu, repack, cached = recall_variants(
        cpu_payloads=True,
        compare_cpu_payloads=True,
        global_cpu_partition=True,
        ordered_reuse=True,
        aggregate=True,
        history_schedule="worker",
        batched_history=True,
        coalesce=True,
        mask_kernel="native_v1",
        ordered_pass="native",
    )
    assert cpu.backend == "cpu"
    assert repack.backend == cached.backend == "opkv"
    assert repack.global_cpu_partition and cached.global_cpu_partition
    assert not repack.cpu_payloads and cached.cpu_payloads
    assert repack.history_schedule == cached.history_schedule == "worker"
    assert repack.ordered_pass == cached.ordered_pass == "native"


def test_handoff_comparison_keeps_cache_configuration_for_both_backends():
    variants = recall_variants(cpu_payloads=True, compare_selection_handoff=True)
    assert len(variants) == 4
    for backend in ("cpu", "opkv"):
        mask, indices = (v for v in variants if v.backend == backend)
        assert (mask.selection_handoff, indices.selection_handoff) == (
            "mask",
            "indices",
        )
        assert mask.cpu_payloads == indices.cpu_payloads == (backend == "opkv")
        assert mask.hot_reuse == indices.hot_reuse


def test_no_aggregation_variant_disables_op_storage_and_retains_ordered_gpu_cache():
    _, full, ablated = recall_variants(
        cpu_payloads=True, ordered_reuse=True, compare_aggregation=True
    )
    assert full.aggregate and full.cpu_payloads
    assert not ablated.aggregate and not ablated.cpu_payloads
    assert full.hot_reuse == ablated.hot_reuse
    assert full.selection_handoff == ablated.selection_handoff
    assert full.backend == ablated.backend == "opkv"


def test_standalone_no_aggregation_and_its_handoff_comparison_keep_op_pages_disabled():
    for compare in (False, True):
        variants = recall_variants(
            ordered_reuse=True, aggregate=False, compare_selection_handoff=compare
        )
        assert all(
            not v.aggregate and not v.cpu_payloads
            for v in variants
            if v.backend == "opkv"
        )


@pytest.mark.parametrize("handoff", ["mask", "indices"])
@pytest.mark.parametrize("mode", ["default", "payloads", "hot"])
def test_configured_handoff_reaches_every_variant(handoff, mode):
    variants = recall_variants(
        cpu_payloads=True,
        selection_handoff=handoff,
        compare_cpu_payloads=mode == "payloads",
        compare_hot_reuse=mode == "hot",
    )
    assert {v.selection_handoff for v in variants} == {handoff}


@pytest.mark.parametrize(
    "options",
    [
        dict(compare_cpu_payloads=True, compare_hot_reuse=True),
        dict(hot_reuse=False),
        dict(compare_hot_reuse=True),
        dict(cpu_payloads=True, hot_reuse=False, compare_cpu_payloads=True),
        dict(compare_selection_handoff=True, compare_hot_reuse=True),
        dict(compare_selection_handoff=True, compare_cpu_payloads=True),
        dict(selection_handoff="unknown"),
        dict(aggregate=False),
        dict(ordered_reuse=True, aggregate=False, cpu_payloads=True),
        dict(ordered_reuse=True, aggregate=False, compare_cpu_payloads=True),
        dict(compare_aggregation=True),
        dict(compare_aggregation=True, cpu_payloads=True),
        dict(
            compare_aggregation=True,
            cpu_payloads=True,
            ordered_reuse=True,
            hot_reuse=False,
        ),
        dict(compare_aggregation=True, compare_hot_reuse=True),
        dict(compare_attention=True, compare_selection_handoff=True),
    ],
)
def test_invalid_component_comparisons_fail_before_gpu_initialization(options):
    with pytest.raises(ValueError):
        recall_variants(**options)


def test_schedule_arms_preserve_layout_and_rotate_all_four_positions():
    arms = recall_variants(compare_schedule=True)
    assert [(v.backend, v.history_schedule) for v in arms] == [
        (backend, schedule)
        for backend in ("cpu", "opkv")
        for schedule in ("demand", "lookahead")
    ]
    assert len({measurement_order(arms, n)[0] for n in range(4)}) == 4


def test_op_kernel_control_only_changes_sparse_attention_implementation():
    cpu, triton, native = recall_variants(compare_mask_kernel=True)
    assert cpu.backend == "cpu"
    assert (triton.mask_kernel, native.mask_kernel) == ("triton", "native_v1")
    assert triton.backend == native.backend == "opkv"
    with pytest.raises(ValueError):
        recall_variants(compare_mask_kernel=True, history_schedule="lookahead")


def test_full_prefetch_comparison_keeps_lookahead_and_payload_cache_matched():
    variants = recall_variants(
        compare_prefetch=True,
        cpu_payloads=True,
        ordered_reuse=True,
        history_schedule="lookahead",
    )
    assert [v.name for v in variants] == ["cpu", "opkv-selective", "opkv-full-prefetch"]
    assert [v.full_prefetch for v in variants] == [False, False, True]
    assert all(v.history_schedule == "lookahead" for v in variants)
    assert all(v.cpu_payloads and v.aggregate and v.hot_reuse for v in variants[1:])
    with pytest.raises(ValueError):
        recall_variants(compare_prefetch=True)


def test_dispatch_comparison_preserves_history_schedule_and_backend():
    variants = recall_variants(
        compare_batched_history=True, history_schedule="lookahead"
    )
    assert [v.name for v in variants] == [
        "cpu-row",
        "cpu-batch",
        "opkv-row",
        "opkv-batch",
    ]
    assert [v.batched_history for v in variants] == [False, True, False, True]
    assert {v.history_schedule for v in variants} == {"lookahead"}


def test_both_historical_backends_use_the_same_native_current_kernel():
    variants = recall_variants(
        history_schedule="lookahead", mask_kernel="native_v1", batched_history=True
    )
    assert [(v.backend, v.mask_kernel, v.batched_history) for v in variants] == [
        ("cpu", "native_v1", True),
        ("opkv", "native_v1", True),
    ]


def test_launch_comparison_changes_only_the_issue_point_within_backend():
    arms = recall_variants(
        compare_launch=True, history_schedule="lookahead", batched_history=True
    )
    assert [(a.backend, a.history_schedule) for a in arms] == [
        ("cpu", "lookahead"),
        ("cpu", "before_ffn"),
        ("opkv", "lookahead"),
        ("opkv", "before_ffn"),
    ]
    assert all(a.batched_history for a in arms)


def test_joint_ablations_rotate_every_position_at_the_same_history_schedule():
    variants = recall_variants(
        compare_ablations=True,
        history_schedule="lookahead",
        cpu_payloads=True,
        ordered_reuse=True,
        batched_history=True,
    )
    assert len(variants) == 5
    assert all(
        v.history_schedule == "lookahead" and v.batched_history for v in variants
    )
    assert not variants[3].aggregate and not variants[3].cpu_payloads
    assert not variants[4].hot_reuse and variants[4].cpu_payloads
    assert all(
        len(set(measurement_order(variants, r)[i].name for r in range(5))) == 5
        for i in range(5)
    )


def test_cpu_partition_comparison_changes_only_op_arbitration():
    from dataclasses import replace

    cpu, owner, pooled = recall_variants(
        cpu_payloads=True,
        ordered_reuse=True,
        history_schedule="lookahead",
        batched_history=True,
        mask_kernel="native_v1",
        global_cpu_partition=True,
        compare_cpu_partition=True,
    )
    assert (
        cpu.backend == "cpu"
        and owner.name == "opkv-owner"
        and pooled.name == "opkv-global"
    )
    assert replace(owner, name=pooled.name, global_cpu_partition=True) == pooled


def test_active_page_lease_comparison_changes_only_op_page_lifetime_policy():
    from dataclasses import replace

    arms = recall_variants(
        cpu_payloads=True,
        ordered_reuse=True,
        history_schedule="worker",
        batched_history=True,
        coalesce=True,
        mask_kernel="native_v1",
        global_cpu_partition=True,
        compare_active_page_leases=True,
    )
    assert [v.name for v in arms] == [
        "cpu-worker",
        "opkv-worker-serial",
        "opkv-worker-leases",
    ]
    assert [v.active_page_leases for v in arms] == [False, False, True]
    assert replace(arms[1], name=arms[2].name) == replace(
        arms[2], active_page_leases=False
    )
    with pytest.raises(ValueError, match="calibrated mixed worker"):
        recall_variants(compare_active_page_leases=True)
