"""Recall variants and balanced measurement order, independent of CUDA."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class RecallVariant:
    name: str
    backend: str
    cpu_payloads: bool = False
    hot_reuse: bool = True
    selection_handoff: str = "indices"
    aggregate: bool = True
    masked_cpu_attention: bool = False
    history_schedule: str = "legacy"
    mask_kernel: str = "triton"
    full_prefetch: bool = False
    batched_history: bool = False
    global_cpu_partition: bool = False
    ordered_pass: str = "generic"
    async_append: bool = False
    coalesce: bool = False
    active_page_leases: bool = False


def recall_variants(
    *,
    cpu_payloads=False,
    hot_reuse=True,
    compare_cpu_payloads=False,
    compare_hot_reuse=False,
    selection_handoff="indices",
    compare_selection_handoff=False,
    ordered_reuse=False,
    aggregate=True,
    compare_aggregation=False,
    compare_attention=False,
    history_schedule="legacy",
    compare_schedule=False,
    compare_launch=False,
    compare_worker=False,
    compare_active_page_leases=False,
    mask_kernel="triton",
    compare_mask_kernel=False,
    compare_prefetch=False,
    compare_ablations=False,
    global_cpu_partition=False,
    compare_cpu_partition=False,
    ordered_pass="generic",
    compare_ordered_pass=False,
    async_append=False,
    compare_append=False,
    coalesce=False,
    compare_coalesce=False,
    batched_history=False,
    compare_batched_history=False,
):
    if (
        sum(
            (
                compare_cpu_payloads,
                compare_hot_reuse,
                compare_selection_handoff,
                compare_aggregation,
                compare_attention,
                compare_schedule,
                compare_launch,
                compare_worker,
                compare_active_page_leases,
                compare_mask_kernel,
                compare_prefetch,
                compare_ablations,
                compare_cpu_partition,
                compare_ordered_pass,
                compare_append,
                compare_coalesce,
                compare_batched_history,
            )
        )
        > 1
    ):
        raise ValueError("compare one cache component at a time")
    if (coalesce or compare_coalesce) and not batched_history:
        raise ValueError("coalesced transfers require batched historical attention")
    if selection_handoff not in ("mask", "indices"):
        raise ValueError("selection handoff must be mask or indices")
    if ordered_pass not in ("generic", "direct", "native") or (
        ordered_pass != "generic" and not ordered_reuse
    ):
        raise ValueError("direct pass requires Ordered reuse")
    if (global_cpu_partition or compare_cpu_partition) and not cpu_payloads:
        raise ValueError("global CPU OP partition requires saved payloads")
    if not hot_reuse and not cpu_payloads:
        raise ValueError("CPU OP payloads are required without GPU reuse")
    if not aggregate and (
        not ordered_reuse or cpu_payloads or compare_cpu_payloads or compare_hot_reuse
    ):
        raise ValueError("no aggregation requires Ordered recall and no CPU OP cache")
    if mask_kernel not in ("triton", "native_v1") or (
        compare_mask_kernel and (compare_schedule or history_schedule != "legacy")
    ):
        raise ValueError("native mask kernel requires inline current-token layout")
    baseline = RecallVariant(
        "cpu",
        "cpu",
        selection_handoff=selection_handoff,
        mask_kernel=mask_kernel
        if history_schedule != "legacy" or compare_schedule
        else "triton",
    )
    op = RecallVariant(
        "opkv",
        "opkv",
        cpu_payloads=cpu_payloads,
        global_cpu_partition=global_cpu_partition,
        ordered_pass=ordered_pass,
        hot_reuse=hot_reuse,
        selection_handoff=selection_handoff,
        aggregate=aggregate,
        mask_kernel=mask_kernel,
    )
    baseline, op = (
        replace(v, async_append=async_append, coalesce=coalesce) for v in (baseline, op)
    )
    if history_schedule not in (
        "legacy",
        "demand",
        "lookahead",
        "before_ffn",
        "worker",
    ):
        raise ValueError("unknown history schedule")
    if batched_history and (history_schedule == "legacy" or compare_batched_history):
        raise ValueError("choose one batched history configuration")
    if compare_batched_history:
        if (
            history_schedule != "lookahead"
            or not hot_reuse
            or selection_handoff != "indices"
        ):
            raise ValueError(
                "dispatch comparison requires matched lookahead and compact indices"
            )
        return tuple(
            replace(
                v,
                name=f"{v.name}-{layout}",
                history_schedule=history_schedule,
                batched_history=layout == "batch",
            )
            for v in (baseline, op)
            for layout in ("row", "batch")
        )
    baseline, op = (replace(v, batched_history=batched_history) for v in (baseline, op))
    if compare_active_page_leases:
        if not (
            history_schedule == "worker"
            and batched_history
            and coalesce
            and ordered_reuse
            and aggregate
            and cpu_payloads
            and hot_reuse
            and global_cpu_partition
            and mask_kernel == "native_v1"
            and selection_handoff == "indices"
        ):
            raise ValueError(
                "active-page lease comparison requires the calibrated mixed worker configuration"
            )
        return (
            replace(baseline, name="cpu-worker", history_schedule="worker"),
            replace(op, name="opkv-worker-serial", history_schedule="worker"),
            replace(
                op,
                name="opkv-worker-leases",
                history_schedule="worker",
                active_page_leases=True,
            ),
        )
    if compare_coalesce:
        if history_schedule != "lookahead":
            raise ValueError("upload comparison requires matched lookahead")
        return tuple(
            replace(
                v,
                name=f"{v.name}-{label}",
                history_schedule=history_schedule,
                coalesce=enabled,
            )
            for v in (baseline, op)
            for label, enabled in (("row", False), ("layer", True))
        )
    if compare_append:
        if history_schedule != "lookahead":
            raise ValueError("canonical append comparison requires matched lookahead")
        return tuple(
            replace(
                v,
                name=f"{v.name}-{label}",
                history_schedule=history_schedule,
                async_append=enabled,
            )
            for v in (baseline, op)
            for label, enabled in (("blocking", False), ("async", True))
        )
    if compare_ordered_pass:
        if not (
            ordered_reuse
            and cpu_payloads
            and aggregate
            and hot_reuse
            and history_schedule == "lookahead"
        ):
            raise ValueError("Ordered pass comparison requires saved mixed lookahead")
        return (
            replace(baseline, history_schedule=history_schedule),
            *(
                replace(
                    op,
                    name=f"opkv-{kind}",
                    history_schedule=history_schedule,
                    ordered_pass=kind,
                )
                for kind in ("generic", "direct")
            ),
        )
    if compare_cpu_partition:
        if not (
            global_cpu_partition
            and ordered_reuse
            and hot_reuse
            and aggregate
            and history_schedule == "lookahead"
        ):
            raise ValueError(
                "partition comparison requires mixed lookahead and matched saved payloads"
            )
        return (
            replace(baseline, history_schedule=history_schedule),
            replace(
                op,
                name="opkv-owner",
                history_schedule=history_schedule,
                global_cpu_partition=False,
            ),
            replace(op, name="opkv-global", history_schedule=history_schedule),
        )
    if compare_launch or compare_worker:
        if (
            history_schedule != "lookahead"
            or not hot_reuse
            or selection_handoff != "indices"
        ):
            raise ValueError(
                "launch comparison requires compact lookahead with hot reuse"
            )
        return tuple(
            replace(v, name=f"{v.name}-{schedule}", history_schedule=schedule)
            for v in (baseline, op)
            for schedule in (
                ("before_ffn", "worker")
                if compare_worker
                else ("lookahead", "before_ffn")
            )
        )
    if compare_prefetch or compare_ablations:
        if not (
            ordered_reuse
            and aggregate
            and cpu_payloads
            and hot_reuse
            and history_schedule in ("lookahead", "worker")
            and not coalesce
            and selection_handoff == "indices"
        ):
            raise ValueError(
                "prefetch comparison requires mixed lookahead with saved hot OP pages"
            )
        variants = (
            replace(baseline, history_schedule=history_schedule),
            replace(op, name="opkv-selective", history_schedule=history_schedule),
            replace(
                op,
                name="opkv-full-prefetch",
                history_schedule=history_schedule,
                full_prefetch=True,
            ),
        )
        if compare_ablations:
            selective = variants[1]
            return (
                *variants,
                replace(
                    selective,
                    name="ordered-only",
                    aggregate=False,
                    cpu_payloads=False,
                    global_cpu_partition=False,
                ),
                replace(selective, name="opkv-cpu-only", hot_reuse=False),
            )
        return variants
    if compare_cpu_payloads and history_schedule == "worker":
        if not (
            cpu_payloads
            and hot_reuse
            and global_cpu_partition
            and ordered_reuse
            and aggregate
            and batched_history
            and coalesce
            and selection_handoff == "indices"
        ):
            raise ValueError(
                "worker payload comparison requires a matched global metadata pool"
            )
        return (
            replace(baseline, history_schedule="worker"),
            replace(
                op, name="opkv-repack", cpu_payloads=False, history_schedule="worker"
            ),
            replace(
                op, name="opkv-payloads", cpu_payloads=True, history_schedule="worker"
            ),
        )
    if compare_schedule or history_schedule != "legacy":
        if selection_handoff != "indices" or any(
            (
                compare_attention,
                compare_hot_reuse,
                compare_selection_handoff,
                compare_cpu_payloads,
                compare_aggregation,
            )
        ):
            raise ValueError(
                "history schedule comparisons require hot reuse and compact indices"
            )
        if compare_schedule:
            if history_schedule != "legacy":
                raise ValueError("choose either a fixed schedule or a comparison")
            return tuple(
                replace(v, name=f"{v.name}-{schedule}", history_schedule=schedule)
                for v in (baseline, op)
                for schedule in ("demand", "lookahead")
            )
        return tuple(
            replace(v, history_schedule=history_schedule) for v in (baseline, op)
        )
    if compare_mask_kernel:
        return (
            baseline,
            replace(op, name="opkv-triton", mask_kernel="triton"),
            replace(op, name="opkv-native", mask_kernel="native_v1"),
        )
    if compare_attention:
        return (
            baseline,
            replace(
                baseline,
                name="cpu-masked",
                masked_cpu_attention=True,
                mask_kernel=mask_kernel,
            ),
            op,
        )
    if compare_aggregation:
        if not (ordered_reuse and aggregate and cpu_payloads and hot_reuse):
            raise ValueError(
                "aggregation comparison requires full Ordered/OP recall with saved CPU OP pages"
            )
        return (
            baseline,
            replace(op, name="opkv-full"),
            replace(op, name="ordered-only", aggregate=False, cpu_payloads=False),
        )
    if compare_selection_handoff:
        return tuple(
            replace(
                variant,
                name=f"{variant.backend}-{handoff}",
                selection_handoff=handoff,
            )
            for variant in (baseline, op)
            for handoff in ("mask", "indices")
        )
    if compare_cpu_payloads:
        if not hot_reuse:
            raise ValueError("payload comparison requires GPU reuse")
        return (
            baseline,
            replace(op, name="opkv-repack", cpu_payloads=False),
            replace(op, name="opkv-payloads", cpu_payloads=True),
        )
    if compare_hot_reuse:
        if not cpu_payloads:
            raise ValueError("hot-reuse comparison requires CPU OP payloads")
        return (
            baseline,
            replace(op, name="opkv-hot", hot_reuse=True),
            replace(op, name="opkv-cpu-only", hot_reuse=False),
        )
    return baseline, op


def measurement_order(variants, repeat):
    if repeat < 0 or len(variants) not in (2, 3, 4, 5):
        raise ValueError("expected a nonnegative repeat and two to five variants")
    if len(variants) == 2:
        return variants if repeat % 2 == 0 else tuple(reversed(variants))
    offset = repeat % len(variants)
    return variants[offset:] + variants[:offset]
