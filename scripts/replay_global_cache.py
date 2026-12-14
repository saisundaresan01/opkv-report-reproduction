"""Replay fixed-cohort selection metadata; predicts counts, never throughput."""

import argparse
import gzip
import hashlib
import json
from collections import OrderedDict, deque
from math import ceil
from pathlib import Path

from opkv_reproduction.budget import resident_dense_count
from opkv_reproduction.page_index import PageIndex
from opkv_reproduction.recall import Page
from opkv_reproduction.eviction import RequestHitRateEvictor
from opkv_reproduction.ordered import plan_mixed_recall


class WorkingSetCapacityError(ValueError):
    """A selected attention group needs more simultaneously protected slots."""


def replay(
    trace,
    *,
    batch,
    hot_pages,
    page_bytes,
    threshold,
    block_size=16,
    cpu_pages=None,
    global_cpu_pages=None,
    hot_reuse=True,
    eviction_policy="global_fifo",
    fair_share_fraction=0.25,
    ordered_reuse=False,
    aggregate=True,
    warmup_decode_steps=None,
    record_window_uploads=False,
    keep_full_layers=False,
    separate_current=False,
    full_prefetch=False,
    verify_plan=None,
    mixed_planner=plan_mixed_recall,
):
    """Mirror physical-pool admission without allocating or moving KV payloads."""
    layers = max(frame["layer"] for frame in trace) + 1
    cpu_pages = cpu_pages or ceil(2048 / block_size)
    if not aggregate and not ordered_reuse:
        raise ValueError("no-aggregation recall requires Ordered pages")
    if full_prefetch and not (hot_reuse and ordered_reuse and aggregate):
        raise ValueError("full prefetch requires mixed recall with hot OP pages")
    source_counts = dict(cpu_pages=0, gpu_pages=0, gathered_slots=0)
    frames_per_step = batch * (layers - 2)
    assert len(trace) % frames_per_step == 0
    steps = len(trace) // frames_per_step
    if warmup_decode_steps is not None and (
        type(warmup_decode_steps) is not int or not 0 <= warmup_decode_steps < steps
    ):
        raise ValueError("warmup must leave at least one measured decode step")
    offloaded_dense = 2 - resident_dense_count(keep_full_layers)
    resident, owners, next_id = OrderedDict(), {}, 0
    if eviction_policy not in (
        "global_fifo",
        "global_lru",
        "global_mru",
        "request_hit_rate",
    ):
        raise ValueError("unknown GPU page eviction policy")
    evictor = (
        RequestHitRateEvictor(
            capacity=hot_pages, fair_share_fraction=fair_share_fraction
        )
        if eviction_policy == "request_hit_rate"
        else None
    )
    if evictor is not None:
        for request in range(batch):
            evictor.register(request)
    widest = dict(pages=0, slots=0)
    layer_stats = {}
    window_layers = {}
    window_upload_pages = {"cpu": [], "opkv": []} if record_window_uploads else None
    window_evictions = window_cpu_bytes = window_full_bytes = 0
    if global_cpu_pages is not None and (
        type(global_cpu_pages) is not int or global_cpu_pages < 1
    ):
        raise ValueError("positive global CPU capacity required")
    request_pages = [deque() for _ in range(batch)]
    cpu_evictions = cross_request_evictions = 0
    ordered_counts = {}
    ordered_stats = dict(
        gpu_hits=0, cpu_hits=0, recalled_pages=0, h2d_bytes=0, invalidations=0
    )
    evictions, cpu_bytes, full_bytes = 0, 0, 0
    batch_keys = set()
    deferred_slots = 0
    for position, frame in enumerate(trace):
        if position % batch == 0:
            batch_keys.clear()
            deferred_slots = 0
        if not hot_reuse and (not separate_current or position % batch == 0):
            if ordered_reuse:
                for key in tuple(resident):
                    if key[1] >= 0:
                        del resident[key]
                        if evictor is not None:
                            evictor.discard(key)
            else:
                resident.clear()
                if evictor is not None:
                    evictor.clear_pages()
        layer, history = frame["layer"], frame["history_tokens"]
        step = position // frames_per_step
        in_window = warmup_decode_steps is not None and step >= warmup_decode_steps
        assert layer == 2 + (position // batch) % (layers - 2)
        assert history == 1920 + step
        owner = (position % batch, layer)
        selected = sorted(frame["ids"] + [history])
        assert (
            len(set(selected)) == len(selected)
            and min(selected) >= 0
            and max(selected) == history
        )
        if separate_current:
            selected.pop()
        token_count = history if separate_current else history + 1
        index = owners.setdefault(
            owner, PageIndex(capacity=cpu_pages, block_size=block_size)
        )
        if ordered_reuse:
            previous_count = ordered_counts.get(owner)
            if previous_count is not None and previous_count % block_size:
                key = (owner, -1 - (previous_count - 1) // block_size)
                if key in resident:
                    del resident[key]
                    if evictor is not None:
                        evictor.discard(key)
                    ordered_stats["invalidations"] += 1
            ordered_counts[owner] = token_count
            plan = mixed_planner(
                selected,
                [
                    Page(
                        p.page_id,
                        p.tokens,
                        "gpu" if (owner, p.page_id) in resident else "cpu",
                    )
                    for p in index
                ],
                token_count=token_count,
                block_size=block_size,
                threshold_ratio=threshold,
                gpu_ordered=[
                    block
                    for block in range(ceil(token_count / block_size))
                    if (owner, -1 - block) in resident
                ],
                aggregate=aggregate,
                full_prefetch=full_prefetch,
            )
        else:
            plan = index.plan(
                selected,
                token_count=token_count,
                threshold_ratio=threshold,
                is_gpu=lambda pid: (owner, pid) in resident,
            )
        if verify_plan is not None:
            verify_plan(index, selected, token_count, owner, resident, plan)
        created = [
            Page(next_id + i, tokens) for i, tokens in enumerate(plan.aggregated_tokens)
        ]
        next_id += len(created)
        used = list(plan.reused_pages) + created
        if len(used) > widest["pages"]:
            widest = dict(
                pages=len(used),
                slots=len(used) * block_size,
                step=step,
                layer=layer,
                row=owner[0],
                selected=len(selected),
            )
        if len(used) > hot_pages:
            raise WorkingSetCapacityError(
                f"row at frame {position} needs {len(used)} hot pages, capacity {hot_pages}"
            )
        gpu_hits = sum(p.tier == "gpu" for p in plan.reused_pages)
        if evictor is not None:
            evictor.observe(owner[0], gpu_hits=gpu_hits, recalled_pages=len(used))
        protected = {(owner, p.page_id) for p in used}
        if separate_current:
            batch_keys.update(protected)
            protected = batch_keys
        moved = 0
        if full_prefetch:
            distinct = {t // block_size for p in created for t in p.tokens}
            borrowed = {
                (owner, -1 - b) for b in distinct if (owner, -1 - b) in resident
            }
            protected = protected.union(borrowed)
            cold = len(distinct) - len(borrowed)
            source_counts["cpu_pages"] += cold
            source_counts["gpu_pages"] += len(borrowed)
            source_counts["gathered_slots"] += sum(len(p.tokens) for p in created)
            # The regular count below includes one transfer per admission.
            # New OP pages assemble on GPU from distinct whole source pages.
            moved = (cold - len(created)) * page_bytes
        for page in used:
            key = (owner, page.page_id)
            if key in resident:
                if eviction_policy == "global_lru":
                    resident.move_to_end(key)
                continue
            if len(resident) + deferred_slots == hot_pages:
                victim = (
                    evictor.victim(protected)
                    if evictor is not None
                    else next(
                        (
                            key
                            for key in (
                                reversed(resident)
                                if eviction_policy == "global_mru"
                                else resident
                            )
                            if key not in protected
                        ),
                        None,
                    )
                )
                if victim is None:
                    raise WorkingSetCapacityError(
                        f"grouped attention has no unprotected hot slot at frame {position}, capacity {hot_pages}"
                    )
                del resident[victim]
                if evictor is not None:
                    evictor.discard(victim)
                evictions += 1
                if in_window:
                    window_evictions += 1
            resident[key] = True
            if evictor is not None:
                evictor.admit(key, owner[0])
            moved += page_bytes
        counts = dict(
            gpu_hits=gpu_hits,
            cpu_hits=sum(p.tier == "cpu" for p in plan.reused_pages),
            aggregated_pages=len(created),
            recalled_pages=len(used),
            h2d_bytes=moved,
        )
        if ordered_reuse:
            ordered_gpu = sum(
                p.page_id < 0 and p.tier == "gpu" for p in plan.reused_pages
            )
            ordered_cpu = sum(
                p.page_id < 0 and p.tier == "cpu" for p in plan.reused_pages
            )
            ordered_stats["gpu_hits"] += ordered_gpu
            ordered_stats["cpu_hits"] += ordered_cpu
            ordered_stats["recalled_pages"] += ordered_gpu + ordered_cpu
            ordered_stats["h2d_bytes"] += ordered_cpu * page_bytes
        stats = layer_stats.setdefault(layer, dict.fromkeys(counts, 0))
        for name, value in counts.items():
            stats[name] += value
        if in_window:
            window_layer = window_layers.setdefault(layer, dict.fromkeys(counts, 0))
            for name, value in counts.items():
                window_layer[name] += value
        for page in created:
            expired_key = None
            if global_cpu_pages is None:
                expired = index.append(page)
                if expired is not None:
                    expired_key = owner, expired.page_id
            else:
                if sum(map(len, request_pages)) == global_cpu_pages:
                    # Independent scan of request sizes and oldest IDs, with no
                    # physical allocator or slot state shared with the GPU run.
                    q = max(
                        (q for q in request_pages if q),
                        key=lambda q: (len(q), -q[0][1]),
                    )
                    expired_key = q.popleft()
                    old_owner, pid = expired_key
                    assert owners[old_owner].pop_oldest().page_id == pid
                    cpu_evictions += 1
                    cross_request_evictions += old_owner[0] != owner[0]
                request_pages[owner[0]].append((owner, page.page_id))
                index.append_growing(page, global_cpu_pages)
            if expired_key is not None:
                if resident.pop(expired_key, None) and expired_key in batch_keys:
                    deferred_slots += 1
                if evictor is not None:
                    evictor.discard(expired_key)
        selected_bytes = ceil(len(selected) / block_size) * page_bytes
        cpu_bytes += selected_bytes
        if in_window:
            window_cpu_bytes += selected_bytes
            if record_window_uploads:
                window_upload_pages["cpu"].append(selected_bytes // page_bytes)
                window_upload_pages["opkv"].append(moved // page_bytes)
        if position % frames_per_step == 0 and offloaded_dense:
            full_step_bytes = (
                batch * offloaded_dense * ceil((history + 1) / block_size) * page_bytes
            )
            full_bytes += full_step_bytes
            if in_window:
                window_full_bytes += full_step_bytes
    total = {name: sum(s[name] for s in layer_stats.values()) for name in counts}
    total["evictions"] = evictions
    result = dict(
        stats=total,
        layer_stats=layer_stats,
        cpu_total_kv_h2d_bytes=cpu_bytes + full_bytes,
        opkv_total_kv_h2d_bytes=total["h2d_bytes"] + full_bytes,
        full_layer_h2d_bytes=full_bytes,
        fairness_relaxations=evictor.fairness_relaxations if evictor is not None else 0,
        ordered_recall=ordered_stats,
        widest_physical_row=widest,
    )
    if record_window_uploads:
        assert warmup_decode_steps is not None
        result["window_upload_pages"] = window_upload_pages
    if global_cpu_pages is not None:
        result["cpu_op_partition"] = dict(
            capacity_pages=global_cpu_pages,
            evictions=cpu_evictions,
            cross_request_evictions=cross_request_evictions,
        )
    if full_prefetch:
        result["full_prefetch_sources"] = source_counts
    if warmup_decode_steps is not None:
        window_total = {
            name: sum(s[name] for s in window_layers.values()) for name in counts
        }
        window_total["evictions"] = window_evictions
        result.update(
            window_scope="CPU model window retaining warmed cache state; physical matching applies to full-trace counters",
            warmup_decode_steps=warmup_decode_steps,
            window_decode_steps=steps - warmup_decode_steps,
            window_stats=window_total,
            window_layer_stats=window_layers,
            window_cpu_total_kv_h2d_bytes=window_cpu_bytes + window_full_bytes,
            window_opkv_total_kv_h2d_bytes=window_total["h2d_bytes"]
            + window_full_bytes,
            window_full_layer_h2d_bytes=window_full_bytes,
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--benchmark", required=True, type=Path)
    parser.add_argument("--hot-pages", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--hot-reuse", choices=("on", "off"))
    parser.add_argument(
        "--eviction-policy", choices=("global_fifo", "global_mru", "request_hit_rate")
    )
    parser.add_argument("--fair-share", type=float)
    parser.add_argument("--ordered-reuse", choices=("on", "off"))
    parser.add_argument("--op-aggregation", choices=("on", "off"))
    parser.add_argument("--warmup-decode-steps", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text())
    runs = benchmark.get("runs")
    if runs is None:
        runs = [
            dict(
                backend=case["backend"],
                selection_trace_sha256=case["selection_trace_sha256"],
                stats=case,
            )
            for case in benchmark.get("cases", ())
        ]
    assert runs, "benchmark or bounded correctness cases are required"
    with gzip.open(args.trace, "rt") as handle:
        data = json.load(handle)
    for key in ("model", "aggregation", "count_policy", "request_hashes"):
        assert data[key] == benchmark[key]
    trace = data["trace"]
    digest = hashlib.sha256(
        json.dumps(trace, separators=(",", ":")).encode()
    ).hexdigest()
    assert all(r["selection_trace_sha256"] == digest for r in runs)
    hot_pages = args.hot_pages or benchmark["capacity"]["hot_pages"]
    threshold = (
        args.threshold
        if args.threshold is not None
        else benchmark.get("threshold_ratio", 0.6)
    )
    hot_reuse = (
        benchmark.get("hot_reuse", True)
        if args.hot_reuse is None
        else args.hot_reuse == "on"
    )
    assert hot_pages > 0
    eviction_policy = args.eviction_policy or benchmark.get(
        "eviction_policy", "global_fifo"
    )
    fair_share = benchmark.get("fair_share_fraction")
    if args.fair_share is not None:
        fair_share = args.fair_share
    if fair_share is None:
        fair_share = 0.25
    ordered_reuse = (
        benchmark.get("ordered_reuse", False)
        if args.ordered_reuse is None
        else args.ordered_reuse == "on"
    )
    aggregate = (
        benchmark.get("aggregate", True)
        if args.op_aggregation is None
        else args.op_aggregation == "on"
    )
    layouts = {"history_recall" in run["stats"] for run in runs}
    if len(layouts) != 1:
        raise ValueError("one physical replay requires a common current-token layout")
    separate_current = layouts.pop()
    policies = {
        "full_prefetch_sources" in r["stats"] for r in runs if r["backend"] == "opkv"
    }
    if len(policies) > 1:
        raise ValueError(
            "use the prefetch fidelity collector for a mixed-policy benchmark"
        )
    full_prefetch = True in policies
    result = replay(
        trace,
        separate_current=separate_current,
        global_cpu_pages=benchmark.get("global_cpu_pages"),
        keep_full_layers=benchmark.get("keep_full_layers", False),
        full_prefetch=full_prefetch,
        batch=benchmark["batch_size"],
        hot_pages=hot_pages,
        page_bytes=benchmark["capacity"]["page_bytes"],
        block_size=benchmark.get("block_size", 16),
        threshold=threshold,
        hot_reuse=hot_reuse,
        eviction_policy=eviction_policy,
        fair_share_fraction=fair_share,
        ordered_reuse=ordered_reuse,
        aggregate=aggregate,
        warmup_decode_steps=args.warmup_decode_steps,
    )
    matched = (
        hot_pages == benchmark["capacity"]["hot_pages"]
        and threshold == benchmark.get("threshold_ratio", 0.6)
        and hot_reuse == benchmark.get("hot_reuse", True)
        and eviction_policy == benchmark.get("eviction_policy", "global_fifo")
        and ordered_reuse == benchmark.get("ordered_reuse", False)
        and aggregate == benchmark.get("aggregate", True)
        and (
            eviction_policy != "request_hit_rate"
            or fair_share == benchmark.get("fair_share_fraction", 0.25)
        )
    )
    if matched:
        for run in runs:
            expected_bytes = result[f"{run['backend']}_total_kv_h2d_bytes"]
            assert run["stats"]["h2d_recall_bytes"] == expected_bytes
            if run["backend"] == "opkv":
                assert run["stats"]["op_pool"] == result["stats"]
                if benchmark.get("global_cpu_pages"):
                    assert (
                        run["stats"]["cpu_op_partition"] == result["cpu_op_partition"]
                    )
                    payload = run["stats"]["cpu_op_payloads"]
                    expected_peak = (
                        benchmark["global_cpu_pages"]
                        * benchmark["capacity"]["page_bytes"]
                        if payload["enabled"]
                        else 0
                    )
                    assert payload["peak_bytes"] == expected_peak
                if full_prefetch:
                    assert (
                        run["stats"]["full_prefetch_sources"]
                        == result["full_prefetch_sources"]
                    )
                if ordered_reuse:
                    assert run["stats"]["ordered_recall"] == result["ordered_recall"]
                payload = run["stats"].get("cpu_op_payloads", {})
                if payload.get("enabled"):
                    page_bytes = benchmark["capacity"]["page_bytes"]
                    assert (
                        payload["read_bytes"]
                        == (
                            result["stats"]["cpu_hits"]
                            - result["ordered_recall"]["cpu_hits"]
                        )
                        * page_bytes
                    )
                    assert (
                        payload["write_bytes"]
                        == result["stats"]["aggregated_pages"] * page_bytes
                    )
                if eviction_policy == "request_hit_rate":
                    assert (
                        run["stats"]["op_pool_policy"]["fairness_relaxations"]
                        == result["fairness_relaxations"]
                    )
                if "op_pool_layers" in run["stats"]:
                    assert {
                        int(k): v for k, v in run["stats"]["op_pool_layers"].items()
                    } == result["layer_stats"]
    report = dict(
        scope="CPU metadata trace replay; no KV payload, GPU execution or timing",
        source_benchmark=str(args.benchmark),
        selection_trace_sha256=digest,
        batch_size=benchmark["batch_size"],
        block_size=benchmark.get("block_size", 16),
        hot_pages=hot_pages,
        threshold=threshold,
        hot_reuse=hot_reuse,
        eviction_policy=eviction_policy,
        ordered_reuse=ordered_reuse,
        aggregate=aggregate,
        fair_share_fraction=fair_share
        if eviction_policy == "request_hit_rate"
        else None,
        physical_counters_matched=matched,
        **result,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "layer_stats"}, indent=2))


if __name__ == "__main__":
    main()
