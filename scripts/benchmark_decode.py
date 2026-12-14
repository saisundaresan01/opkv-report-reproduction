"""Benchmark matched CPU and OPKV recall on fixed histories."""

import hashlib
import gzip
import json
import os
import platform
import time
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import torch
from vllm import LLM, SamplingParams

from opkv_reproduction.bounded_cache import bounded_native_cache, single_tail_enabled
from opkv_reproduction.query_window import HISTORY, WINDOW_MODES
from opkv_reproduction.budget import dense_residency_setting, kv_capacity
from opkv_reproduction.canonical import CanonicalCPU
from opkv_reproduction.execution_trace import load_execution_trace
from opkv_reproduction.infinigen_plugin import InfiniGenPlugin
from opkv_reproduction.selector_config import experiment_selector
from opkv_reproduction.skew import prepare_offline_weights, stock_skewed_model
from opkv_reproduction.op_pool import OPPool
from opkv_reproduction.profiling import stage_labels
from opkv_reproduction.recall_variants import recall_variants, measurement_order
from opkv_reproduction.vllm_adapter import decode_adapter
from opkv_reproduction.profile_summary import summarize_stage_events
from opkv_reproduction.profile_modes import active_overlap_profile_allowed
from provenance import record_provenance


class ReferenceTokens:
    """Force a recorded CPU trajectory without reading scores back to the host."""

    def __init__(self, tokens):
        self.tokens = tokens

    def __call__(self, prompt_ids, generated_ids, logits):
        target = self.tokens[len(generated_ids)]
        logits.fill_(-torch.inf)
        logits[target] = 0
        return logits


def make_engine(model, revision, batch, block_size, native_blocks):
    """Construct the single-process eager engine inside bounded_native_cache."""
    return LLM(
        model=model,
        revision=revision,
        tokenizer_revision=revision,
        dtype="float16",
        enforce_eager=True,
        max_model_len=2048,
        max_num_seqs=batch,
        max_num_batched_tokens=max(2048, 1920 * batch),
        enable_chunked_prefill=False,
        gpu_memory_utilization=0.8,
        num_gpu_blocks_override=native_blocks,
        block_size=block_size,
        hf_overrides={"sliding_window": 1 if single_tail_enabled() else block_size},
        seed=592,
        disable_log_stats=True,
    )


def main():
    keep_full_layers = dense_residency_setting(os.environ)
    resident_sketch_layers = os.getenv("OPKV_RESIDENT_SKETCH_LAYERS")
    if resident_sketch_layers is not None:
        resident_sketch_layers = int(resident_sketch_layers)
    model = os.getenv("OPKV_MODEL", "facebook/opt-6.7b")
    batch = int(os.getenv("OPKV_BATCH_SIZE", "2"))
    repeats = int(os.getenv("OPKV_REPEATS", "3"))
    aggregation = os.getenv("OPKV_AGGREGATION", "mean_probabilities")
    full_skew = os.getenv("OPKV_FULL_SKEW_KEYS") == "1"
    if full_skew and aggregation not in ("stock_layer_mean", "stock_layer_max"):
        raise ValueError("full-skew OPKV pilot requires a shared stock layer selector")
    count_policy = os.getenv("OPKV_COUNT_POLICY", "upstream")
    fraction = float(os.getenv("OPKV_KV_FRACTION", ".25"))
    block_size = int(os.getenv("OPKV_BLOCK_SIZE", "16"))
    threshold = float(os.getenv("OPKV_RETRIEVAL_THRESHOLD", ".6"))
    if not 0 < threshold <= 1:
        raise ValueError("retrieval threshold must lie in (0,1]")
    verify = os.getenv("OPKV_VERIFY", "0") == "1"
    verify_warmup = os.getenv("OPKV_VERIFY_WARMUP", "0") == "1"
    selection_handoff = os.getenv("OPKV_SELECTION_HANDOFF", "indices")
    if selection_handoff not in ("mask", "indices"):
        raise ValueError("selection handoff must be mask or indices")
    force_reference = os.getenv("OPKV_FORCE_REFERENCE", "0") == "1"
    compare_worker = os.getenv("OPKV_COMPARE_WORKER", "0") == "1"
    compare_active_page_leases = (
        os.getenv("OPKV_COMPARE_ACTIVE_PAGE_LEASES", "0") == "1"
    )
    active_page_leases = os.getenv("OPKV_ACTIVE_PAGE_LEASES", "0") == "1"
    compare_launch = os.getenv("OPKV_COMPARE_LAUNCH", "0") == "1"
    compare_schedule = os.getenv("OPKV_COMPARE_SCHEDULE", "0") == "1"
    history_schedule = os.getenv("OPKV_HISTORY_SCHEDULE", "legacy")
    compare_batched = os.getenv("OPKV_COMPARE_BATCHED_HISTORY", "0") == "1"
    compare_ordered_pass = os.getenv("OPKV_COMPARE_ORDERED_PASS", "0") == "1"
    compare_coalesce = os.getenv("OPKV_COMPARE_COALESCE", "0") == "1"
    compare_append = os.getenv("OPKV_COMPARE_APPEND", "0") == "1"
    compare_partition = os.getenv("OPKV_COMPARE_CPU_PARTITION", "0") == "1"
    global_cpu_pages = (
        int(os.environ["OPKV_GLOBAL_CPU_PAGES"])
        if "OPKV_GLOBAL_CPU_PAGES" in os.environ
        else None
    )
    compare_ablations = os.getenv("OPKV_COMPARE_ABLATIONS", "0") == "1"
    compare_prefetch = os.getenv("OPKV_COMPARE_PREFETCH", "0") == "1"
    if (compare_prefetch or compare_ablations) and os.getenv(
        "OPKV_MOVEMENT", "native"
    ) != "staged":
        raise ValueError("prefetch comparison requires staged movement")
    compare_mask_kernel = os.getenv("OPKV_COMPARE_MASK_KERNEL", "0") == "1"
    compare_attention = os.getenv("OPKV_COMPARE_ATTENTION", "0") == "1"
    compare_payloads = os.getenv("OPKV_COMPARE_CPU_PAYLOADS", "0") == "1"
    compare_hot = os.getenv("OPKV_COMPARE_HOT_REUSE", "0") == "1"
    compare_handoff = os.getenv("OPKV_COMPARE_SELECTION_HANDOFF", "0") == "1"
    compare_aggregation = os.getenv("OPKV_COMPARE_AGGREGATION", "0") == "1"
    configured_payloads = os.getenv("OPKV_CPU_PAYLOADS", "0") == "1"
    configured_hot = os.getenv("OPKV_HOT_REUSE", "1") == "1"
    ordered_reuse = os.getenv("OPKV_ORDERED_REUSE", "0") == "1"
    aggregate = os.getenv("OPKV_AGGREGATE", "1") == "1"
    eviction_policy = os.getenv("OPKV_EVICTION_POLICY", "global_fifo")
    fair_share_fraction = float(os.getenv("OPKV_FAIR_SHARE", ".25"))
    variants = recall_variants(
        cpu_payloads=configured_payloads,
        hot_reuse=configured_hot,
        compare_cpu_payloads=compare_payloads,
        compare_hot_reuse=compare_hot,
        selection_handoff=selection_handoff,
        compare_selection_handoff=compare_handoff,
        ordered_reuse=ordered_reuse,
        aggregate=aggregate,
        compare_aggregation=compare_aggregation,
        compare_attention=compare_attention,
        history_schedule=history_schedule,
        batched_history=os.getenv("OPKV_BATCHED_HISTORY", "0") == "1",
        compare_batched_history=compare_batched,
        compare_schedule=compare_schedule,
        compare_launch=compare_launch,
        compare_worker=compare_worker,
        compare_active_page_leases=compare_active_page_leases,
        compare_mask_kernel=compare_mask_kernel,
        compare_prefetch=compare_prefetch,
        compare_ablations=compare_ablations,
        global_cpu_partition=global_cpu_pages is not None,
        compare_cpu_partition=compare_partition,
        compare_ordered_pass=compare_ordered_pass,
        compare_append=compare_append,
        compare_coalesce=compare_coalesce,
        coalesce=os.getenv("OPKV_COALESCE", "0") == "1",
        async_append=os.getenv("OPKV_ASYNC_APPEND", "0") == "1",
        ordered_pass=os.getenv("OPKV_ORDERED_PASS", "generic"),
        mask_kernel=os.getenv("OPKV_MASK_KERNEL", "triton"),
    )
    native_pool = os.getenv("OPKV_NATIVE_POOL_LIBRARY")
    prefetch_keep_threshold = os.getenv("OPKV_PREFETCH_KEEP_THRESHOLD", "0")
    if prefetch_keep_threshold not in ("0", "1") or (
        prefetch_keep_threshold == "1" and not native_pool
    ):
        raise ValueError("prefetch threshold control requires a native pool and 0/1")
    if native_pool:
        if compare_payloads or active_page_leases or compare_active_page_leases:
            raise ValueError("native pool requires a simple CPU/OP comparison")
        variants = tuple(replace(v, cpu_payloads=False) for v in variants)
    if active_page_leases:
        if (
            history_schedule != "worker"
            or os.getenv("OPKV_BATCHED_HISTORY", "0") != "1"
            or os.getenv("OPKV_COALESCE", "0") != "1"
        ):
            raise ValueError("active page leases require calibrated worker recall")
        variants = tuple(
            replace(v, active_page_leases=v.backend == "opkv") for v in variants
        )
    if not aggregate and (not ordered_reuse or any(v.cpu_payloads for v in variants)):
        raise ValueError("no aggregation requires Ordered recall and no CPU OP cache")
    assert batch in (2, 4, 6, 8, 10) and repeats >= 1
    output_tokens = int(os.getenv("OPKV_OUTPUT_TOKENS", "128"))
    timing_warmup_steps = int(os.getenv("OPKV_TIMING_WARMUP_STEPS", "0"))
    if timing_warmup_steps < 0 or (
        timing_warmup_steps and timing_warmup_steps >= output_tokens - 1
    ):
        raise ValueError("timing warmup must leave at least one decode step")
    if not 2 <= output_tokens <= 128:
        raise ValueError("output tokens must lie between 2 and 128")
    native_blocks = int(os.getenv("OPKV_NATIVE_BLOCKS", str(max(16, 4 * batch + 2))))
    sources = json.loads(Path("configs/sources.json").read_text())
    prompt_manifest = Path(
        os.getenv("OPKV_PROMPT_MANIFEST", "data/sharegpt-opt-1920.json")
    )
    requests = json.loads(prompt_manifest.read_text())["requests"][:batch]
    selector, sample = experiment_selector(requests)
    reference_path = os.getenv("OPKV_REFERENCE_TRACE")
    reference = None
    if reference_path:
        if not force_reference:
            raise ValueError("external selection traces require fixed token histories")
        reference = load_execution_trace(
            reference_path,
            model=model,
            revision=sources["models"][model],
            request_hashes=[r["token_sha256"] for r in requests],
            aggregation=aggregation,
            count_policy=count_policy,
            output_tokens=output_tokens,
            selector=selector.metadata(),
        )
    params = SamplingParams(
        temperature=0,
        max_tokens=output_tokens,
        ignore_eos=True,
        detokenize=False,
        logprobs=2 if verify else None,
    )
    destination = Path(os.environ["OPKV_ARTIFACT_DIR"])
    join_at_attention = os.getenv("OPKV_JOIN_AT_ATTENTION") == "1"
    profile_mode = os.getenv("OPKV_PROFILE", "0")
    if profile_mode not in ("0", "1", "host"):
        raise ValueError("profile mode must be 0, 1 (Kineto), or host")
    profiling = profile_mode != "0"
    if profiling and (repeats != 1 or verify):
        raise ValueError(
            "profiling requires one repeat and unverified decode; use verified warmups"
        )
    profiled_active_overlap = active_overlap_profile_allowed(
        compare_active_page_leases=compare_active_page_leases,
        profile_mode=profile_mode,
        force_reference=force_reference,
        has_reference_trace=reference is not None,
        repeats=repeats,
        verify=verify,
    )
    profiled_payloads = (
        (
            profile_mode == "host"
            or (
                profile_mode == "1"
                and (
                    os.getenv("OPKV_PROFILE_SHORT") == "1"
                    or os.getenv("OPKV_PROFILE_PAYLOADS") == "1"
                )
            )
        )
        and compare_payloads
        and force_reference
        and reference is not None
        and not any(
            (
                compare_batched,
                compare_prefetch,
                compare_ablations,
                compare_coalesce,
                compare_append,
                compare_partition,
                compare_ordered_pass,
                compare_mask_kernel,
                compare_schedule,
                compare_launch,
                compare_worker,
                compare_active_page_leases,
                compare_attention,
                compare_hot,
                compare_handoff,
                compare_aggregation,
            )
        )
    )
    if (
        compare_batched
        or compare_prefetch
        or compare_ablations
        or compare_coalesce
        or compare_append
        or compare_partition
        or compare_ordered_pass
        or compare_mask_kernel
        or compare_schedule
        or compare_launch
        or compare_worker
        or compare_active_page_leases
        or compare_attention
        or compare_payloads
        or compare_hot
        or compare_handoff
        or compare_aggregation
    ) and (
        not force_reference
        or (profiling and not (profiled_active_overlap or profiled_payloads))
    ):
        raise ValueError(
            "component timing comparisons require fixed histories and no profiler; "
            "only the fixed-trace active-page diagnostic accepts Kineto"
        )
    records = []
    with (
        bounded_native_cache(
            max_sequences=batch,
            block_size=block_size,
            single_tail=single_tail_enabled(),
        ),
        ExitStack() as lifetime,
    ):
        llm = make_engine(
            model, sources["models"][model], batch, block_size, native_blocks
        )
        engine = llm.llm_engine
        runner = engine.model_executor.driver_worker.model_runner
        offline_weights, preparation = prepare_offline_weights(
            llm, sample, weight_heads=aggregation == "projected_probabilities"
        )
        if full_skew:
            lifetime.enter_context(stock_skewed_model(runner.model, offline_weights))
        if reference is not None:
            assert reference.layers == len(runner.model.model.decoder.layers)
        first = runner.model.model.decoder.layers[0].self_attn
        capacity = kv_capacity(
            batch_size=batch,
            prompt_tokens=1920,
            max_context=2048,
            layers=len(runner.model.model.decoder.layers),
            heads=first.num_heads,
            head_dim=first.head_dim,
            native_blocks=native_blocks,
            partial_ratio=selector.partial_ratio,
            query_history_tokens=HISTORY if aggregation in WINDOW_MODES else 0,
            resident_sketch_layers=resident_sketch_layers,
            keep_full_layers=keep_full_layers,
            concurrent_recall_tokens=max(409, selector.fixed_max_kv or 0)
            if compare_schedule or history_schedule != "legacy"
            else 0,
            block_size=block_size,
            fraction=fraction,
        )
        native_bytes = sum(
            cache.numel() * cache.element_size()
            for cache in engine.model_executor.driver_worker.gpu_cache[0]
        )
        assert native_bytes == capacity.native_bytes
        pool_type = OPPool
        if native_pool:
            from opkv_reproduction.native_pool import NativeOPPool

            pool_type = NativeOPPool
        pool = pool_type(
            hot_pages=capacity.hot_pages,
            scratch_pages=capacity.scratch_pages,
            heads=first.num_heads,
            dim=first.head_dim,
            block_size=block_size,
            cpu_pages_per_owner=(2048 + block_size - 1) // block_size,
            movement=os.getenv("OPKV_MOVEMENT", "native"),
            ordered_pass=os.getenv("OPKV_ORDERED_PASS", "generic"),
            planner=os.getenv("OPKV_PLANNER", "indexed"),
            packing=os.getenv("OPKV_PACKING", "batch"),
            global_cpu_pages=global_cpu_pages,
            cache_cpu_payloads=configured_payloads,
            exact_short_reuse=os.getenv("OPKV_EXACT_SHORT_REUSE") == "1",
            threshold_ratio=threshold,
            hot_reuse=configured_hot,
            eviction_policy=eviction_policy,
            fair_share_fraction=fair_share_fraction,
            ordered_reuse=ordered_reuse,
            aggregate=aggregate,
        )

        global_partition = pool.cpu_partition

        def run(
            variant,
            label,
            trace=None,
            record=False,
            targets=None,
        ):
            backend = variant.backend
            profile_key = (
                variant.name
                if sum(v.backend == backend for v in variants) > 1
                else backend
            )
            check_attention = verify or (verify_warmup and label.startswith("warmup-"))
            assert not pool.pages and not pool.resident
            if backend == "opkv":
                pool.cache_cpu_payloads = variant.cpu_payloads
                pool.hot_reuse = variant.hot_reuse
                pool.cpu_partition = (
                    global_partition if variant.global_cpu_partition else None
                )
                pool.ordered_pass = variant.ordered_pass
                pool.aggregate = variant.aggregate
                pool.full_prefetch = variant.full_prefetch
            pool.stats = {key: 0 for key in pool.stats}
            canonical = CanonicalCPU(
                runner.model,
                recall_tokens=lambda layer: 2048
                if layer < 2
                else max(416, selector.fixed_max_kv or 0),
                gpu_buffer=pool.scratch,
                keep_full_layers=keep_full_layers,
                dense_cpu_pages=os.getenv("OPKV_PREPACK_DENSE") == "1",
                async_append=variant.async_append,
                block_size=block_size,
            )
            audit_live = os.getenv("OPKV_AUDIT_REPLAY") == "1" and label.startswith(
                "warmup-"
            )
            if audit_live and (trace is None or not check_attention):
                raise ValueError(
                    "live-selector audit needs a frozen trace and verified warmup"
                )
            live_trace = [] if audit_live else None
            plugin = InfiniGenPlugin(
                runner.model,
                resident_sketch_layers=resident_sketch_layers,
                partial_ratio=selector.partial_ratio,
                fixed_max_kv=selector.fixed_max_kv,
                shared_prefill_dimensions=selector.shared_prefill_dimensions,
                dimension_rank=selector.dimension_rank,
                offline_weights=offline_weights,
                head_weights=(preparation or {}).get("projected_value_weights"),
                aggregation=aggregation,
                count_policy=count_policy,
                replay=trace,
                record_trace=record,
                live_replay_trace=live_trace,
                full_skew_keys=full_skew,
                cache_full_skew_indices=full_skew,
            )
            torch.cuda.reset_peak_memory_stats()
            with decode_adapter(
                backend=backend,
                runner=runner,
                canonical=canonical,
                plugin=plugin,
                op_pool=pool if backend == "opkv" else None,
                verify=check_attention,
                selection_handoff=variant.selection_handoff,
                masked_cpu_attention=variant.masked_cpu_attention,
                mask_kernel=variant.mask_kernel,
                history_schedule=variant.history_schedule,
                active_page_leases=variant.active_page_leases,
                join_at_attention=join_at_attention,
                batched_history=variant.batched_history,
                coalesce=variant.coalesce,
            ) as stats:
                for row, request in enumerate(requests):
                    request_params = params.clone()
                    if targets is not None:
                        request_params.logits_processors = [
                            ReferenceTokens(targets[row])
                        ]
                    engine.add_request(
                        f"{label}-{row}",
                        {"prompt_token_ids": request["prompt_token_ids"]},
                        request_params,
                    )
                torch.cuda.synchronize()
                prefill_start = time.perf_counter()
                first_outputs = engine.step()
                torch.cuda.synchronize()
                prefill_seconds = time.perf_counter() - prefill_start
                assert len(first_outputs) == batch and all(
                    len(out.outputs[0].token_ids) == 1 for out in first_outputs
                )
                assert canonical.peak_resident_full_bytes == getattr(
                    capacity, "resident_full_bytes", 0
                )
                projection_storage = plugin.projection_storage()
                allocation = plugin.sketch_allocation()
                assert (
                    allocation.get("query_history", 0) == capacity.query_history_bytes
                )
                assert (
                    allocation["gpu"] + allocation["stage"]
                    == capacity.partial_key_bytes
                )
                final = {out.request_id: out for out in first_outputs}
                capture = profiling and label.startswith("run-")
                kineto = capture and profile_mode == "1"
                short_trace = os.getenv("OPKV_PROFILE_SHORT") == "1"
                full_trace = os.getenv("OPKV_PROFILE_FULL") == "1"
                if short_trace and full_trace:
                    raise ValueError("choose full or short profiling, not both")
                profile_wait, profile_warmup, profile_active = (
                    (0, 0, output_tokens - 1)
                    if full_trace
                    else (0, 1, output_tokens - 2)
                    if short_trace
                    else (119, 1, 7)
                )
                profiler = (
                    torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ],
                        schedule=torch.profiler.schedule(
                            wait=profile_wait,
                            warmup=profile_warmup,
                            active=profile_active,
                            repeat=1,
                        ),
                    )
                    if kineto
                    else nullcontext()
                )
                start = time.perf_counter()
                profile_step = 0
                decode_step = 0
                warm_window_start = None
                with (
                    stage_labels(runner.model, host_only=not kineto)
                    if capture
                    else nullcontext()
                ) as stage_clock:
                    if capture:
                        stage_clock.active = not kineto or (
                            profile_wait + profile_warmup == 0
                        )
                    with profiler as prof:
                        while engine.has_unfinished_requests():
                            for out in engine.step():
                                final[out.request_id] = out
                            decode_step += 1
                            if (
                                timing_warmup_steps
                                and decode_step == timing_warmup_steps
                            ):
                                torch.cuda.synchronize()
                                warm_window_start = time.perf_counter()
                            if kineto:
                                prof.step()
                                profile_step += 1
                                stage_clock.active = (
                                    profile_wait + profile_warmup
                                    <= profile_step
                                    < profile_wait + profile_warmup + profile_active
                                )
                        torch.cuda.synchronize()
                decode_seconds = time.perf_counter() - start
                warm_window_seconds = (
                    time.perf_counter() - warm_window_start
                    if warm_window_start is not None
                    else None
                )
                if capture and not kineto:
                    stage_report = dict(
                        job_id=os.getenv("SLURM_JOB_ID"),
                        batch_size=batch,
                        backend=backend,
                        variant=variant.name,
                        active_decode_steps=output_tokens - 1,
                        excluded_decode_steps=0,
                        scope="Per-thread host service in all timed decode steps, including waits",
                        recall_worker_host_stages=stage_clock.stages,
                        main_host_stages=stage_clock.main_stages,
                    )
                    (destination / f"profile-stages-{profile_key}.json").write_text(
                        json.dumps(stage_report, indent=2)
                    )
                if kineto:
                    averages = None if full_trace else prof.key_averages()
                    if averages is not None:
                        (destination / f"profile-{profile_key}-cpu.txt").write_text(
                            averages.table(sort_by="self_cpu_time_total", row_limit=50)
                        )
                        (destination / f"profile-{profile_key}-cuda.txt").write_text(
                            averages.table(
                                sort_by="self_device_time_total", row_limit=50
                            )
                        )
                    scratch = destination / "profile-traces"
                    scratch.mkdir(parents=True, exist_ok=True)
                    trace_file = scratch / f"{profile_key}.json"
                    prof.export_chrome_trace(str(trace_file))
                    with trace_file.open("rb") as handle:
                        profile_hash = hashlib.file_digest(handle, "sha256").hexdigest()
                    stage_report = dict(
                        scope="Captured decode iterations; instrumented inclusive CPU/device service times, not wall-clock throughput; nested labels must not be added to parents",
                        job_id=os.getenv("SLURM_JOB_ID"),
                        backend=backend,
                        variant=variant.name,
                        batch_size=batch,
                        active_decode_steps=profile_active,
                        excluded_decode_steps=profile_wait + profile_warmup,
                        trace_path=str(trace_file),
                        trace_sha256=profile_hash,
                        recall_worker_host_stages=stage_clock.stages,
                        aggregation="CPU scopes only; device service correlated to CPU scopes; separate same-named CUDA annotations excluded",
                        stage_source="chrome_user_annotations"
                        if full_trace
                        else "torch_key_averages",
                        stages=(
                            summarize_stage_events(
                                averages,
                                cpu_device=torch.autograd.DeviceType.CPU,
                            )
                            if averages is not None
                            else {}
                        ),
                    )
                    (destination / f"profile-stages-{profile_key}.json").write_text(
                        json.dumps(stage_report, indent=2)
                    )
                assert len(final) == batch
                tokens = [
                    list(final[f"{label}-{row}"].outputs[0].token_ids)
                    for row in range(batch)
                ]
                assert all(len(row) == output_tokens for row in tokens)
                artifact = {"tokens": tokens}
                if verify:
                    artifact["logprobs"] = [
                        [
                            {token: value.logprob for token, value in step.items()}
                            for step in final[f"{label}-{row}"].outputs[0].logprobs
                        ]
                        for row in range(batch)
                    ]
                (destination / f"tokens-{label}.json").write_text(json.dumps(artifact))
            if trace is not None:
                assert plugin.replay_cursor == len(trace)
            if live_trace is not None:
                assert len(live_trace) == len(trace)
                with gzip.open(destination / f"live-{label}.json.gz", "wt") as stream:
                    json.dump(live_trace, stream, separators=(",", ":"))
            count = batch * (output_tokens - 1)
            result = dict(
                backend=backend,
                variant=variant.name,
                selection_handoff=variant.selection_handoff,
                sketch_allocation=allocation,
                selector_projection_storage=projection_storage,
                sketch_traffic=dict(plugin.sketch_bytes),
                cpu_payload_cache=backend == "opkv" and pool.cache_cpu_payloads,
                hot_reuse=pool.hot_reuse if backend == "opkv" else None,
                aggregate=pool.aggregate if backend == "opkv" else None,
                profiled=capture,
                correctness_verification=check_attention,
                prefetch_keep_threshold=backend == "opkv"
                and pool.full_prefetch
                and prefetch_keep_threshold == "1",
                trajectory="cpu_reference_forced" if targets is not None else "greedy",
                prefill_seconds=prefill_seconds,
                decode_seconds=decode_seconds,
                decoded_tokens=count,
                decode_tokens_per_second=count / decode_seconds,
                paper_numerator_128_tokens_per_second=batch
                * output_tokens
                / decode_seconds,
                stats=stats,
                mean_recall_count=sum(plugin.selection_counts)
                / len(plugin.selection_counts),
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                output_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
            )
            if warm_window_seconds is not None:
                result.update(
                    timing_warmup_steps=timing_warmup_steps,
                    warm_window_seconds=warm_window_seconds,
                    warm_window_tokens=batch
                    * (output_tokens - 1 - timing_warmup_steps),
                    warm_window_tokens_per_second=(
                        batch
                        * (output_tokens - 1 - timing_warmup_steps)
                        / warm_window_seconds
                    ),
                    warm_window_scope="CUDA synchronized after warmup and at end; forced trace",
                )
            return result, plugin.selection_trace, tokens

        if os.getenv("OPKV_AUDIT_FEEDBACK") == "1":
            if (
                reference is None
                or not verify_warmup
                or not force_reference
                or [v.backend for v in variants] != ["cpu", "opkv"]
            ):
                raise ValueError(
                    "feedback audit needs verified CPU/OP arms and fixed reference output tokens"
                )
            observations = {}
            for variant in variants:
                run_record, frames, tokens = run(
                    variant,
                    f"warmup-feedback-{variant.backend}",
                    record=True,
                    targets=reference.targets,
                )
                assert tokens == reference.targets and len(frames) == len(
                    reference.frames
                )
                with gzip.open(
                    destination / f"feedback-{variant.backend}.json.gz", "wt"
                ) as stream:
                    json.dump(frames, stream, separators=(",", ":"))
                observations[variant.backend] = run_record
            (destination / "feedback.json").write_text(
                json.dumps(observations, indent=2)
            )
            return
        if reference is None:
            warm_cpu, trace, expected = run(variants[0], "warmup-cpu", record=True)
        else:
            trace, expected = reference.frames, reference.targets
            warm_cpu, _, tokens = run(
                variants[0], "warmup-cpu", trace=trace, targets=expected
            )
            assert tokens == expected
        trace_hash = hashlib.sha256(
            json.dumps(trace, separators=(",", ":")).encode()
        ).hexdigest()
        with gzip.open(destination / "selection-trace.json.gz", "wt") as handle:
            json.dump(
                {
                    "model": model,
                    "model_revision": sources["models"][model],
                    "num_layers": len(runner.model.model.decoder.layers),
                    "prompt_tokens": 1920,
                    "output_tokens": output_tokens,
                    "request_hashes": [r["token_sha256"] for r in requests],
                    "selector": selector.metadata(),
                    "aggregation": aggregation,
                    "count_policy": count_policy,
                    "reference_token_ids": expected,
                    "selection_trace_sha256": trace_hash,
                    "reference_output_sha256": hashlib.sha256(
                        json.dumps(expected).encode()
                    ).hexdigest(),
                    "trace": trace,
                },
                handle,
            )
        targets = expected if force_reference else None
        warmups = [warm_cpu]
        for variant in variants[1:]:
            warm_op, _, tokens = run(
                variant,
                f"warmup-{variant.name}",
                trace=trace,
                targets=targets,
            )
            warmups.append(warm_op)
            (destination / "warmup.json").write_text(json.dumps(warmups, indent=2))
            assert tokens == expected, (
                "warmup tokens differ; inspect saved token artifacts"
            )
        for repeat in range(repeats):
            for variant in measurement_order(variants, repeat):
                result, _, tokens = run(
                    variant,
                    f"run-{repeat}-{variant.name}",
                    trace=trace,
                    targets=targets,
                )
                assert tokens == expected
                result.update(
                    repeat=repeat,
                    job_id=os.getenv("SLURM_JOB_ID"),
                    batch_size=batch,
                    aggregation=aggregation,
                    count_policy=count_policy,
                    selection_trace_sha256=trace_hash,
                )
                records.append(result)
                with (destination / "runs.jsonl").open("a") as handle:
                    handle.write(json.dumps(result) + "\n")
                print(
                    json.dumps(
                        {k: v for k, v in result.items() if k not in ("stats",)}
                    ),
                    flush=True,
                )
        report = dict(
            selector=selector.metadata(),
            offline_preparation=preparation,
            compare_attention=compare_attention,
            compare_schedule=compare_schedule,
            compare_launch=compare_launch,
            compare_worker=compare_worker,
            compare_active_page_leases=compare_active_page_leases,
            active_page_leases=active_page_leases,
            compare_batched_history=compare_batched,
            compare_mask_kernel=compare_mask_kernel,
            prefetch_keep_threshold=prefetch_keep_threshold == "1",
            compare_prefetch=compare_prefetch,
            compare_ablations=compare_ablations,
            ordered_reuse=pool.ordered_reuse,
            aggregate=None if compare_aggregation or compare_ablations else aggregate,
            compare_aggregation=compare_aggregation,
            compare_ordered_pass=compare_ordered_pass,
            compare_append=compare_append,
            compare_coalesce=compare_coalesce,
            eviction_policy=eviction_policy,
            fair_share_fraction=fair_share_fraction
            if eviction_policy == "request_hit_rate"
            else None,
            selection_handoff=None if compare_handoff else selection_handoff,
            compare_selection_handoff=compare_handoff,
            movement=pool.movement,
            planner=pool.planner,
            global_cpu_pages=global_cpu_pages,
            compare_cpu_partition=compare_partition,
            packing=pool.packing,
            cpu_payload_cache=False
            if native_pool
            else (
                None
                if compare_payloads or compare_aggregation or compare_ablations
                else configured_payloads
            ),
            compare_cpu_payloads=compare_payloads,
            compare_hot_reuse=compare_hot,
            hot_reuse=None if compare_hot or compare_ablations else configured_hot,
            single_native_tail=single_tail_enabled(),
            join_at_attention=join_at_attention,
            exact_short_reuse=pool.exact_short_reuse,
            variants=[asdict(variant) for variant in variants],
            native_blocks=native_blocks,
            block_size=block_size,
            threshold_ratio=threshold,
            model=model,
            batch_size=batch,
            output_tokens=output_tokens,
            full_skew_keys=full_skew,
            native_pool=bool(native_pool),
            dense_cpu_pages=os.getenv("OPKV_PREPACK_DENSE") == "1",
            repeats=repeats,
            aggregation=aggregation,
            count_policy=count_policy,
            trajectory="cpu_reference_forced" if force_reference else "greedy",
            capacity=asdict(capacity),
            resident_sketch_layers=resident_sketch_layers,
            keep_full_layers=keep_full_layers,
            persistent_kv_bound_bytes=capacity.allocated_bound_bytes,
            actual_native_cache_bytes=native_bytes,
            hardware=dict(
                hostname=platform.node(),
                gpu_name=torch.cuda.get_device_name(),
                gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                torch_threads=torch.get_num_threads(),
            ),
            request_hashes=[r["token_sha256"] for r in requests],
            reference_trace_sha256=reference.file_sha256
            if reference is not None
            else None,
            runs=records,
            scope="controlled replay decode timing under the recorded schedule, kernel, selector and budget",
        )
        (destination / "benchmark.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    record_provenance()
    main()
