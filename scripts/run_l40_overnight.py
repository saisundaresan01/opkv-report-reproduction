"""Prepare or explicitly run a finite, resumable 50-prompt L40 campaign."""

import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import json
from math import ceil, gcd, isfinite
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
GPU_PYTHON = os.getenv(
    "OPKV_GPU_PYTHON", str(ROOT / "environments/vllm072/.venv/bin/python")
)
ANALYSIS_PYTHON = os.getenv("OPKV_ANALYSIS_PYTHON", sys.executable)
CPU_AFFINITY = os.getenv(
    "OPKV_CPU_AFFINITY", ",".join(map(str, sorted(os.sched_getaffinity(0))[:8]))
)
VERIFY_AFFINITY = os.getenv("OPKV_VERIFY_AFFINITY", CPU_AFFINITY)
FAMILIES = ("main", "ablation", "profiles", "sensitivity")
GPU_LOCK = Path("/tmp/opkv-overnight-gpu.lock")


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def cohorts(count, batch, balanced=False):
    """Prioritize prompts outside the original ten; keep every batch distinct."""
    if not 1 <= batch <= count:
        raise ValueError("batch must fit the unique prompt count")
    order = list(range(10, count)) + list(range(min(10, count)))
    number = count // gcd(count, batch) if balanced else ceil(count / batch)
    return [
        [order[(j * batch + i) % count] for i in range(batch)] for j in range(number)
    ]


def source_hashes():
    paths = sorted((ROOT / "src").rglob("*.py"))
    paths += sorted((ROOT / "src").rglob("*.cpp"))
    paths += sorted((ROOT / "src").rglob("*.cu"))
    paths += [
        ROOT / "scripts" / name
        for name in (
            "benchmark_decode.py",
            "capture_dense_selections.py",
            "provenance.py",
        )
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def verifier_signature():
    return [
        digest(__file__),
        digest(ROOT / "scripts/replay_global_cache.py"),
        digest(ROOT / "scripts/collect_four_stage_profile.py"),
    ]


def prepare(output, balanced=False, smoke=False):
    from opkv_reproduction.budget import kv_capacity

    if output.exists():
        raise ValueError(
            "choose a fresh output directory; prepared plans are immutable"
        )
    config = read(ROOT / "configs/report.json")
    base = config["environment"].copy()
    for key in config["path_settings"]:
        base[key] = str((ROOT / base[key]).resolve())
    base["PYTHONPATH"] = str(ROOT / "src")
    for key in ("OPKV_REFERENCE_TRACE", "OPKV_ARTIFACT_DIR"):
        base.pop(key, None)
    base.update(OPKV_OUTPUT_TOKENS="128", OPKV_TIMING_WARMUP_STEPS="28")
    manifest_path = Path(base["OPKV_PROMPT_MANIFEST"])
    manifest = read(manifest_path)
    requests = manifest["requests"]
    if len(requests) != 50 or len({r["token_sha256"] for r in requests}) != 50:
        raise ValueError("expected exactly 50 unique frozen prompts")
    calibration = read(base["OPKV_CALIBRATION_MANIFEST"])["requests"][-1]
    if any(r["token_sha256"] == calibration["token_sha256"] for r in requests):
        raise ValueError("evaluation/calibration overlap")
    assets = {
        str(Path(base[k])): digest(base[k])
        for k in (
            "OPKV_HOST_PACK_LIBRARY",
            "OPKV_NATIVE_MASK_LIBRARY",
            "OPKV_NATIVE_POOL_LIBRARY",
            "OPKV_CALIBRATION_MANIFEST",
        )
    }
    assets[str(manifest_path)] = digest(manifest_path)
    for relative in ("configs/sources.json", "pyproject.toml", "uv.lock"):
        path = ROOT / relative
        assets[str(path)] = digest(path)
    output.mkdir(parents=True)
    jobs, coverage, group_specs = [], {}, {}
    for batch in (8, 10, 2, 4, 6):
        groups = cohorts(50, batch, balanced)
        counts = Counter(i for group in groups for i in group)
        coverage[batch] = dict(
            groups=len(groups),
            unique_prompts=len(counts),
            total_prompt_slots=sum(counts.values()),
            appearances=dict(sorted(counts.items())),
        )
        group_specs[batch] = []
        for index, group in enumerate(groups):
            label = f"b{batch}-c{index:02d}"
            path = output / "manifests" / f"{label}.json"
            sample = dict(manifest, requests=[requests[i] for i in group])
            write(path, sample)
            assets[str(path)] = digest(path)
            env = dict(base)
            env.update(
                OPKV_BATCH_SIZE=str(batch),
                OPKV_PROMPT_MANIFEST=str(path),
                OPKV_NATIVE_BLOCKS=str(2 * batch + 2),
                OPKV_GLOBAL_CPU_PAGES=str(batch * 30 * 128),
                OPKV_REPEATS="2",
                OPKV_COALESCE="1",
                OPKV_COMPARE_ABLATIONS="0",
                OPKV_PROFILE="0",
                OPKV_VERIFY_WARMUP="1",
                OPKV_BLOCK_SIZE="16",
                OPKV_RETRIEVAL_THRESHOLD="0.6",
                OPKV_KV_FRACTION="0.25",
            )
            common = dict(
                cohort=label,
                indices=group,
                unseen_in_primary_campaign=all(i >= 10 for i in group),
                environment=env,
            )
            capture = f"capture-{label}"
            scale = f"main-{label}"
            jobs.append(
                dict(
                    common,
                    id=capture,
                    family="capture",
                    dependencies=[],
                    estimate_seconds=100,
                    kind="capture",
                )
            )
            estimate = 300
            jobs.append(
                dict(
                    common,
                    id=scale,
                    family="main",
                    dependencies=[capture],
                    capture=capture,
                    estimate_seconds=estimate + 35,
                    kind="benchmark",
                )
            )
            group_specs[batch].append((common, capture, scale))
    for common, capture, scale in group_specs[8]:
        jobs.append(
            dict(
                common,
                id="ablation-" + common["cohort"],
                family="ablation",
                dependencies=[capture],
                capture=capture,
                environment=dict(
                    common["environment"], OPKV_COMPARE_ABLATIONS="1", OPKV_COALESCE="0"
                ),
                estimate_seconds=950,
                kind="benchmark",
            )
        )
    for batch in (8, 10, 2, 4, 6):
        for common, capture, scale in group_specs[batch]:
            estimate = 300
            jobs.append(
                dict(
                    common,
                    id="profile-" + common["cohort"],
                    family="profiles",
                    dependencies=[scale],
                    capture=capture,
                    environment=dict(
                        common["environment"],
                        OPKV_REPEATS="1",
                        OPKV_PROFILE="host",
                        OPKV_PROFILE_DETAIL="1",
                        OPKV_VERIFY_WARMUP="0",
                    ),
                    estimate_seconds=estimate + 35,
                    kind="benchmark",
                )
            )
    sensitivity = [
        ("page8", 8, 0.6, 0.25),
        ("page32", 32, 0.6, 0.25),
        ("rho50", 16, 0.5, 0.25),
        ("rho70", 16, 0.7, 0.25),
        ("rho80", 16, 0.8, 0.25),
        ("budget15", 16, 0.6, 0.15),
        ("budget20", 16, 0.6, 0.20),
    ]
    for common, capture, scale in group_specs[8]:
        for label, block, rho, budget in sensitivity:
            env = dict(
                common["environment"],
                OPKV_BLOCK_SIZE=str(block),
                OPKV_RETRIEVAL_THRESHOLD=str(rho),
                OPKV_KV_FRACTION=str(budget),
                OPKV_GLOBAL_CPU_PAGES=str(8 * 30 * ceil(2048 / block)),
            )
            kv_capacity(
                batch_size=8,
                prompt_tokens=1920,
                max_context=2048,
                layers=32,
                heads=32,
                head_dim=128,
                native_blocks=18,
                block_size=block,
                fraction=budget,
                concurrent_recall_tokens=409,
            )
            jobs.append(
                dict(
                    common,
                    id=f"sensitivity-{label}-" + common["cohort"],
                    family="sensitivity",
                    dependencies=[scale],
                    capture=capture,
                    environment=env,
                    estimate_seconds=360,
                    kind="benchmark",
                )
            )
    try:
        kv_capacity(
            batch_size=8,
            prompt_tokens=1920,
            max_context=2048,
            layers=32,
            heads=32,
            head_dim=128,
            native_blocks=18,
            fraction=0.10,
            concurrent_recall_tokens=409,
        )
    except ValueError as exc:
        infeasible = str(exc)
    else:
        raise ValueError(
            "10% feasibility changed; review rather than silently omitting it"
        )
    if smoke:
        # Exercise every branch on a new B8 cohort, including all sensitivity
        # settings. This is a runner gate, never a performance result.
        jobs = [j for j in jobs if j["cohort"] == "b8-c00"]
        for job in jobs:
            job["environment"] = dict(
                job["environment"],
                OPKV_OUTPUT_TOKENS="8",
                OPKV_TIMING_WARMUP_STEPS="2",
                OPKV_REPEATS="1",
            )
            job["estimate_seconds"] = 100
        coverage = {8: dict(groups=1, unique_prompts=8, total_prompt_slots=8)}
    plan = dict(
        schema_version=1,
        created=time.time(),
        source_hashes=source_hashes(),
        asset_hashes=assets,
        jobs=jobs,
        coverage=coverage,
        scope="Fixed-trace systems robustness study, not free-running sparse quality. All GPU cases use 128 outputs. Main/ablation/profile/sensitivity cover all 50 unique prompts. Layer-hit statistics come from verified main replays. No synthetic priming, favourable extra-budget, LRU or Python-manager controls in this series.",
        coverage_policy="balanced cyclic exposures"
        if balanced
        else "minimal covering batches; final batch wraps to the beginning without within-batch duplicates; per-prompt appearances and every cohort are reported; no prompt-level IID confidence claim",
        development_indices=list(range(10)),
        skipped=[dict(case="budget10", reason=infeasible)],
        sensitivity_reference="Reuse the identical full-length B8 main case per cohort.",
        estimate_hours=sum(j["estimate_seconds"] for j in jobs) / 3600,
        smoke=smoke,
    )
    if smoke:
        plan["scope"] = (
            "Runner smoke only: one B8 cohort, eight outputs; not campaign results."
        )
    write(output / "plan.json", plan)
    write(
        output / "state.json",
        dict(state="prepared", plan_sha256=digest(output / "plan.json")),
    )
    return plan


def selected_jobs(plan, families):
    wanted = {j["id"] for j in plan["jobs"] if j["family"] in families}
    by_id = {j["id"]: j for j in plan["jobs"]}
    pending = list(wanted)
    while pending:
        for dep in by_id[pending.pop()]["dependencies"]:
            if dep not in wanted:
                wanted.add(dep)
                pending.append(dep)
    return [j for j in plan["jobs"] if j["id"] in wanted]


def check_frozen(plan):
    if source_hashes() != plan["source_hashes"]:
        raise ValueError(
            "implementation changed after preparation; prepare a new campaign"
        )
    for path, expected in plan["asset_hashes"].items():
        if digest(path) != expected:
            raise ValueError(f"frozen asset changed: {path}")


def reusable(state):
    if state.get("state") != "passed":
        return False
    if not state.get("artifact_hashes"):
        raise ValueError("passed result has no artifact hashes")
    for path, expected in state["artifact_hashes"].items():
        if digest(path) != expected:
            raise ValueError(f"completed artifact changed: {path}")
    return True


def verify(plan, job_id, folder):
    from replay_global_cache import replay

    job = next(j for j in plan["jobs"] if j["id"] == job_id)
    env = job["environment"]
    batch = int(env["OPKV_BATCH_SIZE"])
    outputs = int(env["OPKV_OUTPUT_TOKENS"])
    steps = outputs - 1
    warmup_steps = int(env["OPKV_TIMING_WARMUP_STEPS"])
    if job["kind"] == "capture":
        trace_path = folder / "selection-trace.json.gz"
    else:
        trace_path = Path(
            read(folder / "launch.json")["environment"]["OPKV_REFERENCE_TRACE"]
        )
    with gzip.open(trace_path, "rt") as handle:
        trace = json.load(handle)
    expected_hashes = [
        r["token_sha256"] for r in read(env["OPKV_PROMPT_MANIFEST"])["requests"]
    ]
    if trace["request_hashes"] != expected_hashes or trace["output_tokens"] != outputs:
        raise ValueError("capture cohort/output mismatch")
    if len(trace["trace"]) != batch * 30 * steps:
        raise ValueError("incomplete selection trace")
    tokens = trace["reference_token_ids"]
    if (
        len(tokens) != batch
        or any(len(row) != outputs for row in tokens)
        or hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
        != trace["reference_output_sha256"]
    ):
        raise ValueError("reference token trajectory mismatch")
    if (
        hashlib.sha256(
            json.dumps(trace["trace"], separators=(",", ":")).encode()
        ).hexdigest()
        != trace["selection_trace_sha256"]
    ):
        raise ValueError("selection trace digest mismatch")
    if job["kind"] == "capture":
        write(
            folder / "verified.json",
            dict(
                capture=str(trace_path),
                frames=len(trace["trace"]),
                request_hashes=expected_hashes,
            ),
        )
        return
    benchmark = read(folder / "benchmark.json")
    expected_config = dict(
        batch_size=batch,
        output_tokens=outputs,
        block_size=int(env["OPKV_BLOCK_SIZE"]),
        threshold_ratio=float(env["OPKV_RETRIEVAL_THRESHOLD"]),
        native_blocks=int(env["OPKV_NATIVE_BLOCKS"]),
        global_cpu_pages=int(env["OPKV_GLOBAL_CPU_PAGES"]),
        repeats=int(env["OPKV_REPEATS"]),
        aggregation=env["OPKV_AGGREGATION"],
        count_policy=env["OPKV_COUNT_POLICY"],
        eviction_policy="global_fifo",
        keep_full_layers=0,
        native_pool=True,
        request_hashes=expected_hashes,
    )
    if any(benchmark.get(k) != value for k, value in expected_config.items()):
        raise ValueError("benchmark configuration mismatch")
    if any(
        v["coalesce"] != (env["OPKV_COALESCE"] == "1") for v in benchmark["variants"]
    ):
        raise ValueError("coalescing configuration mismatch")
    capacity = benchmark["capacity"]
    if (
        capacity["budget_bytes"]
        != int(capacity["original_bytes"] * float(env["OPKV_KV_FRACTION"]))
        or benchmark["persistent_kv_bound_bytes"] > capacity["budget_bytes"]
    ):
        raise ValueError("KV budget mismatch")
    rows = [
        json.loads(line) for line in (folder / "runs.jsonl").read_text().splitlines()
    ]
    if rows != benchmark["runs"]:
        raise ValueError("benchmark/JSONL results disagree")
    warm = read(folder / "warmup.json")
    variants = {r["variant"] for r in rows}
    expected_variants = (
        {"cpu", "opkv-selective", "ordered-only", "opkv-cpu-only", "opkv-full-prefetch"}
        if env["OPKV_COMPARE_ABLATIONS"] == "1"
        else {"cpu", "opkv"}
    )
    if (
        variants != expected_variants
        or {w["variant"] for w in warm} != variants
        or len(warm) != len(variants)
    ):
        raise ValueError("missing or unexpected variants")
    if any(
        bool(w["stats"]["attention_verified"]) != (env["OPKV_VERIFY_WARMUP"] == "1")
        for w in warm
    ):
        raise ValueError("warmup verification mismatch")
    plans, results, metrics = {}, {}, {}
    hit_samples = {}
    position = 0

    def observe(index, selected, history, owner, resident, plan):
        nonlocal position
        step = position // (batch * 30)
        position += 1
        if step >= warmup_steps:
            key = (step, owner[1])
            sample = hit_samples.setdefault(key, dict(gpu_hits=0, recalled_pages=0))
            sample["gpu_hits"] += sum(p.tier == "gpu" for p in plan.reused_pages)
            sample["recalled_pages"] += len(plan.reused_pages) + len(
                plan.aggregated_tokens
            )

    for row in rows:
        variant = row["variant"]
        if (
            row["timing_warmup_steps"] != warmup_steps
            or not isfinite(row["decode_seconds"])
            or row["decode_seconds"] <= 0
        ):
            raise ValueError("invalid timing window")
        key = (
            row["hot_reuse"] is not False,
            row["aggregate"] is not False,
            variant == "opkv-full-prefetch",
        )
        if key not in plans:
            plans[key] = replay(
                trace["trace"],
                batch=batch,
                hot_pages=capacity["hot_pages"],
                page_bytes=capacity["page_bytes"],
                threshold=float(env["OPKV_RETRIEVAL_THRESHOLD"]),
                block_size=int(env["OPKV_BLOCK_SIZE"]),
                global_cpu_pages=int(env["OPKV_GLOBAL_CPU_PAGES"]) if key[1] else None,
                ordered_reuse=True,
                separate_current=True,
                keep_full_layers=0,
                eviction_policy="global_fifo",
                warmup_decode_steps=warmup_steps,
                hot_reuse=key[0],
                aggregate=key[1],
                full_prefetch=key[2],
                verify_plan=observe if job["family"] == "main" else None,
            )
        prediction = plans[key]
        if (
            row["selection_trace_sha256"] != trace["selection_trace_sha256"]
            or row["decoded_tokens"] != batch * steps
            or row["output_sha256"] != trace["reference_output_sha256"]
        ):
            raise ValueError("timing trajectory mismatch")
        if row["correctness_verification"] or bool(row["profiled"]) != (
            env["OPKV_PROFILE"] != "0"
        ):
            raise ValueError("timing instrumentation mismatch")
        if row["backend"] == "cpu":
            assert (
                row["stats"]["h2d_recall_bytes"] == prediction["cpu_total_kv_h2d_bytes"]
            )
        else:
            assert row["stats"]["op_pool"] == prediction["stats"]
            assert row["stats"]["ordered_recall"] == prediction["ordered_recall"]
            if "cpu_op_partition" in row["stats"]:
                assert (
                    row["stats"]["cpu_op_partition"] == prediction["cpu_op_partition"]
                )
            if key[2]:
                assert (
                    row["stats"]["full_prefetch_sources"]
                    == prediction["full_prefetch_sources"]
                )
        results[variant] = prediction
    for variant in sorted(variants):
        samples = [r for r in rows if r["variant"] == variant]
        if sorted(r["repeat"] for r in samples) != list(
            range(int(env["OPKV_REPEATS"]))
        ):
            raise ValueError("missing or duplicate timing repeats")
        metrics[variant] = dict(
            pooled_tps=sum(r["decoded_tokens"] for r in samples)
            / sum(r["decode_seconds"] for r in samples),
            repeat_tps=[r["decode_tokens_per_second"] for r in samples],
            decoded_tokens=sum(r["decoded_tokens"] for r in samples),
            decode_seconds=sum(r["decode_seconds"] for r in samples),
        )
    write(folder / "physical-replay.json", results)
    if job["family"] == "main":
        window = results["opkv"]["window_stats"]
        for key in ("gpu_hits", "recalled_pages"):
            assert sum(s[key] for s in hit_samples.values()) == window[key]
        assert len(hit_samples) == (steps - warmup_steps) * 30
        write(
            folder / "layer-hit-samples.json",
            dict(
                scope=f"Sparse layers 2-31, {steps - warmup_steps} decode steps following {warmup_steps} warmup steps; dense layers 0/1 are outside the page-pool denominator.",
                samples=[
                    dict(step=step, layer=layer, **value)
                    for (step, layer), value in sorted(hit_samples.items())
                ],
            ),
        )
    if job["family"] == "profiles":
        for variant in variants:
            profile = read(folder / f"profile-stages-{variant}.json")
            assert profile["active_decode_steps"] == steps
            assert profile["recall_worker_host_stages"]
    if job.get("four_stage"):
        from collect_four_stage_profile import collect, compress_traces

        original_rows = read(job["matched_main_benchmark"])["runs"]
        for row in rows:
            original_row = next(
                r for r in original_rows if r["variant"] == row["variant"]
            )
            keys = (
                ("h2d_recall_bytes",)
                if row["backend"] == "cpu"
                else ("op_pool", "ordered_recall", "cpu_op_partition")
            )
            for key in keys:
                assert row["stats"][key] == original_row["stats"][key], key
        collect(folder)
        compress_traces(folder)
    write(
        folder / "verified.json",
        dict(
            family=job["family"],
            cohort=job["cohort"],
            indices=job["indices"],
            unseen_in_primary_campaign=job["unseen_in_primary_campaign"],
            profiled=env["OPKV_PROFILE"] != "0",
            metrics=metrics,
            opkv_over_cpu=metrics[
                "opkv-selective" if "opkv-selective" in metrics else "opkv"
            ]["pooled_tps"]
            / metrics["cpu"]["pooled_tps"],
            capacity=capacity,
            trace_sha256=trace["selection_trace_sha256"],
        ),
    )


def process_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except FileNotFoundError:
        return None


def child(command, env, log, status_path, status, timeout):
    started = time.monotonic()
    with log.open("w") as stream:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            status.update(
                pid=process.pid,
                pid_start=process_identity(process.pid),
                command=command,
            )
            write(status_path, status)
            while process.poll() is None:
                if time.monotonic() - started > timeout:
                    raise TimeoutError(f"child exceeded {timeout} seconds")
                status.update(
                    heartbeat=time.time(),
                    phase_elapsed_seconds=time.monotonic() - started,
                )
                write(status_path, status)
                time.sleep(5)
            if process.returncode:
                raise RuntimeError(f"child exited {process.returncode}; see {log}")
        finally:
            # A failed leader can leave descendants alive. Own the entire group,
            # including after leader exit; never carry GPU children into retry.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                status.pop("pid", None)
                status.pop("pid_start", None)
                write(status_path, status)


def artifact_hashes(folder):
    return {
        str(f): digest(f)
        for f in folder.rglob("*")
        if f.is_file() and f.suffix in (".json", ".jsonl", ".gz")
    }


def gpu_checkpoint_valid(state):
    hashes = state.get("gpu_artifact_hashes")
    return bool(hashes) and all(
        Path(path).is_file() and digest(path) == expected
        for path, expected in hashes.items()
    )


def summary(output, plan):
    completed = []
    for job in plan["jobs"]:
        path = output / "jobs" / job["id"] / "state.json"
        if path.exists():
            state = read(path)
            if state.get("state") == "passed" and job["kind"] != "capture":
                completed.append(
                    dict(
                        job=job["id"],
                        **read(Path(state["artifact_dir"]) / "verified.json"),
                    )
                )
    write(
        output / "summary.json",
        dict(
            scope=plan["scope"],
            coverage_policy=plan["coverage_policy"],
            planned_coverage=plan["coverage"],
            completed_cases=completed,
            skipped=plan["skipped"],
            note="Inspect every cohort and timing range; do not treat reused prompts, nested batches or timed repeats as independent prompt samples.",
        ),
    )


def run(output, families, hours):
    plan = read(output / "plan.json")
    initial = read(output / "state.json")
    if digest(output / "plan.json") != initial["plan_sha256"]:
        raise ValueError("prepared plan changed")
    check_frozen(plan)
    jobs = selected_jobs(plan, families)
    deadline = time.monotonic() + hours * 3600 if hours is not None else float("inf")
    with (
        (output / "run.lock").open("w") as lock,
        GPU_LOCK.open("w") as gpu_lock,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(
            state="running",
            started=time.time(),
            plan_sha256=initial["plan_sha256"],
            families=families,
        )
        write(output / "state.json", state)
        try:
            for job in jobs:
                path = output / "jobs" / job["id"] / "state.json"
                previous = read(path) if path.exists() else {}
                if (
                    reusable(previous)
                    and previous.get("verifier_signature") == verifier_signature()
                ):
                    continue
                identity = (
                    process_identity(previous["pid"]) if previous.get("pid") else None
                )
                if (
                    identity is not None
                    and previous.get("pid_start", identity) == identity
                ):
                    raise RuntimeError(
                        "previous attempt process may still be alive; inspect it before resuming"
                    )
                if time.monotonic() + 1.25 * job["estimate_seconds"] > deadline:
                    state.update(
                        state="deadline_reached", current=None, next_job=job["id"]
                    )
                    break
                for dependency in job["dependencies"]:
                    assert reusable(read(output / "jobs" / dependency / "state.json"))
                gpu_done = gpu_checkpoint_valid(previous)
                if gpu_done:
                    status = dict(previous, state="running", phase="verification")
                    folder = Path(status["artifact_dir"])
                else:
                    active = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-compute-apps=pid",
                            "--format=csv,noheader",
                        ],
                        text=True,
                    ).strip()
                    if active:
                        raise RuntimeError(
                            f"GPU already has active processes: {active}"
                        )
                    attempts = [
                        int(p.name.split("-")[1])
                        for p in path.parent.glob("attempt-*")
                        if p.name.split("-")[1].isdigit()
                    ]
                    attempt = max([int(previous.get("attempt", 0)), *attempts]) + 1
                    folder = path.parent / f"attempt-{attempt:03d}"
                    folder.mkdir(parents=True, exist_ok=False)
                    status = dict(
                        state="running",
                        phase="gpu",
                        attempt=attempt,
                        started=time.time(),
                        artifact_dir=str(folder),
                    )
                write(path, status)
                env = {k: v for k, v in os.environ.items() if not k.startswith("OPKV_")}
                env.pop("PYTHONOPTIMIZE", None)
                env.update(job["environment"], OPKV_ARTIFACT_DIR=str(folder))
                if job["kind"] == "benchmark":
                    capture_state = read(
                        output / "jobs" / job["capture"] / "state.json"
                    )
                    env["OPKV_REFERENCE_TRACE"] = str(
                        Path(capture_state["artifact_dir"]) / "selection-trace.json.gz"
                    )
                if not gpu_done:
                    write(
                        folder / "launch.json",
                        dict(environment=env_filter(env), job=job["id"]),
                    )
                state.update(current=job["id"])
                write(output / "state.json", state)
                print("START", job["id"], flush=True)
                try:
                    script = (
                        "capture_dense_selections.py"
                        if job["kind"] == "capture"
                        else "benchmark_decode.py"
                    )
                    timeout = max(900, job["estimate_seconds"] * 3)
                    if not gpu_done:
                        child(
                            [
                                "taskset",
                                "-c",
                                CPU_AFFINITY,
                                GPU_PYTHON,
                                str(ROOT / "scripts" / script),
                            ],
                            env,
                            folder / "gpu.log",
                            path,
                            status,
                            timeout,
                        )
                        status.update(
                            gpu_artifact_hashes=artifact_hashes(folder),
                            gpu_finished=time.time(),
                        )
                        write(path, status)
                    status.update(
                        phase="verification",
                        verification_attempt=status.get("verification_attempt", 0) + 1,
                    )
                    child(
                        [
                            "taskset",
                            "-c",
                            VERIFY_AFFINITY,
                            ANALYSIS_PYTHON,
                            str(Path(__file__).resolve()),
                            "verify",
                            "--output",
                            str(output),
                            "--job",
                            job["id"],
                            "--folder",
                            str(folder),
                        ],
                        env,
                        folder
                        / f"verification-{status['verification_attempt']:03d}.log",
                        path,
                        status,
                        1800,
                    )
                    status.update(
                        state="passed",
                        phase="complete",
                        finished=time.time(),
                        artifact_hashes=artifact_hashes(folder),
                        verifier_signature=verifier_signature(),
                    )
                    if job.get("four_stage"):
                        # The verifier losslessly compresses raw traces. Keep
                        # resumable checkpoints keyed to their retained form.
                        status["gpu_artifact_hashes"] = artifact_hashes(folder)
                    status.pop("error", None)
                    write(path, status)
                except BaseException as exc:
                    status.update(state="failed", error=repr(exc), finished=time.time())
                    write(folder / f"failure-{time.time_ns()}.json", status)
                    write(path, status)
                    raise
                summary(output, plan)
                print("PASS", job["id"], flush=True)
            else:
                state.update(state="passed", current=None)
        except BaseException as exc:
            state.update(state="failed", error=repr(exc))
            raise
        finally:
            state.update(updated=time.time())
            write(output / "state.json", state)
            summary(output, plan)


def env_filter(env):
    return {
        k: v
        for k, v in env.items()
        if k.startswith(("OPKV_", "VLLM_", "OMP_"))
        or k in ("PYTHONPATH", "HF_HOME", "HF_HUB_OFFLINE")
    }


def run_with_recovery(output, families, hours, retries=0):
    """Use the requested retry count within a shared deadline."""
    deadline = time.monotonic() + hours * 3600 if hours is not None else None
    for attempt in range(retries + 1):
        remaining = max(0, (deadline - time.monotonic()) / 3600) if deadline else None
        try:
            return run(output, families, remaining)
        except (RuntimeError, TimeoutError) as exc:
            if attempt == retries:
                raise
            print(f"RECOVERY {attempt + 1}/{retries}: {exc}", flush=True)


def main():
    if sys.flags.optimize:
        raise RuntimeError("verification requires Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "status", "verify"])
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/l40-overnight-50"
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="prepare equally frequent prompt appearances; substantially longer",
    )
    parser.add_argument(
        "--families", nargs="+", choices=FAMILIES, default=list(FAMILIES)
    )
    parser.add_argument("--max-hours", type=float)
    parser.add_argument(
        "--retries",
        type=int,
        default=0,
        help="finite recovery retries; completed GPU work is retained",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="prepare a separate eight-output runner gate",
    )
    parser.add_argument("--job")
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.max_hours is not None and args.max_hours <= 0:
        parser.error("--max-hours must be positive")
    if args.retries < 0:
        parser.error("--retries must be nonnegative")
    if args.action == "prepare":
        plan = prepare(output, args.balanced, args.smoke)
        print(
            json.dumps(
                dict(
                    state="prepared",
                    jobs=len(plan["jobs"]),
                    estimate_hours=plan["estimate_hours"],
                    coverage=plan["coverage"],
                ),
                indent=2,
            )
        )
    elif args.action == "run":

        def terminate(signum, frame):
            raise KeyboardInterrupt("termination requested")

        signal.signal(signal.SIGTERM, terminate)
        run_with_recovery(output, args.families, args.max_hours, args.retries)
    elif args.action == "verify":
        verify(read(output / "plan.json"), args.job, args.folder)
    else:
        state = read(output / "state.json")
        print(json.dumps(state, indent=2))
        if state.get("current"):
            print(
                json.dumps(
                    read(output / "jobs" / state["current"] / "state.json"), indent=2
                )
            )


if __name__ == "__main__":
    main()
