"""Map one paired Kineto capture to four nonadditive recall components."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from replay_global_cache import replay
from opkv_reproduction.overlap import device_overlap
from opkv_reproduction.trace_stages import summarize_trace_stages


def read(path):
    return json.loads(path.read_text())


def collect(folder):
    env = (
        read(folder / "environment.json")
        if (folder / "environment.json").exists()
        else read(folder / "launch.json")["environment"]
    )
    benchmark = read(folder / "benchmark.json")
    capacity = benchmark["capacity"]
    batch = int(env["OPKV_BATCH_SIZE"])
    outputs = int(env["OPKV_OUTPUT_TOKENS"])
    reports = {
        arm: read(folder / f"profile-stages-{arm}.json") for arm in ["cpu", "opkv"]
    }
    active = reports["cpu"]["active_decode_steps"]
    excluded = reports["cpu"]["excluded_decode_steps"]
    assert active + excluded == outputs - 1
    assert all(
        x["active_decode_steps"] == active and x["excluded_decode_steps"] == excluded
        for x in reports.values()
    )
    with gzip.open(env["OPKV_REFERENCE_TRACE"], "rt") as stream:
        trajectory = json.load(stream)
    assert trajectory["output_tokens"] == outputs
    assert len(trajectory["trace"]) == batch * 30 * (outputs - 1)
    prediction = replay(
        trajectory["trace"],
        batch=batch,
        hot_pages=capacity["hot_pages"],
        page_bytes=capacity["page_bytes"],
        threshold=float(env.get("OPKV_RETRIEVAL_THRESHOLD", ".6")),
        block_size=int(env.get("OPKV_BLOCK_SIZE", "16")),
        global_cpu_pages=int(env["OPKV_GLOBAL_CPU_PAGES"]),
        ordered_reuse=True,
        separate_current=True,
        keep_full_layers=0,
        eviction_policy="global_fifo",
        warmup_decode_steps=excluded,
    )
    result = dict(
        scope=f"B{batch}, {outputs} total outputs; one paired instrumented capture, {active} active decode steps after {excluded} excluded. Mixed host/GPU service, nonadditive; not clean throughput.",
        batch=batch,
        outputs=outputs,
        active_steps=active,
        excluded_steps=excluded,
        request_hashes=trajectory["request_hashes"],
        capacity=capacity,
        arms={},
    )
    timed = [
        json.loads(line) for line in (folder / "runs.jsonl").read_text().splitlines()
    ]
    for arm, report in reports.items():
        run = next(row for row in timed if row["variant"] == arm)
        assert run["profiled"] and not run["correctness_verification"]
        assert run["output_sha256"] == trajectory["reference_output_sha256"]
        assert run["selection_trace_sha256"] == trajectory["selection_trace_sha256"]
        trace_path = Path(report["trace_path"])
        if trace_path.exists():
            raw = trace_path.read_bytes()
        else:
            with gzip.open(str(trace_path) + ".gz", "rb") as stream:
                raw = stream.read()
        assert hashlib.sha256(raw).hexdigest() == report["trace_sha256"]
        events = json.loads(raw)["traceEvents"]
        plane = capacity["page_bytes"] // 2
        runtime = {
            event["args"]["correlation"]: event
            for event in events
            if event.get("cat") in ("cuda_runtime", "cuda_driver")
            and "correlation" in event.get("args", {})
        }
        main = {
            (event["pid"], event["tid"])
            for event in events
            if event.get("cat") == "user_annotation"
            and event["name"] == "opkv.ffn_projection"
        }
        assert len(main) == 1
        worker = []
        for event in events:
            if (
                event.get("ph") != "X"
                or event.get("cat") != "gpu_memcpy"
                or not event["name"].startswith("Memcpy HtoD")
            ):
                continue
            args = event["args"]
            if args["bytes"] < plane or args["bytes"] % plane:
                continue
            launch = runtime[args["correlation"]]
            if (launch["pid"], launch["tid"]) not in main:
                worker.append((event["ts"], args["bytes"]))
        overlap = device_overlap(
            events, plane, worker_plane_sizes=[size for _, size in sorted(worker)]
        )
        assert overlap["kv_h2d_bytes"] == prediction[f"window_{arm}_total_kv_h2d_bytes"]
        assert (
            overlap["worker_payload_bytes"]
            == overlap["kv_h2d_bytes"] - prediction["window_full_layer_h2d_bytes"]
        )
        stages = report["stages"] or summarize_trace_stages(events)
        host = report["recall_worker_host_stages"]
        selection = stages["opkv.selection_and_sketch"]
        assert selection["calls"] == active * 32, (arm, selection["calls"], active * 32)
        planning = host.get("opkv.native_pool_plan", dict(calls=0, inclusive_ns=0))
        if arm == "opkv":
            assert planning["calls"] == active * batch * 30
        packing = host["opkv.pack_native_call"]
        assert packing["calls"] <= active * batch * 30
        result["arms"][arm] = dict(
            selection_host_ms=selection["cpu_total_ms"],
            selection_correlated_gpu_ms=selection.get("device_total_ms"),
            retrieval_host_ms=planning["inclusive_ns"] / 1e6,
            aggregation_native_packing_host_ms=packing["inclusive_ns"] / 1e6,
            movement_all_kv_h2d_gpu_ms=overlap["h2d_union_us"] / 1000,
            movement_sparse_kv_h2d_gpu_ms=overlap["worker_h2d_union_us"] / 1000,
            stages=stages,
            worker_host=host,
            device_overlap=overlap,
            trace_sha256=report["trace_sha256"],
            profiled_decode_seconds=run["decode_seconds"],
        )
    result["definitions"] = {
        "selection": "Inclusive CPU scope covers speculative selection/sketch maintenance and any blocking inside it. Arm differences are not isolated selection-compute overhead. Optional correlated GPU service is separate and absent for full-window direct Chrome summaries; GPU movement is still measured physically.",
        "retrieval": "Native planner host service includes retrieval, metadata and slot assignment; CPU baseline has no OP page planner. Its zero here is absence of that scope, not zero total CPU retrieval cost. These boundaries do not exactly reproduce the paper's unspecified timers.",
        "aggregation": "Native CPU packing service, including token gathering/layout conversion. Does not include every orchestration operation.",
        "movement": "Union of page-payload H2D device intervals, including dense layers. Sparse-only union also reported. Excludes small metadata and canonical D2H.",
        "timing": "Host intervals and GPU service overlap; four components cannot be stacked as mutually exclusive end-to-end latency.",
        "instrumentation": "Both arms are instrumented. Profiler cost is included in host scopes but not isolated by a matched diagnostics-off repeat; profiled decode rate is not headline throughput.",
    }
    (folder / "four-stage-components.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    for arm, v in result["arms"].items():
        print(
            arm,
            {
                key: round(value, 3) if value is not None else None
                for key, value in v.items()
                if key.endswith("_ms")
            },
        )
    return result


def compress_traces(folder):
    """Keep lossless traces, verifying the compressed content before unlinking."""
    import shutil

    for arm in ("cpu", "opkv"):
        report = read(folder / f"profile-stages-{arm}.json")
        path = Path(report["trace_path"])
        if not path.exists():
            continue
        destination = Path(str(path) + ".gz")
        temporary = Path(str(destination) + ".tmp")
        with (
            path.open("rb") as source,
            gzip.open(temporary, "wb", compresslevel=1) as target,
        ):
            shutil.copyfileobj(source, target, length=1024 * 1024)
        with gzip.open(temporary, "rb") as stream:
            assert (
                hashlib.file_digest(stream, "sha256").hexdigest()
                == report["trace_sha256"]
            )
        temporary.replace(destination)
        path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    collect(parser.parse_args().folder.resolve())


if __name__ == "__main__":
    main()
