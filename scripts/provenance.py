"""Small, explicit run provenance; never dump the process environment."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def task_environment():
    names = (
        "OPKV_MODEL",
        "OPKV_PROMPT_MANIFEST",
        "OPKV_HOST_PACK_LIBRARY",
        "OPKV_RETRIEVAL_LIBRARY",
        "OPKV_NATIVE_POOL_LIBRARY",
        "OPKV_TEACHER_MANIFEST",
        "OPKV_BATCH_SIZE",
        "OPKV_REPEATS",
        "OPKV_AGGREGATION",
        "OPKV_COUNT_POLICY",
        "OPKV_KV_FRACTION",
        "OPKV_BLOCK_SIZE",
        "OPKV_RETRIEVAL_THRESHOLD",
        "OPKV_OUTPUT_TOKENS",
        "OPKV_TIMING_WARMUP_STEPS",
        "OPKV_PROFILE",
        "OPKV_PROFILE_PAYLOADS",
        "OPKV_VERIFY",
        "OPKV_VERIFY_WARMUP",
        "OPKV_AUDIT_REPLAY",
        "OPKV_AUDIT_FEEDBACK",
        "OPKV_REFERENCE_TRACE",
        "OPKV_SELECTION_HANDOFF",
        "OPKV_STAGE_SELECTION",
        "OPKV_BATCH_SELECTOR",
        "OPKV_FAST_HOST_INDICES",
        "OPKV_DIRECT_UPLOAD_RUNS",
        "OPKV_COMPARE_SELECTION_HANDOFF",
        "OPKV_FORCE_REFERENCE",
        "OPKV_CPU_PAYLOADS",
        "OPKV_GLOBAL_CPU_PAGES",
        "OPKV_COMPARE_CPU_PARTITION",
        "OPKV_HOT_REUSE",
        "OPKV_EVICTION_POLICY",
        "OPKV_FAIR_SHARE",
        "OPKV_ORDERED_REUSE",
        "OPKV_AGGREGATE",
        "OPKV_COMPARE_AGGREGATION",
        "OPKV_COMPARE_ABLATIONS",
        "OPKV_COMPARE_ATTENTION",
        "OPKV_COMPARE_MASK_KERNEL",
        "OPKV_COMPARE_PREFETCH",
        "OPKV_BATCHED_HISTORY",
        "OPKV_RESIDENT_SKETCH_LAYERS",
        "OPKV_KEEP_FULL_LAYERS",
        "OPKV_RESIDENT_FULL_LAYERS",
        "OPKV_ASYNC_APPEND",
        "OPKV_COMPARE_APPEND",
        "OPKV_COALESCE",
        "OPKV_COMPARE_COALESCE",
        "OPKV_COMPARE_BATCHED_HISTORY",
        "OPKV_FULL_PREFETCH",
        "OPKV_PREFETCH_KEEP_THRESHOLD",
        "OPKV_MASK_KERNEL",
        "OPKV_NATIVE_MASK_LIBRARY",
        "OPKV_COMPARE_SCHEDULE",
        "OPKV_COMPARE_LAUNCH",
        "OPKV_COMPARE_WORKER",
        "OPKV_COMPARE_ACTIVE_PAGE_LEASES",
        "OPKV_ACTIVE_PAGE_LEASES",
        "OPKV_HISTORY_SCHEDULE",
        "OPKV_JOIN_AT_ATTENTION",
        "OPKV_COMPARE_CPU_PAYLOADS",
        "OPKV_COMPARE_HOT_REUSE",
        "OPKV_MOVEMENT",
        "OPKV_PLANNER",
        "OPKV_ORDERED_PASS",
        "OPKV_COMPARE_ORDERED_PASS",
        "OPKV_PACKING",
        "OPKV_NATIVE_BLOCKS",
        "OPKV_NATIVE_TAIL",
        "OPKV_EXACT_SHORT_REUSE",
        "OPKV_WINDOW_SHORT_REFRESH",
        "OPKV_QUALITY_MODE",
        "OPKV_QUALITY_COUNTS",
        "OPKV_MEASURE_MASS",
        "OPKV_CALIBRATION",
        "OPKV_CALIBRATION_MANIFEST",
        "OPKV_SKEW_MODE",
        "OPKV_SHARED_PREFILL_DIMENSIONS",
        "OPKV_PARTIAL_RATIO",
        "OPKV_MAX_NUM_KV",
        "OPKV_DIMENSION_RANK",
        "OPKV_TARGET_LAYER",
        "OPKV_TRACE_STEPS",
    )
    return {name: os.environ[name] for name in names if name in os.environ}


def record_provenance():
    artifact_dir = Path(os.environ["OPKV_ARTIFACT_DIR"])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    files = [Path("environments/vllm072/uv.lock"), Path("uv.lock")]
    for root in ("src", "scripts", "configs"):
        files.extend(
            p
            for p in Path(root).rglob("*")
            if p.is_file()
            and p.suffix
            in (".py", ".sbatch", ".json", ".toml", ".patch", ".cu", ".cpp")
        )
    snapshot = Path(".run-source.json")
    source = (
        json.loads(snapshot.read_text())
        if snapshot.exists()
        else {
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "git_status": subprocess.check_output(
                ["git", "status", "--porcelain"], text=True
            ).splitlines(),
        }
    )
    for name, expected in source.get("workload_sha256", {}).items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"workload changed after submission: {name}")
    report = {
        "command": sys.argv,
        "python": platform.python_version(),
        "hostname": platform.node(),
        "job_id": os.getenv("SLURM_JOB_ID"),
        **source,
        "task_environment": task_environment(),
        "file_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)
        },
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "vllm", "numpy", "xformers")
        },
    }
    if "OPKV_REFERENCE_TRACE" in os.environ:
        name = os.environ["OPKV_REFERENCE_TRACE"]
        report.setdefault("workload_sha256", {})[name] = hashlib.sha256(
            Path(name).read_bytes()
        ).hexdigest()
    if "OPKV_RETRIEVAL_LIBRARY" in os.environ:
        lib = Path(os.environ["OPKV_RETRIEVAL_LIBRARY"])
        build = json.loads(lib.with_suffix(".json").read_text())
        assert build["binary_sha256"] == hashlib.sha256(lib.read_bytes()).hexdigest()
        assert (
            report["file_sha256"]["src/opkv_reproduction/native/retrieval.cpp"]
            == build["source_sha256"]
        )
        assert build["checked_cases"] == 288
        if build.get("b8_compared") != 30480:
            trace = Path(os.environ["OPKV_REFERENCE_TRACE"])
            assert (
                hashlib.sha256(trace.read_bytes()).hexdigest()
                == build["local_trace_sha256"]
            )
            assert build["local_compared"] > 0
            assert int(os.environ["OPKV_BATCH_SIZE"]) == build["local_batch"]
            assert int(os.getenv("OPKV_BLOCK_SIZE", "16")) == build["local_block_size"]
            assert (
                float(os.getenv("OPKV_RETRIEVAL_THRESHOLD", ".6"))
                == build["local_threshold"]
            )
            assert (
                os.getenv("OPKV_EVICTION_POLICY", "global_fifo")
                == build["local_eviction_policy"]
            )
        report["retrieval_build"] = build
    if "OPKV_NATIVE_POOL_LIBRARY" in os.environ:
        library = Path(os.environ["OPKV_NATIVE_POOL_LIBRARY"])
        build = json.loads(library.with_suffix(".json").read_text())
        assert (
            build["binary_sha256"] == hashlib.sha256(library.read_bytes()).hexdigest()
        )
        assert build["source_sha256"] == report["file_sha256"][build["source"]]
        report["native_pool_build"] = build
    if "OPKV_HOST_PACK_LIBRARY" in os.environ:
        lib = Path(os.environ["OPKV_HOST_PACK_LIBRARY"])
        build = json.loads(lib.with_suffix(".json").read_text())
        assert build["binary_sha256"] == hashlib.sha256(lib.read_bytes()).hexdigest()
        assert report["file_sha256"][build["source"]] == build["source_sha256"]
        report["host_pack_build"] = build
    if "OPKV_NATIVE_MASK_LIBRARY" in os.environ:
        library = Path(os.environ["OPKV_NATIVE_MASK_LIBRARY"])
        report["native_mask_build"] = json.loads(
            library.with_suffix(".json").read_text()
        )
        if (
            hashlib.sha256(library.read_bytes()).hexdigest()
            != report["native_mask_build"]["library_sha256"]
        ):
            raise RuntimeError("native mask library differs from its build receipt")
    dest = artifact_dir / f"provenance-{Path(sys.argv[0]).stem}.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
