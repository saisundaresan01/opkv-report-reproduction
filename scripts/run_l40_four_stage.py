"""Prepare and summarize full-length device profiles."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
import time

import run_l40_overnight as campaign

ROOT = campaign.ROOT
DEFAULT = ROOT / "results/l40-four-stage-50-fast"
PORTABLE = ROOT / "results/l40-four-stage-50.json"


def prepare(output):
    original = ROOT / "results/l40-overnight-50"
    old = campaign.read(original / "plan.json")
    if output.exists():
        raise ValueError("choose a fresh output directory")
    output.mkdir(parents=True)
    jobs = []
    assets = {}
    for template in old["jobs"]:
        if template["family"] != "profiles":
            continue
        cohort = template["cohort"]
        previous_main = campaign.read(
            original / "jobs" / f"main-{cohort}" / "state.json"
        )
        previous_capture = campaign.read(
            original / "jobs" / template["capture"] / "state.json"
        )
        assert campaign.reusable(previous_main)
        assert campaign.reusable(previous_capture)
        warm = campaign.read(Path(previous_main["artifact_dir"]) / "warmup.json")
        assert all(w["stats"]["attention_verified"] for w in warm)
        capture_folder = output / "jobs" / template["capture"] / "imported"
        capture_folder.mkdir(parents=True)
        trace = capture_folder / "selection-trace.json.gz"
        shutil.copyfile(Path(previous_capture["artifact_dir"]) / trace.name, trace)
        with gzip.open(trace, "rt") as stream:
            trajectory = json.load(stream)
        assert trajectory["output_tokens"] == 128
        assert len(trajectory["trace"]) == len(template["indices"]) * 30 * 127
        imported = dict(
            state="passed",
            artifact_dir=str(capture_folder),
            original_capture_state=previous_capture,
            artifact_hashes={str(trace): campaign.digest(trace)},
        )
        campaign.write(capture_folder.parent / "state.json", imported)
        env = dict(template["environment"])
        env.pop("OPKV_PROFILE_SHORT", None)
        env.update(
            OPKV_PROFILE="1",
            OPKV_PROFILE_FULL="1",
            OPKV_PROFILE_DETAIL="1",
            OPKV_NATIVE_POOL_LIBRARY=str(ROOT / "results/native/pool/_opkv_pool.so"),
        )
        for key in (
            "OPKV_PROMPT_MANIFEST",
            "OPKV_CALIBRATION_MANIFEST",
            "OPKV_HOST_PACK_LIBRARY",
            "OPKV_NATIVE_MASK_LIBRARY",
            "OPKV_NATIVE_POOL_LIBRARY",
        ):
            assets[env[key]] = campaign.digest(env[key])
        assets[str(trace)] = campaign.digest(trace)
        main_file = Path(previous_main["artifact_dir"]) / "benchmark.json"
        assets[str(main_file)] = campaign.digest(main_file)
        jobs.append(
            dict(
                template,
                dependencies=[],
                environment=env,
                four_stage=True,
                matched_main_benchmark=str(main_file),
                estimate_seconds=250,
            )
        )
    assert len(jobs) == 59
    # First cover each batch once; then fill the same cohort population.
    jobs.sort(
        key=lambda j: (
            int(j["cohort"].split("-c")[1]) != 0,
            (8, 2, 4, 6, 10).index(int(j["environment"]["OPKV_BATCH_SIZE"])),
            j["cohort"],
        )
    )
    for name in (
        "scripts/run_l40_four_stage.py",
        "scripts/run_l40_overnight.py",
        "scripts/collect_four_stage_profile.py",
        "configs/sources.json",
        "pyproject.toml",
        "uv.lock",
    ):
        path = ROOT / name
        assets[str(path)] = campaign.digest(path)
    plan = dict(
        schema_version=1,
        created=time.time(),
        source_hashes=campaign.source_hashes(),
        asset_hashes=assets,
        jobs=jobs,
        coverage=old["coverage"],
        coverage_policy=old["coverage_policy"],
        skipped=[],
        scope="Both matched arms, B2/4/6/8/10, same frozen50 cohorts,1920 input/128 output,127 profiled decode steps after full separate generation warmups. Forced selected IDs and output histories. One instrumented repeat per arm/cohort; not clean throughput or generation quality. Strict25% ledger, native manager/packing, coalescing on. Direct-attention validation inherited from original cohort main runs; independent physical/window replay repeated here. Host/GPU service times overlap and are nonadditive.",
        estimate_hours=59 * 250 / 3600,
        native_binary_note="Rebuilt native ABI includes optional full-prefetch threshold control, disabled here. Default selective counters must equal the original campaign.",
    )
    campaign.write(output / "plan.json", plan)
    campaign.write(
        output / "state.json",
        dict(state="prepared", plan_sha256=campaign.digest(output / "plan.json")),
    )
    print(json.dumps(dict(jobs=len(jobs), estimate_hours=plan["estimate_hours"])))


def aggregate(output):
    plan = campaign.read(output / "plan.json")
    cases, grouped = [], {}
    for job in plan["jobs"]:
        state_path = output / "jobs" / job["id"] / "state.json"
        if not state_path.exists():
            continue
        state = campaign.read(state_path)
        if state.get("state") != "passed":
            continue
        folder = Path(state["artifact_dir"])
        components = campaign.read(folder / "four-stage-components.json")
        # Check compact receipts on each update; heavy traces are hash-checked
        # when each batch is archived and when the run finishes.
        for name in ("four-stage-components.json", "verified.json"):
            path = folder / name
            assert campaign.digest(path) == state["artifact_hashes"][str(path)]
        cases.append(
            dict(
                job=job["id"],
                indices=job["indices"],
                artifact_dir=str(folder),
                finished=state["finished"],
                components=components,
            )
        )
        grouped.setdefault(components["batch"], []).append(cases[-1])
    means = {}
    for batch, rows in grouped.items():
        arms = {}
        for arm in ("cpu", "opkv"):
            keys = [
                k
                for k, v in rows[0]["components"]["arms"][arm].items()
                if k.endswith("_ms") and v is not None
            ]
            arms[arm] = {
                key: sum(r["components"]["arms"][arm][key] for r in rows) / len(rows)
                for key in keys
            }
        counts = Counter(i for r in rows for i in r["indices"])
        means[batch] = dict(
            completed_cohorts=len(rows),
            planned_cohorts=plan["coverage"][str(batch)]["groups"],
            unique_prompts=len(counts),
            prompt_appearances=dict(sorted(counts.items())),
            mean_per_cohort_ms=arms,
        )
    state = campaign.read(output / "state.json")
    result = dict(
        scope=plan["scope"],
        state=state,
        completed_cases=len(cases),
        planned_cases=len(plan["jobs"]),
        coverage=means,
        cases=cases,
        note="Cohort means are descriptive. Cohorts at different batches are not independent populations; last partial cohorts repeat existing prompts exactly as the primary run. GPU and host clocks cannot be added.",
    )
    campaign.write(PORTABLE, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "aggregate"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    globals()[args.action](args.output.resolve())


if __name__ == "__main__":
    main()
