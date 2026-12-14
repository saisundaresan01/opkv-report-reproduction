"""Recompute the report tables from the saved per-cohort evidence."""

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"


def main():
    archive = EVIDENCE / "l40-overnight-portable-evidence.json.gz"
    receipt = json.loads(archive.with_suffix("").read_text())
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt["sha256"]
    data = json.loads(gzip.decompress(archive.read_bytes()))
    jobs = data["jobs"]
    assert len(jobs) == 233 and all(
        j["state"]["state"] == "passed" for j in jobs.values()
    )

    def read(job, name):
        return json.loads(jobs[job]["files"][name])

    def pool(names, arm):
        values = [read(j, "verified.json")["metrics"][arm] for j in names]
        return sum(v["decoded_tokens"] for v in values) / sum(
            v["decode_seconds"] for v in values
        )

    def check_csv(name, rows, keys, value):
        saved = list(csv.DictReader((EVIDENCE / name).open()))
        assert len(saved) == len(rows)
        for row in rows:
            match = next(s for s in saved if all(s[k] == str(row[k]) for k in keys))
            assert math.isclose(float(match[value]), row[value], rel_tol=1e-12)

    scaling = []
    for batch in (2, 4, 6, 8, 10):
        names = [j for j in jobs if j.startswith(f"main-b{batch}-")]
        for arm in ("cpu", "opkv"):
            scaling.append(
                dict(batch=batch, arm=arm, tokens_per_second=pool(names, arm))
            )
    check_csv("fig9a.csv", scaling, ("batch", "arm"), "tokens_per_second")
    names = [j for j in jobs if j.startswith("ablation-")]
    ablation = [
        dict(variant=arm, tokens_per_second=pool(names, arm))
        for arm in (
            "cpu",
            "ordered-only",
            "opkv-cpu-only",
            "opkv-full-prefetch",
            "opkv-selective",
        )
    ]
    check_csv("fig15.csv", ablation, ("variant",), "tokens_per_second")
    sensitivity = []
    for facet, settings in {
        "Block Size": [
            ("baseline", None, "cpu"),
            ("page8", "page8", "opkv"),
            ("reference", None, "opkv"),
            ("page32", "page32", "opkv"),
        ],
        "Page Hit Ratio": [
            ("rho50", "rho50", "opkv"),
            ("reference", None, "opkv"),
            ("rho70", "rho70", "opkv"),
            ("rho80", "rho80", "opkv"),
        ],
        "KV Budget": [
            ("budget15", "budget15", "opkv"),
            ("budget20", "budget20", "opkv"),
            ("reference", None, "opkv"),
        ],
    }.items():
        for label, setting, arm in settings:
            prefix = f"sensitivity-{setting}-" if setting else "main-b8-"
            names = [j for j in jobs if j.startswith(prefix)]
            sensitivity.append(
                dict(facet=facet, setting=label, tokens_per_second=pool(names, arm))
            )
    saved = list(csv.DictReader((EVIDENCE / "fig10.csv").open()))
    for row in sensitivity:
        match = next(
            r
            for r in saved
            if r["facet"] == row["facet"] and r["setting"] == row["setting"]
        )
        assert math.isclose(
            float(match["tokens_per_second"]), row["tokens_per_second"], rel_tol=1e-12
        )
    samples = [
        s
        for j in jobs
        if j.startswith("main-b8-")
        for s in read(j, "layer-hit-samples.json")["samples"]
    ]
    hits = sum(s["gpu_hits"] for s in samples) / sum(
        s["recalled_pages"] for s in samples
    )
    profiles = json.loads((EVIDENCE / "l40-four-stage-50.json").read_text())
    assert profiles["completed_cases"] == profiles["planned_cases"] == 59
    stages = {
        "KV Selection": "selection_host_ms",
        "Page Retrieval": "retrieval_host_ms",
        "Block Movement": "movement_all_kv_h2d_gpu_ms",
        "Object Aggregation": "aggregation_native_packing_host_ms",
    }
    profile_rows = []
    for batch in (2, 4, 6, 8, 10):
        cases = [
            r["components"]
            for r in profiles["cases"]
            if r["components"]["batch"] == batch
        ]
        for label, key in stages.items():
            seconds = sum(c["arms"]["opkv"][key] for c in cases) / (1000 * len(cases))
            profile_rows.append(dict(batch=batch, scope=label, mean_seconds=seconds))
    check_csv("fig12.csv", profile_rows, ("batch", "scope"), "mean_seconds")
    output = dict(
        scaling=scaling,
        sensitivity=sensitivity,
        profiling=profile_rows,
        ablations=ablation,
        pooled_b8_page_hits=hits,
        profile_cohorts=59,
    )
    target = ROOT / "results/summary.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
