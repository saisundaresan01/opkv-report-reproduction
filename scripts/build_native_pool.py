"""Build the fixed-cohort native pool and validate against independent replay."""

import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sysconfig
import time

import torch

from replay_global_cache import replay


def load(path):
    spec = importlib.util.spec_from_file_location("_opkv_pool", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate(
    module,
    data,
    hot,
    cpu,
    threshold,
    policy="global_fifo",
    *,
    aggregate=True,
    hot_reuse=True,
    full_prefetch=False,
    block_size=16,
    keep_prefetch_threshold=False,
):
    batch = len(data["request_hashes"])
    core = module.Pool(
        hot,
        block_size,
        threshold,
        cpu,
        policy == "global_lru",
        aggregate,
        hot_reuse,
        full_prefetch,
        *([True] if keep_prefetch_threshold else []),
    )
    position = 0
    slots = {}
    grouped = []
    counts = [0] * 7
    start = time.perf_counter()

    def compare(index, selected, history, owner, resident, expected):
        nonlocal position
        if position % batch == 0:
            core.begin()
        result = core.recall(
            owner[0] * data["num_layers"] + owner[1], owner[0], selected, history
        )
        c = result.counts
        assert c[:4] == [
            sum(p.tier == "gpu" for p in expected.reused_pages),
            sum(p.tier == "cpu" for p in expected.reused_pages),
            len(expected.aggregated_tokens),
            len(expected.reused_pages) + len(expected.aggregated_tokens),
        ]
        assert c[4] == c[3] - c[0]
        if full_prefetch:
            sources = {
                t // block_size for tokens in expected.aggregated_tokens for t in tokens
            }
            borrowed = {b for b in sources if (owner, -1 - b) in resident}
            assert set(result.source_blocks) == borrowed
            for block, slot in zip(
                result.source_blocks, result.source_slots, strict=True
            ):
                tokens = list(
                    range(block * block_size, min((block + 1) * block_size, history))
                )
                assert slots[slot] == tokens + [-1] * (block_size - len(tokens))
        for i, slot in enumerate(result.slots):
            slots[slot] = result.tokens[i * block_size : (i + 1) * block_size]
        expected_tokens = [list(p.tokens) for p in expected.reused_pages] + [
            list(p) for p in expected.aggregated_tokens
        ]
        assert [slots[s] for s in result.table] == [
            p + [-1] * (block_size - len(p)) for p in expected_tokens
        ]
        expected_masks = [list(m) for m in expected.reused_masks] + [
            [True] * len(p) for p in expected.aggregated_tokens
        ]
        assert result.mask == [
            v for m in expected_masks for v in m + [False] * (block_size - len(m))
        ]
        grouped.append((result.table, result.mask, selected))
        for i, value in enumerate(c):
            counts[i] += value
        position += 1
        if position % batch == 0:
            for table, mask, ids in grouped:
                observed = [
                    slots[s][j]
                    for i, s in enumerate(table)
                    for j in range(block_size)
                    if mask[i * block_size + j]
                ]
                assert sorted(observed) == sorted(ids)
            grouped.clear()
            core.end()

    from opkv_reproduction.ordered import plan_mixed_recall

    def movement_only(*args, **kwargs):
        kwargs["full_prefetch"] = False
        return plan_mixed_recall(*args, **kwargs)

    expected = replay(
        data["trace"],
        batch=batch,
        hot_pages=hot,
        page_bytes=16384 * block_size,
        block_size=block_size,
        threshold=threshold,
        global_cpu_pages=cpu,
        ordered_reuse=True,
        separate_current=True,
        verify_plan=compare,
        eviction_policy=policy,
        aggregate=aggregate,
        hot_reuse=hot_reuse,
        full_prefetch=full_prefetch,
        mixed_planner=movement_only if keep_prefetch_threshold else plan_mixed_recall,
    )
    assert core.counters()[0] == expected["stats"]["evictions"]
    assert core.counters()[1:3] == [
        expected["cpu_op_partition"]["evictions"],
        expected["cpu_op_partition"]["cross_request_evictions"],
    ]
    return dict(
        keep_prefetch_threshold=keep_prefetch_threshold,
        frames_compared=position,
        hot_pages=hot,
        global_cpu_pages=cpu,
        threshold=threshold,
        block_size=block_size,
        policy=policy,
        aggregate=aggregate,
        hot_reuse=hot_reuse,
        full_prefetch=full_prefetch,
        counts=counts,
        core_counters=core.counters(),
        replay=expected,
        wall_seconds=time.perf_counter() - start,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--hot-pages", type=int, default=2368)
    p.add_argument("--cpu-pages", type=int, default=15360)
    p.add_argument("--ablation-checks", action="store_true")
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    source = Path("src/opkv_reproduction/native/pool.cpp")
    lib = args.folder / "_opkv_pool.so"
    command = [
        "g++",
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        "-fvisibility=hidden",
        "-I" + sysconfig.get_path("include"),
        "-I" + str(Path(torch.__file__).parent / "include"),
        str(source),
        "-o",
        str(lib),
    ]
    subprocess.run(command, check=True)
    module = load(lib.resolve())
    with gzip.open(args.trace, "rt") as f:
        data = json.load(f)
    cases = []
    for hot, cpu in [(args.hot_pages, args.cpu_pages), (856, 15360), (256, 256)]:
        cases.append(validate(module, data, hot, cpu, 0.6))
    cases.append(
        validate(module, data, args.hot_pages, args.cpu_pages, 0.6, "global_lru")
    )
    if args.ablation_checks:
        for policy in ["global_fifo", "global_lru"]:
            for flags in [
                dict(aggregate=False),
                dict(hot_reuse=False),
                dict(full_prefetch=True),
            ]:
                cases.append(
                    validate(
                        module,
                        data,
                        args.hot_pages,
                        args.cpu_pages,
                        0.6,
                        policy,
                        **flags,
                    )
                )
    result = dict(
        source=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        binary_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
        trace=str(args.trace),
        trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        command=command,
        cases=cases,
    )
    lib.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            [
                {
                    k: c[k]
                    for k in [
                        "frames_compared",
                        "hot_pages",
                        "global_cpu_pages",
                        "core_counters",
                        "wall_seconds",
                    ]
                }
                for c in cases
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
