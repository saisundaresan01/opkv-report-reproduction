"""Exercise the optional native core against the independent metadata oracle."""

import importlib.util
import os
from pathlib import Path
import random
import sys

import pytest


def test_native_pool_randomized_eviction_and_strict_mask_equivalence():
    library = os.getenv("OPKV_NATIVE_POOL_LIBRARY")
    if not library:
        pytest.skip("native pool binary not selected")
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        from build_native_pool import validate

        spec = importlib.util.spec_from_file_location("_opkv_pool", library)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rng = random.Random(971)
        stable = {
            (r, layer): rng.sample(range(1920), 57)
            for r in range(2)
            for layer in range(2, 5)
        }
        trace = []
        for step in range(34):
            for layer in range(2, 5):
                for row in range(2):
                    ids = sorted(
                        set(
                            stable[row, layer][: 17 + step % 41]
                            + rng.sample(range(1920 + step), step % 23 + 1)
                        )
                    )
                    trace.append(dict(layer=layer, history_tokens=1920 + step, ids=ids))
        data = dict(request_hashes=["first", "second"], num_layers=5, trace=trace)
        for hot, cpu in [(16, 12), (32, 64), (128, 8)]:
            for threshold in [0.5, 0.6, 1.0]:
                for policy in ["global_fifo", "global_lru"]:
                    result = validate(module, data, hot, cpu, threshold, policy)
                    assert result["frames_compared"] == len(trace)
        for policy in ["global_fifo", "global_lru"]:
            for flags in [
                dict(aggregate=False),
                dict(hot_reuse=False),
                dict(full_prefetch=True),
            ]:
                result = validate(module, data, 256, 12, 0.6, policy, **flags)
                assert result["frames_compared"] == len(trace)
                if not flags.get("aggregate", True):
                    assert result["counts"][2] == 0
        if os.getenv("OPKV_TEST_PREFETCH_THRESHOLD_CONTROL") == "1":
            for block in [8, 16, 32]:
                for threshold in [0.5, 0.6, 0.8]:
                    for hot in [32, 256]:
                        result = validate(
                            module,
                            data,
                            hot,
                            64,
                            threshold,
                            full_prefetch=True,
                            keep_prefetch_threshold=True,
                            block_size=block,
                        )
                        assert result["frames_compared"] == len(trace)
        for block in [8, 32]:
            result = validate(module, data, 256, 64, 0.6, block_size=block)
            assert result["frames_compared"] == len(trace)
    finally:
        sys.path.remove(str(scripts))
