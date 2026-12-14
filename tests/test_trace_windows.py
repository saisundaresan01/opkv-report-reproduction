from pathlib import Path
import runpy

import pytest


replay = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/replay_global_cache.py")
)["replay"]


def trace(steps=5):
    return [
        dict(layer=2, history_tokens=1920 + i, ids=list(range(10)))
        for i in range(steps)
    ]


def run(**options):
    return replay(trace(), batch=1, hot_pages=4, page_bytes=1, threshold=0.6, **options)


@pytest.mark.parametrize("hot", [True, False])
def test_window_retains_gpu_and_cpu_warmup_state_instead_of_resetting_cache(hot):
    result = run(hot_reuse=hot, warmup_decode_steps=2)
    assert result["window_decode_steps"] == 3
    assert result["window_stats"]["gpu_hits"] == (3 if hot else 0)
    assert result["window_stats"]["cpu_hits"] == (0 if hot else 3)
    assert result["window_stats"]["recalled_pages"] == 6
    assert result["window_stats"]["aggregated_pages"] == 3
    assert result["window_stats"]["h2d_bytes"] == (3 if hot else 6)
    assert result["window_full_layer_h2d_bytes"] == 3 * 2 * 121
    assert result["window_cpu_total_kv_h2d_bytes"] == 3 + 3 * 2 * 121
    assert result["window_layer_stats"][2]["gpu_hits"] == (3 if hot else 0)
    if hot:
        assert result["window_stats"]["evictions"] == 1


@pytest.mark.parametrize(
    "ordered,aggregate", [(False, True), (True, True), (True, False)]
)
def test_zero_warmup_window_agrees_with_full_accounting_and_preserves_default_schema(
    ordered, aggregate
):
    options = dict(ordered_reuse=ordered, aggregate=aggregate)
    full = run(**options)
    window = run(**options, warmup_decode_steps=0)
    for key, value in full.items():
        assert window[key] == value
    assert window["window_stats"] == full["stats"]
    assert window["window_layer_stats"] == full["layer_stats"]
    assert window["window_cpu_total_kv_h2d_bytes"] == full["cpu_total_kv_h2d_bytes"]
    assert window["window_opkv_total_kv_h2d_bytes"] == full["opkv_total_kv_h2d_bytes"]


@pytest.mark.parametrize("warmup", [-1, 5, 6, 1.0, True])
def test_invalid_or_empty_windows_are_rejected(warmup):
    with pytest.raises(ValueError):
        run(warmup_decode_steps=warmup)


def test_separate_current_reads_only_history_and_leases_batch_rows():
    frames = [dict(layer=2, history_tokens=1920, ids=[0, 1])] * 2
    opts = dict(batch=2, page_bytes=1, threshold=0.6, block_size=2)
    historical = replay(frames, hot_pages=2, separate_current=True, **opts)
    assert historical["stats"]["aggregated_pages"] == 2
    assert (
        historical["cpu_total_kv_h2d_bytes"] == 2 + historical["full_layer_h2d_bytes"]
    )
    with pytest.raises(ValueError, match="grouped attention"):
        replay(frames, hot_pages=1, separate_current=True, **opts)
    legacy = replay(frames, hot_pages=2, **opts)
    assert legacy["stats"]["aggregated_pages"] == 4
