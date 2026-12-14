import hashlib
import json

import pytest

from opkv_reproduction.selector_config import SelectorConfig, experiment_selector


def test_holdout_is_bound_to_actual_tokens_and_disjoint(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPKV_CALIBRATION", "offline")
    path = tmp_path / "data/sharegpt-opt-1920.json"
    path.parent.mkdir()
    sample = dict(
        source_id="last",
        prompt_token_ids=[3],
        token_sha256=hashlib.sha256(b"[3]").hexdigest(),
    )
    path.write_text(json.dumps({"requests": [sample]}))
    config, result = experiment_selector(
        [dict(source_id="first", prompt_token_ids=[1])]
    )
    assert result == sample and config.sample_sha256 == sample["token_sha256"]
    for collision in (sample, dict(sample, source_id="duplicate")):
        with pytest.raises(ValueError, match="overlapping"):
            experiment_selector([collision])
    sample["prompt_token_ids"] = [4]
    path.write_text(json.dumps({"requests": [sample]}))
    with pytest.raises(ValueError, match="invalid"):
        experiment_selector([])


@pytest.mark.parametrize(
    "values",
    [
        dict(partial_ratio=0),
        dict(partial_ratio=float("nan")),
        dict(calibration="offline"),
        dict(dimension_rank="bad"),
        dict(fixed_max_kv=0),
        dict(skew_mode="stock"),
        dict(skew_mode="unknown"),
        dict(shared_prefill_dimensions=True),
    ],
)
def test_invalid_selector_settings(values):
    with pytest.raises(ValueError):
        SelectorConfig(**values)


def test_fixed_cap_is_recorded_without_changing_legacy_metadata(monkeypatch):
    assert "fixed_max_kv" not in SelectorConfig().metadata()
    monkeypatch.setenv("OPKV_MAX_NUM_KV", "409")
    config, _ = experiment_selector([])
    assert config.fixed_max_kv == 409
    assert config.metadata()["fixed_max_kv"] == 409


def test_stock_skew_and_custom_calibration_are_identified(monkeypatch, tmp_path):
    tokens = [1, 2, 3]
    sample = {
        "source_id": "warmup",
        "prompt_token_ids": tokens,
        "token_sha256": hashlib.sha256(b"[1,2,3]").hexdigest(),
    }
    manifest = tmp_path / "warmup.json"
    manifest.write_text(json.dumps({"requests": [sample]}))
    monkeypatch.setenv("OPKV_CALIBRATION", "offline")
    monkeypatch.setenv("OPKV_SKEW_MODE", "stock")
    monkeypatch.setenv("OPKV_CALIBRATION_MANIFEST", str(manifest))
    config, actual = experiment_selector([])
    assert actual == sample
    assert config.metadata()["skew_mode"] == "stock"
    assert config.sample_sha256 == sample["token_sha256"]
    monkeypatch.setenv("OPKV_SHARED_PREFILL_DIMENSIONS", "1")
    config, _ = experiment_selector([])
    assert config.metadata()["shared_prefill_dimensions"] is True
