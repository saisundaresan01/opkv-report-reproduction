"""Check fresh-build ordering without loading CUDA or downloading weights."""

import importlib.util
import json
from pathlib import Path


def test_bootstrap_does_not_load_unbuilt_libraries(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "build_report", root / "scripts/build_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads((root / "configs/report.json").read_text())
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/report.json").write_text(json.dumps(config))
    (tmp_path / "data").mkdir()
    (tmp_path / "data/sharegpt-opt-1920.json").write_text(
        json.dumps(dict(requests=[dict(prompt_token_ids=[i]) for i in range(50)]))
    )
    monkeypatch.setattr(module, "ROOT", tmp_path)
    calls = []

    def run(command, *, env, check):
        script = Path(command[1]).name
        calls.append(script)
        assert "OPKV_NATIVE_POOL_LIBRARY" not in env
        if script == "build_native_mask.py":
            assert "OPKV_NATIVE_MASK_LIBRARY" not in env
        if script == "capture_dense_selections.py":
            assert env["OPKV_NATIVE_MASK_LIBRARY"].endswith("native-mask.so")
            assert env["OPKV_BATCH_SIZE"] == "2"
            assert (
                len(
                    json.loads(Path(env["OPKV_PROMPT_MANIFEST"]).read_text())[
                        "requests"
                    ]
                )
                == 2
            )
        if script == "build_native_pool.py":
            assert "--ablation-checks" in command
        assert check

    monkeypatch.setattr(module.subprocess, "run", run)
    module.main()
    assert calls == [
        "build_host_pack.py",
        "build_native_mask.py",
        "capture_dense_selections.py",
        "build_native_pool.py",
    ]
