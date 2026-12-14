"""Lossless compression must preserve the evidence required after long runs."""

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def collector(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "four_stage_trace_tests", scripts / "collect_four_stage_profile.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("corrupt_hash", [False, True])
def test_compression_verifies_original_content_before_deleting(
    collector, tmp_path, corrupt_hash
):
    payload = b'{"traceEvents":[]}'
    paths = []
    for arm in ("cpu", "opkv"):
        path = tmp_path / f"{arm}.json"
        path.write_bytes(payload)
        paths.append(path)
        (tmp_path / f"profile-stages-{arm}.json").write_text(
            json.dumps(
                dict(
                    trace_path=str(path),
                    trace_sha256="incorrect"
                    if corrupt_hash
                    else hashlib.sha256(payload).hexdigest(),
                )
            )
        )
    if corrupt_hash:
        with pytest.raises(AssertionError):
            collector.compress_traces(tmp_path)
        assert all(path.read_bytes() == payload for path in paths)
    else:
        collector.compress_traces(tmp_path)
        collector.compress_traces(tmp_path)
        for path in paths:
            assert not path.exists()
            with gzip.open(str(path) + ".gz", "rb") as stream:
                assert stream.read() == payload
