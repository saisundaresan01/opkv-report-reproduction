import gzip
import hashlib
import json

import pytest

from opkv_reproduction.execution_trace import load_execution_trace


def fixture():
    frames = [
        dict(layer=layer, history_tokens=3 + step, ids=[0, 2])
        for step in range(2)
        for layer in (2, 3)
        for row in range(2)
    ]
    targets = [[4, 5, 6], [7, 8, 9]]
    return dict(
        model="fixture",
        model_revision="abc",
        request_hashes=["a", "b"],
        aggregation="mean_probabilities",
        count_policy="upstream",
        num_layers=4,
        prompt_tokens=3,
        output_tokens=3,
        reference_token_ids=targets,
        trace=frames,
        selection_trace_sha256=hashlib.sha256(
            json.dumps(frames, separators=(",", ":")).encode()
        ).hexdigest(),
        reference_output_sha256=hashlib.sha256(
            json.dumps(targets).encode()
        ).hexdigest(),
    )


def load(path):
    return load_execution_trace(
        path,
        model="fixture",
        revision="abc",
        request_hashes=["a", "b"],
        aggregation="mean_probabilities",
        count_policy="upstream",
        prompt_tokens=3,
        output_tokens=3,
    )


def test_valid_compressed_execution_trace(tmp_path):
    path = tmp_path / "reference.json.gz"
    path.write_bytes(gzip.compress(json.dumps(fixture()).encode()))
    result = load(path)
    assert result.layers == 4 and result.targets == [[4, 5, 6], [7, 8, 9]]
    assert result.frames == fixture()["trace"]
    assert result.file_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "failure",
    [
        "revision",
        "requests",
        "order",
        "selector",
        "duplicate",
        "range",
        "outputs",
        "digest",
    ],
)
def test_reject_incompatible_or_corrupted_reference_before_gpu_work(tmp_path, failure):
    data = fixture()
    if failure == "revision":
        data["model_revision"] = "wrong"
    elif failure == "requests":
        data["request_hashes"].reverse()
    elif failure == "selector":
        data["selector"] = {"partial_ratio": 0.3}
    elif failure == "order":
        data["trace"][0]["layer"] = 3
    elif failure == "duplicate":
        data["trace"][0]["ids"] = [0, 0]
    elif failure == "range":
        data["trace"][0]["ids"] = [3]
    elif failure == "outputs":
        data["reference_token_ids"][0].pop()
    elif failure == "digest":
        data["trace"][0]["ids"] = [1]
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load(path)
