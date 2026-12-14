"""Validate a fixed-cohort token/selection trajectory before a GPU experiment."""

from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path


from .selector_config import SelectorConfig


@dataclass(frozen=True)
class ExecutionTrace:
    frames: list[dict]
    targets: list[list[int]]
    layers: int
    file_sha256: str


def load_execution_trace(
    path,
    *,
    model,
    revision,
    request_hashes,
    aggregation,
    count_policy,
    prompt_tokens=1920,
    output_tokens=128,
    selector=None,
):
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
    expected = dict(
        model=model,
        model_revision=revision,
        request_hashes=request_hashes,
        aggregation=aggregation,
        count_policy=count_policy,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
    )
    for name, value in expected.items():
        if data.get(name) != value:
            raise ValueError(f"reference trace has incompatible {name}")
    legacy = SelectorConfig().metadata()
    if data.get("selector", legacy) != (legacy if selector is None else selector):
        raise ValueError("reference trace has incompatible selector preparation")
    layers, batch = data.get("num_layers"), len(request_hashes)
    if type(layers) is not int or layers < 3 or batch < 1:
        raise ValueError("reference trace has invalid cohort/layer dimensions")
    targets = data.get("reference_token_ids")
    if (
        not isinstance(targets, list)
        or len(targets) != batch
        or any(
            not isinstance(row, list) or len(row) != output_tokens for row in targets
        )
        or any(type(t) is not int or t < 0 for row in targets for t in row)
    ):
        raise ValueError("reference trace has invalid output tokens")
    frames = data.get("trace")
    per_step = batch * (layers - 2)
    if not isinstance(frames, list) or len(frames) != (output_tokens - 1) * per_step:
        raise ValueError("reference trace does not cover every decode layer/request")
    for position, frame in enumerate(frames):
        step, within = divmod(position, per_step)
        history = prompt_tokens + step
        if (
            frame.get("layer") != 2 + within // batch
            or frame.get("history_tokens") != history
        ):
            raise ValueError("reference trace has incompatible execution order")
        ids = frame.get("ids")
        if (
            not isinstance(ids, list)
            or any(type(t) is not int or not 0 <= t < history for t in ids)
            or len(ids) != len(set(ids))
        ):
            raise ValueError("reference trace has invalid historical token IDs")
    trace_hash = hashlib.sha256(
        json.dumps(frames, separators=(",", ":")).encode()
    ).hexdigest()
    output_hash = hashlib.sha256(json.dumps(targets).encode()).hexdigest()
    if trace_hash != data.get("selection_trace_sha256") or output_hash != data.get(
        "reference_output_sha256"
    ):
        raise ValueError("reference trace digest does not match its contents")
    return ExecutionTrace(frames, targets, layers, hashlib.sha256(raw).hexdigest())
