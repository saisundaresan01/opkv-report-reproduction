"""Selector preparation settings shared by GPU runners and execution traces."""

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path


@dataclass(frozen=True)
class SelectorConfig:
    partial_ratio: float = 0.2
    dimension_rank: str = "query"
    calibration: str = "request"
    sample_sha256: str | None = None
    fixed_max_kv: int | None = None
    skew_mode: str = "local"
    shared_prefill_dimensions: bool = False

    def __post_init__(self):
        if not 0 < self.partial_ratio <= 1:
            raise ValueError("partial ratio must lie in (0,1]")
        if self.dimension_rank not in ("query", "query_key"):
            raise ValueError("unknown prefill dimension ranking")
        if self.calibration not in ("request", "offline"):
            raise ValueError("unknown skew calibration")
        if (self.calibration == "offline") != (self.sample_sha256 is not None):
            raise ValueError("offline skew requires a calibration prompt digest")
        if self.fixed_max_kv is not None and self.fixed_max_kv < 1:
            raise ValueError("fixed max KV must be positive")
        if self.skew_mode not in ("local", "stock"):
            raise ValueError("unknown offline skew mode")
        if self.skew_mode == "stock" and self.calibration != "offline":
            raise ValueError("stock warmup skew requires offline calibration")
        if self.shared_prefill_dimensions and (
            self.calibration != "offline"
            or self.skew_mode != "stock"
            or self.dimension_rank != "query"
        ):
            raise ValueError(
                "stock shared dimensions require offline stock skew and query ranking"
            )

    def metadata(self):
        result = asdict(self)
        if self.fixed_max_kv is None:
            result.pop("fixed_max_kv")
        if self.skew_mode == "local":
            result.pop("skew_mode")
        if not self.shared_prefill_dimensions:
            result.pop("shared_prefill_dimensions")
        return result


def experiment_selector(evaluation_requests):
    calibration = os.getenv("OPKV_CALIBRATION", "request")
    shared_dimensions = os.getenv("OPKV_SHARED_PREFILL_DIMENSIONS", "0")
    if shared_dimensions not in ("0", "1"):
        raise ValueError("OPKV_SHARED_PREFILL_DIMENSIONS must be 0 or 1")
    sample, digest = None, None
    if calibration == "offline":
        # Calibration tokens must be disjoint from evaluation prompts.
        manifest_path = Path(
            os.getenv("OPKV_CALIBRATION_MANIFEST", "data/sharegpt-opt-1920.json")
        )
        manifest = json.loads(manifest_path.read_text())
        sample = manifest["requests"][-1]
        tokens = sample["prompt_token_ids"]
        digest = hashlib.sha256(
            json.dumps(tokens, separators=(",", ":")).encode()
        ).hexdigest()
        if digest != sample["token_sha256"] or any(
            r["source_id"] == sample["source_id"] or r["prompt_token_ids"] == tokens
            for r in evaluation_requests
        ):
            raise ValueError("invalid or overlapping offline calibration prompt")
    return SelectorConfig(
        float(os.getenv("OPKV_PARTIAL_RATIO", ".2")),
        os.getenv("OPKV_DIMENSION_RANK", "query"),
        calibration,
        digest,
        int(os.environ["OPKV_MAX_NUM_KV"]) if "OPKV_MAX_NUM_KV" in os.environ else None,
        os.getenv("OPKV_SKEW_MODE", "local"),
        shared_dimensions == "1",
    ), sample
