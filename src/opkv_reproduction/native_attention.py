"""Strict slot masks in a private vLLM 0.7.2 PagedAttention v1 FP16 build."""

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def load_native():
    library = Path(os.environ["OPKV_NATIVE_MASK_LIBRARY"]).resolve()
    receipt = json.loads(library.with_suffix(".json").read_text())
    src = Path(__file__).with_name("native")
    expected = json.loads(Path("configs/sources.json").read_text())["vllm"]["revision"]
    if (
        receipt["upstream_revision"] != expected
        or receipt["torch_version"] != str(torch.__version__)
        or receipt["library_sha256"] != hashlib.sha256(library.read_bytes()).hexdigest()
        or receipt["inputs"]
        != {
            name: hashlib.sha256((src / name).read_bytes()).hexdigest()
            for name in ("attention.cu", "slot_mask.patch")
        }
    ):
        raise RuntimeError(
            "native mask binary, source, or runtime differs from build receipt"
        )
    capability = torch.cuda.get_device_capability()
    device_arch = f"sm_{capability[0]}{capability[1]}"
    if receipt.get("cuda_arch") != device_arch or device_arch not in ("sm_86", "sm_89"):
        raise RuntimeError("native mask build target does not match the GPU")
    torch.ops.load_library(str(library))
    return torch.ops.opkv_native.masked


def native_attention(
    query,
    key_cache,
    value_cache,
    block_tables,
    valid_slots,
    *,
    scale,
    validate=True,
    current_kv=None,
):
    if validate:
        if current_kv is None and not valid_slots.any(-1).all().item():
            raise ValueError("each query requires a valid token")
        if ((block_tables < 0) | (block_tables >= key_cache.shape[0])).any().item():
            raise ValueError("physical block ID is out of bounds")
    return load_native()(
        query,
        key_cache,
        value_cache,
        block_tables,
        valid_slots,
        scale,
        *(current_kv or (None, None)),
    )
