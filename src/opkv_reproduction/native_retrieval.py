"""Load the optional mixed page planner compiled for the current CPython ABI."""

from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path

from .recall import Page, RecallPlan


@lru_cache
def load_retrieval(path):
    library = Path(path)
    build = json.loads(library.with_suffix(".json").read_bytes())
    source = Path(__file__).parent / "native/retrieval.cpp"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest() != build["source_sha256"]
        or hashlib.sha256(library.read_bytes()).hexdigest() != build["binary_sha256"]
    ):
        raise ValueError("retrieval build does not match binary and source")
    spec = importlib.util.spec_from_file_location("_opkv_retrieval", library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.plan


def native_plan(
    function,
    index,
    selected,
    *,
    token_count,
    threshold_ratio,
    owner,
    resident,
    aggregate=True,
    full_prefetch=False,
):
    return RecallPlan(
        *function(
            index.tokens,
            index.entries,
            index.start,
            index.count,
            selected,
            token_count,
            threshold_ratio,
            aggregate,
            full_prefetch,
            owner,
            resident,
            Page,
        )
    )
