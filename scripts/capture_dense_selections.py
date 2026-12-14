"""Observe real selector requests on dense greedy vLLM continuations."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from vllm import LLM, SamplingParams

from opkv_reproduction.infinigen_plugin import InfiniGenPlugin
from opkv_reproduction.requests import RequestRegistry
from opkv_reproduction.selector_config import experiment_selector
from opkv_reproduction.skew import prepare_offline_weights
from provenance import record_provenance


def main():
    start = time.perf_counter()
    root = Path(os.environ["OPKV_ARTIFACT_DIR"])
    root.mkdir(parents=True, exist_ok=True)
    batch = int(os.getenv("OPKV_BATCH_SIZE", "4"))
    outputs = int(os.getenv("OPKV_OUTPUT_TOKENS", "16"))
    model = "facebook/opt-6.7b"
    revision = json.loads(Path("configs/sources.json").read_text())["models"][model]
    requests = json.loads(Path(os.environ["OPKV_PROMPT_MANIFEST"]).read_text())[
        "requests"
    ][:batch]
    selector, sample = experiment_selector(requests)
    llm = LLM(
        model=model,
        revision=revision,
        tokenizer_revision=revision,
        dtype="float16",
        enforce_eager=True,
        max_model_len=2048,
        max_num_seqs=batch,
        max_num_batched_tokens=1920 * batch,
        enable_chunked_prefill=False,
        num_gpu_blocks_override=batch * 128 + 16,
        gpu_memory_utilization=0.8,
        seed=592,
        disable_log_stats=True,
    )
    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    offline, preparation = prepare_offline_weights(llm, sample)
    plugin = InfiniGenPlugin(
        runner.model,
        partial_ratio=selector.partial_ratio,
        fixed_max_kv=selector.fixed_max_kv,
        shared_prefill_dimensions=selector.shared_prefill_dimensions,
        dimension_rank=selector.dimension_rank,
        offline_weights=offline,
        aggregation=os.environ["OPKV_AGGREGATION"],
        count_policy=os.environ["OPKV_COUNT_POLICY"],
        record_trace=True,
    )
    registry = RequestRegistry()
    original = runner.execute_model

    def execute(model_input, *args, **kwargs):
        metadata = model_input.attn_metadata
        step = registry.begin(
            model_input.request_ids_to_seq_ids or {},
            num_prefills=metadata.num_prefills,
            finished=model_input.finished_requests_ids or (),
        )
        plugin.begin_step(step, metadata)
        return original(model_input, *args, **kwargs)

    runner.execute_model = execute
    plugin.install()
    try:
        out = llm.generate(
            [{"prompt_token_ids": r["prompt_token_ids"]} for r in requests],
            SamplingParams(
                temperature=0, max_tokens=outputs, ignore_eos=True, detokenize=False
            ),
            use_tqdm=False,
        )
        torch.cuda.synchronize()
        tokens = [list(o.outputs[0].token_ids) for o in out]
        frames = plugin.selection_trace
    finally:
        runner.execute_model = original
        plugin.close()
    assert len(frames) == (outputs - 1) * batch * 30
    data = dict(
        model=model,
        model_revision=revision,
        num_layers=32,
        prompt_tokens=1920,
        output_tokens=outputs,
        request_hashes=[r["token_sha256"] for r in requests],
        selector=selector.metadata(),
        aggregation=os.environ["OPKV_AGGREGATION"],
        count_policy=os.environ["OPKV_COUNT_POLICY"],
        reference_token_ids=tokens,
        selection_trace_sha256=hashlib.sha256(
            json.dumps(frames, separators=(",", ":")).encode()
        ).hexdigest(),
        reference_output_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        trace=frames,
        scope="Actual selection observed on dense greedy trajectories. Not sparse-generation quality; intended for controlled cache replay.",
    )
    with gzip.open(root / "selection-trace.json.gz", "wt") as f:
        json.dump(data, f, separators=(",", ":"))
    result = dict(
        scope=data["scope"],
        mean_selected=sum(len(f["ids"]) for f in frames) / len(frames),
        unique_output_tokens=[len(set(t)) for t in tokens],
        tokens=tokens,
        offline_preparation=preparation,
        wall_seconds=time.perf_counter() - start,
    )
    (root / "capture.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ["tokens", "offline_preparation"]
            }
        )
    )


if __name__ == "__main__":
    record_provenance()
    main()
