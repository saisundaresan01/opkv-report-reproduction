# OPKV report reproduction

OPT-6.7B, vLLM 0.7.2, FP16, one L40. This snapshot accompanies the course report and contains only the final experiment drivers, their runtime dependencies, tests and saved evidence.

At B8, the matched CPU and OPKV paths reached 50.76 and 55.58 tokens/s (1.095×). Both use shared selected IDs and output histories. This is a recall-system comparison; sparse-generation quality and exact equivalence to the paper's baseline remain unresolved.

## Saved results (CPU only)

```bash
uv sync --locked --group analysis
uv run --locked python scripts/summarize_results.py
uv run --locked pytest -q
```

The summary checks the plotted throughput, ablation, sensitivity and profile values against the per-cohort receipts, then writes `results/summary.json`. `evidence/` contains the completed 50-prompt campaign, full-stage profiles and raw-logit agreement records. `figures/` contains the five paper/reproduction comparisons. Machine paths inside saved receipts identify the original run; they are not setup instructions.

## Rerun on an allocated L40

Requires Linux, Python 3.11, uv, Git, g++, OpenMP, a compatible CUDA toolkit (`nvcc` on PATH), sufficient host memory and access to OPT-6.7B/ShareGPT. Use the host's scheduler where required. Downloads and native builds are separate from timing.

```bash
python scripts/setup_sources.py
uv sync --project environments/vllm072 --locked
mkdir -p data results
export HF_HOME=/path/to/model-cache
export PYTHONPATH="$PWD/src"
export OPKV_GPU_PYTHON="$PWD/environments/vllm072/.venv/bin/python"
"$OPKV_GPU_PYTHON" scripts/download_model.py facebook/opt-6.7b
"$OPKV_GPU_PYTHON" scripts/prepare_workload.py
"$OPKV_GPU_PYTHON" scripts/prepare_infinigen_warmup.py
# From here, use an allocated L40.
"$OPKV_GPU_PYTHON" scripts/build_report.py
uv run --locked python scripts/run_l40_overnight.py prepare
uv run --locked python scripts/run_l40_overnight.py run --families main ablation sensitivity --retries 0
uv run --locked python scripts/run_l40_four_stage.py prepare
uv run --locked python scripts/run_l40_overnight.py run --output results/l40-four-stage-50-fast --families profiles --retries 0
uv run --locked python scripts/run_l40_four_stage.py aggregate
```

Preparation freezes local paths and hashes. Each run verifies attention and physical page/byte replay, retains failed attempts and stops on error. Set `OPKV_CPU_AFFINITY` and `OPKV_VERIFY_AFFINITY` to CPU lists if needed; the default uses the first eight allowed CPUs. New runs use fresh trajectories and do not overwrite `evidence/`.

`configs/report.json` records the final configuration: 50 prompts, 1,920/128 tokens, 20% partial dimensions, maximum-probability head aggregation, page16, coverage .6, global FIFO and a 25% KV allowance. All batch sizes cover the 50 prompts; final batches wrap without within-batch duplicates. Two clean repeats use 127 timed decode tokens per request. Ablations disable coalescing in every arm; the main series enables it. The 10% budget is infeasible under the retained-sketch ledger. Profile service scopes overlap and are not additive latency.

The selector and recall arithmetic are preserved from the development snapshot. This branch removes unrelated experiments and shortens documentation, makes launch/build paths portable, and adds setup/summary helpers. Saved measurements were not rerun on the cleaned snapshot. Original source hashes and packaging validation are in `evidence/source.json` and `evidence/release-checks.json`.

References: [OPKV](https://proceedings.mlsys.org/paper_files/paper/2026/file/71381211d0abef73ed1887b83c4547b1-Paper-Conference.pdf), [InfiniGen](https://www.usenix.org/system/files/osdi24-lee.pdf). Upstream sources are fetched at the revisions in `configs/sources.json`; their licenses remain with those projects.
