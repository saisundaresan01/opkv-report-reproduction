# OPKV reproduction

Code and evidence for the OPT-6.7B reproduction on one L40, using vLLM 0.7.2 and FP16. At batch size 8, the baseline reaches 50.76 tokens/s and OPKV reaches 55.58 tokens/s, a 1.095× gain. This is a partial reproduction of the paper's results.

## Check the saved results

```bash
uv sync --locked --group analysis
uv run --locked python scripts/summarize_results.py
uv run --locked pytest -q
```

The summary checks throughput, ablations, sensitivity and profiles against the archived measurements, recomputes the pooled page-hit ratio and writes `results/summary.json`. See [methods and assumptions](docs/methods.md) for the comparison and [evidence](evidence/README.md) for the saved records.

## Run on an L40

Requires Linux, Python 3.11, uv, Git, g++, OpenMP, a compatible CUDA toolkit with `nvcc` on PATH, sufficient host memory and access to OPT-6.7B and ShareGPT. Run GPU work in an allocation from your host's scheduler. Model downloads and native builds are outside benchmark timing.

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
# Continue inside an L40 allocation.
"$OPKV_GPU_PYTHON" scripts/build_report.py
uv run --locked python scripts/run_l40_overnight.py prepare
uv run --locked python scripts/run_l40_overnight.py run --families main ablation sensitivity --retries 0
uv run --locked python scripts/run_l40_four_stage.py prepare
uv run --locked python scripts/run_l40_overnight.py run --output results/l40-four-stage-50-fast --families profiles --retries 0
uv run --locked python scripts/run_l40_four_stage.py aggregate
```

Preparation records local paths and hashes. Each run checks attention and physical page/byte replay, keeps failed attempts and stops on error. Use `OPKV_CPU_AFFINITY` and `OPKV_VERIFY_AFFINITY` to select CPUs if needed. The default uses the first eight allowed CPUs. New runs write under `results/` and leave the saved evidence intact.

## Layout

| Path | Contents |
| --- | --- |
| `src/opkv_reproduction/` | Selection, page retrieval, aggregation, movement and PagedAttention integration |
| `src/opkv_reproduction/native/` | Native CPU routines and attention support |
| `scripts/` | Setup, workload preparation, experiment drivers and result checks |
| `configs/` | Final report settings and pinned source versions |
| `tests/` | Reference algorithms, masks, cache lifetimes and driver checks |
| `evidence/`, `figures/` | Saved measurements and paper/reproduction comparisons |

References: [OPKV](https://proceedings.mlsys.org/paper_files/paper/2026/file/71381211d0abef73ed1887b83c4547b1-Paper-Conference.pdf), [InfiniGen](https://www.usenix.org/system/files/osdi24-lee.pdf). Upstream code is fetched at the versions in `configs/sources.json` and retains its original licenses.
