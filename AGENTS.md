# Report reproduction

This branch contains the final L40 report configuration and its evidence. Keep numerical checks, physical replay and budget accounting intact. Preserve the saved measurements; use a fresh results directory for new runs. Use the pinned vLLM 0.7.2 environment for GPU work. Run GPU inference only on an allocated GPU.

CPU checks: `uv run --locked pytest -q`, `uv run --locked ruff check .`, and `uv run --locked ruff format --check .`. Keep comments concise and explain buffer lifetimes or numerical assumptions where needed.
