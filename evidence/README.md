# Saved evidence

These files contain the final 50-prompt L40 results used in the report. The recorded measurements and original source hashes are preserved. Documentation cleanup does not constitute a new GPU benchmark.

| File | Contents |
| --- | --- |
| `l40-overnight-portable-evidence.json.gz` | Run settings, checks and per-batch results for the completed campaign |
| `l40-overnight-portable-evidence.json` | Hash receipt for the compressed archive |
| `l40-four-stage-50.json` | Selection, page retrieval, block movement and aggregation profiles |
| `l40-raw-agreement-50.json`, `quality-prompt-summary.json` | Conditional baseline/OPKV numerical agreement |
| `fig9a.csv`, `fig15.csv`, `fig12.csv`, `fig11.csv`, `fig10.csv` | Values used in the five result comparisons |
| `source.json` | Original source and environment provenance |
| `release-checks.json`, `native-manager-checks.json` | Earlier packaging and native reference checks |
| `cleanup-checks.json` | Documentation cleanup checks and proof that logic and saved inputs are unchanged |

From the repository root, run:

```bash
uv run --locked python scripts/summarize_results.py
```

This verifies throughput, ablation, sensitivity and profile values against the saved measurements and writes `results/summary.json`. Profile times describe overlapping service scopes. Numerical agreement holds selections and histories fixed and does not validate the shared selector against dense attention.

Paths embedded in the records identify the original runs. Use the repository README for setup on a new host.
