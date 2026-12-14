# Methods and assumptions

The report evaluates OPT-6.7B in FP16 on an L40 with vLLM 0.7.2. It covers throughput scaling, component ablations, recall-stage profiling, layer page-hit ratios and parameter sensitivity. The final settings are in [configs/report.json](../configs/report.json).

## Baseline and OPKV

The baseline adapts InfiniGen's selector to vLLM and aggregates selected KV from CPU memory for every recall. OPKV reuses page groupings and pages already on the GPU. Both use native CPU aggregation, next-layer preparation and the same selected tokens. PagedAttention consumes the recalled KV and masks unselected entries.

At batch size 8, reproduced OPKV throughput is about 18% higher than the paper's reported rate, while the reproduced baseline is about 82% higher. This larger baseline difference explains the smaller reported ratio. Why the baseline is so much faster remains unresolved because the paper does not provide its ported implementation in enough detail to reconstruct it exactly.

The paper also leaves the weighted rule for combining attention heads, the GPU memory breakdown and the exact request set unspecified. The choices below make the local comparison reproducible without claiming an exact reconstruction of those settings.

## Workload and selection

The workload contains 50 unique ShareGPT prompts with 1,920 input tokens and 128 outputs. Preparation shuffles with seed 592, uses the first human turn, includes OPT's beginning-of-sequence token, truncates long inputs and removes duplicate token sequences. No chat template is applied. Every batch size covers all 50 prompts. Final batches wrap without within-batch duplicates.

The selector follows the InfiniGen speedup code's offline calibration and query-based dimension ranking. It keeps 25 of 128 dimensions per head, using the configured 20% partial ratio. The InfiniGen paper instead describes 30% and ranking from both queries and keys. The local shared selection ranks tokens by maximum normalized probability across heads and uses the upstream adaptive count rule with alpha 4 and a 20% history cap. The first two layers use full CPU recall, and the remaining 30 use sparse recall.

Timed runs replay selections and output histories recorded during dense-reference generation. Selection is still recomputed and included in timing. This keeps recall demand matched even when small numerical differences could change the next output. Numerical agreement between the two recall paths does not establish dense-model accuracy or free-generation quality of the shared selector.

## Memory and page reuse

The default page size is 16, the coverage threshold is 0.6 and eviction uses global FIFO. At least ten still-needed entries must qualify a page for reuse. The configured threshold is distinct from the measured GPU page-hit ratio.

The 25% GPU KV budget is relative to the initial full KV, not GPU capacity. At batch size 8, the full KV is 7,680 MiB and the budget is 1,920 MiB.

| Allocation | MiB |
| --- | ---: |
| Native KV pages | 144 |
| Partial keys | 750 |
| Shared temporary workspace | 52 |
| GPU hot-page pool | 974 |

The hot pool holds 3,896 pages. Fixed allocations total 946 MiB, exceeding the 768 MiB available at 10%, so that sensitivity point is infeasible. Model weights, selector projection weights and temporary model activations are outside this KV budget. The paper's request-aware arbitration and fairness settings are not reconstructed by global FIFO.

Without aggregation, recall uses Ordered pages. Without hot page reuse, OP groupings remain but their KV must be transferred again. Full prefetch moves whole source pages, accepts OP pages with any selected entry and retains selected-token masking. It is not dense attention. All ablations disable transfer coalescing, while the main series enables it.

## Timing and profiling

Loading and prefill are excluded. Prefill generates the first output, leaving 127 timed tokens per request. Each batch has two clean repeats with rotated run order. Throughput pools timed tokens and elapsed seconds. Layer-hit measurements discard 28 warmup steps and retain 99 calls, compared with the paper's stated 100.

Profiles use separate instrumented runs. KV selection includes dispatch and synchronization, page retrieval covers page planning, aggregation measures native CPU aggregation, and block movement measures GPU copy service. CPU and GPU scopes overlap, so their durations do not add to decode latency. A cheaper selection stage could improve overall performance and potentially increase the relative benefit of recall savings.

The implementation uses CPU page management around vLLM's existing execution. It includes native routines and PagedAttention support, with room for closer engine integration and further kernel-level optimization.
