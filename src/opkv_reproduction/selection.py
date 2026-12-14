"""NumPy oracle for the official InfiniGen speedup selector's count rule.

Inputs are partial attention logits with scaling already incorporated. This is
not the unspecified OPKV head-to-layer aggregation or the full rehearsal path.
"""

import numpy as np


def select_per_head(scores: np.ndarray, *, alpha: float, max_num_kv: int) -> np.ndarray:
    """Return [batch, head, k] token indices using the speedup code's rule.

    Count logits strictly above (head maximum - alpha), average counts across
    batch AND heads, truncate to integer and cap. Select that many top logits
    independently per head. Ties use ascending token ID for determinism; torch's
    topk tie order is unspecified, so tie-ID parity is not promised.
    """
    scores = np.asarray(scores)
    if scores.ndim != 3 or any(d == 0 for d in scores.shape):
        raise ValueError("scores must have nonempty [batch, heads, tokens] shape")
    if scores.dtype not in (np.float16, np.float32, np.float64):
        raise ValueError("scores must use float16, float32 or float64")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite; pass only valid causal history")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    if type(max_num_kv) is not int or max_num_kv < 1:
        raise ValueError("max_num_kv must be a positive integer")
    counts = (scores > scores.max(axis=-1, keepdims=True) - alpha).sum(axis=-1)
    # Upstream sum/mean return the logits dtype. In FP16, 99.96875 rounds
    # to 100 before int(), whereas an unrounded mathematical mean gives 99.
    counts = counts.astype(scores.dtype)
    mean = np.asarray(counts.astype(np.float64).mean(), dtype=scores.dtype).item()
    k = min(int(mean), max_num_kv)
    return np.argsort(-scores, axis=-1, kind="stable")[..., :k]


def select_per_layer(
    scores: np.ndarray,
    *,
    alpha: float,
    max_num_kv: int,
    head_weights: np.ndarray,
    score_space: str = "logits",
) -> np.ndarray:
    """Explicit OPKV adaptation assumption: weighted scores with matched count.

    Preserve the upstream per-head selector's shared recall count, but rank the
    weighted mean of partial logits once per request. Callers must supply weights;
    uniform weights are a documented fallback, not the paper's unknown formula.
    Optionally normalize each head with softmax before aggregation. Both choices
    are reproduction candidates. Accumulate in float32 (float64 for float64 inputs).
    """
    scores = np.asarray(scores)
    k = select_per_head(scores, alpha=alpha, max_num_kv=max_num_kv).shape[-1]
    weights = np.asarray(head_weights, dtype=np.float64)
    if weights.shape != (scores.shape[1],):
        raise ValueError("one head weight is required for each attention head")
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError(
            "head weights must be finite, nonnegative and have positive sum"
        )
    dtype = np.float64 if scores.dtype == np.float64 else np.float32
    normalized = (weights / weights.sum()).astype(dtype)
    values = scores.astype(dtype)
    if score_space == "probabilities":
        values = np.exp(values - values.max(axis=-1, keepdims=True))
        values /= values.sum(axis=-1, keepdims=True)
    elif score_space != "logits":
        raise ValueError("score_space must be logits or probabilities")
    combined = np.einsum("bht,h->bt", values, normalized)
    return np.argsort(-combined, axis=-1, kind="stable")[..., :k]
