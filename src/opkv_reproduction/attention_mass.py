"""Equal-count upper bounds on historical attention mass (current always kept)."""

import numpy as np


def mass_bounds(probabilities, selected):
    """One true attention distribution per head including current in the last column.

    A per-head top-k separately maximizes each head's retained mass. Taking
    top-k of the mean probabilities maximizes mean mass for one shared set.
    These oracle ceilings apply on the supplied trajectory and count only.
    """
    p = np.asarray(probabilities)
    ids = np.asarray(selected)
    if (
        p.ndim != 2
        or min(p.shape) == 0
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(axis=1), 1, atol=1e-5, rtol=0)
    ):
        raise ValueError("expected normalized finite per-head probabilities")
    hist, current = p[:, :-1], p[:, -1].mean(dtype=np.float64)
    k = len(ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or len(np.unique(ids)) != k
        or np.any(ids < 0)
        or np.any(ids >= hist.shape[1])
    ):
        raise ValueError("expected distinct historical indices")
    actual = current + hist[:, ids].sum(dtype=np.float64) / len(p)
    if k:
        mean_probs = hist.mean(axis=0, dtype=np.float64)
        shared = current + np.partition(mean_probs, -k)[-k:].sum()
        per_head = current + np.partition(hist, -k, axis=1)[:, -k:].sum(
            dtype=np.float64
        ) / len(p)
    else:
        shared = per_head = current
    if not (
        -1e-6 <= actual <= shared + 1e-6
        and shared <= per_head + 1e-6
        and per_head <= 1 + 1e-6
    ):
        raise RuntimeError("attention-mass bounds violated")
    return dict(
        actual=float(actual),
        best_shared=float(shared),
        best_per_head=float(per_head),
        current=float(current),
    )
