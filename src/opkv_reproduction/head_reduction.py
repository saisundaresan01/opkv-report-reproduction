"""Experimental shared-set reductions with the InfiniGen historical count."""

import torch


def projected_value_weights(values, output_weight):
    """Per-head RMS contribution of centered calibration values through W_out."""
    _, heads, dim = values.shape
    centered = values.transpose(0, 1).float()
    centered = centered - centered.mean(1, keepdim=True)
    blocks = output_weight.reshape(-1, heads, dim).transpose(0, 1).float()
    covariance = centered.transpose(1, 2).bmm(centered) / values.shape[0]
    gram = blocks.transpose(1, 2).bmm(blocks)
    rms = (covariance * gram).sum((1, 2)).clamp_min(0).sqrt()
    if not torch.isfinite(rms).all() or rms.sum().item() == 0:
        raise ValueError("invalid projected value norm on calibration input")
    return rms / rms.sum()


def coverage_selection(probabilities, count):
    """Allocate eight successive groups using inverse covered mass as head weights."""
    heads, tokens = probabilities.shape
    if not 0 <= count <= tokens:
        raise ValueError("selection count outside score width")
    chosen = torch.zeros(tokens, device=probabilities.device, dtype=torch.bool)
    covered = probabilities.new_zeros(heads)
    groups = []
    # One head's initial share of probability mass regularizes the reciprocal.
    group_size = max(1, (count + 7) // 8)
    for start in range(0, count, group_size):
        weighted = (probabilities / (1 / heads + covered[:, None])).sum(0)
        weighted.masked_fill_(chosen, -torch.inf)
        ids = torch.argsort(weighted, descending=True, stable=True)[
            : min(group_size, count - start)
        ]
        chosen[ids] = True
        covered = covered + probabilities[:, ids].sum(1)
        groups.append(ids)
    return (
        torch.cat(groups)
        if groups
        else torch.empty(0, device=probabilities.device, dtype=torch.long)
    )
