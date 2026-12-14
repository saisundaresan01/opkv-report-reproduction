"""Fixed-cohort batched linear projections with each request's original weights."""

import torch


class BatchedSelector:
    def __init__(self):
        self.layers = {}

    def prepare(self, layer, owners, states, storage):
        if layer in self.layers:
            raise ValueError("batched selector requires one fixed prefill cohort")
        owners = tuple(owners)
        rows = [states[owner, layer] for owner in owners]
        if len({tuple(row[2].shape) for row in rows}) != 1:
            raise ValueError("batched selector needs equal prompt lengths")
        length, heads, dim = rows[0][2].shape
        q = torch.stack([row[0] for row in rows])
        k = torch.stack([row[1] for row in rows])
        cache = torch.empty(
            len(owners), heads, 2048, dim, device=q.device, dtype=q.dtype
        )
        for i, owner in enumerate(owners):
            target = cache[i].transpose(0, 1)
            target[:length].copy_(rows[i][2])
            storage[owner, layer] = target
            states[owner, layer] = q[i], k[i], target[:length]
        self.layers[layer] = owners, q, k, cache

    def project(self, layer, owners, augmented, *, query):
        expected, q, k, _ = self.layers[layer]
        if tuple(owners) != expected:
            raise ValueError("batched selector cohort changed")
        return torch.bmm(
            q if query else k, augmented.reshape(len(owners), -1, 1)
        ).squeeze(-1)

    def scores(self, layer, owners, augmented, length):
        query = self.project(layer, owners, augmented, query=True)
        _, _, _, cache = self.layers[layer]
        batch, heads, capacity, dim = cache.shape
        return torch.bmm(
            query.reshape(batch * heads, 1, dim),
            cache.reshape(batch * heads, capacity, dim)[:, :length].transpose(1, 2),
        ).view(batch, heads, length)

    def clear(self):
        self.layers.clear()
