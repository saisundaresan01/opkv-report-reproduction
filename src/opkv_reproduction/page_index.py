"""Vectorized candidate filtering with reference-equivalent greedy retrieval."""

from math import ceil

import numpy as np

from .recall import Page, RecallPlan


class PageIndex:
    def __init__(self, *, capacity, block_size):
        if (
            type(capacity) is not int
            or capacity < 1
            or type(block_size) is not int
            or block_size < 1
        ):
            raise ValueError("positive index capacities are required")
        self.capacity, self.block_size = capacity, block_size
        self.tokens = np.full((capacity, block_size), -1, dtype=np.int64)
        self.entries = [None] * capacity
        self.start, self.count = 0, 0

    def __iter__(self):
        for i in range(self.count):
            yield self.entries[(self.start + i) % self.capacity]

    def pop_oldest(self):
        if not self.count:
            raise IndexError("empty page index")
        first = self.entries[self.start]
        self.entries[self.start] = None
        self.start = (self.start + 1) % self.capacity
        self.count -= 1
        return first

    def append_growing(self, page, limit):
        """Global arbitration controls expiration. Grow local metadata on demand."""
        if self.count == self.capacity:
            size = min(limit, 2 * self.capacity)
            if size <= self.count:
                raise RuntimeError("global CPU partition failed to make room")
            positions = (self.start + np.arange(self.count)) % self.capacity
            tokens = np.full((size, self.block_size), -1, dtype=self.tokens.dtype)
            tokens[: self.count] = self.tokens[positions]
            self.entries = list(self) + [None] * (size - self.count)
            self.tokens, self.start, self.capacity = tokens, 0, size
        self.append(page)

    def append(self, page):
        if not 0 < len(page.tokens) <= self.block_size or len(set(page.tokens)) != len(
            page.tokens
        ):
            raise ValueError("invalid immutable page")
        if any(type(t) is not int or t < 0 for t in page.tokens):
            raise ValueError("page token IDs must be nonnegative integers")
        if self.count == self.capacity:
            position = self.start
            expired = self.entries[position]
            self.start = (self.start + 1) % self.capacity
        else:
            position = (self.start + self.count) % self.capacity
            self.count += 1
            expired = None
        self.entries[position] = page
        self.tokens[position].fill(-1)
        self.tokens[position, : len(page.tokens)] = page.tokens
        return expired

    def plan(self, selected, *, token_count, threshold_ratio, is_gpu):
        """Trust stored immutable metadata; validate only at insertion.

        GPU candidates precede CPU candidates, preserving FIFO order within each
        tier. The prefilter uses the original selected set; the greedy pass tests
        remaining coverage again, exactly as Algorithm 1 and the CPU oracle do.
        """
        if not 0 < threshold_ratio <= 1:
            raise ValueError("threshold ratio must be in (0,1]")
        remaining = np.zeros(token_count + 1, dtype=np.bool_)
        remaining[selected] = True
        positions = (self.start + np.arange(self.count)) % self.capacity
        threshold = ceil(threshold_ratio * self.block_size)
        counts = remaining[self.tokens[positions]].sum(axis=1)
        candidates = [
            self.entries[positions[i]] for i in np.flatnonzero(counts >= threshold)
        ]
        gpu, cpu = [], []
        for page in candidates:
            (gpu if is_gpu(page.page_id) else cpu).append(page)
        reused, masks = [], []
        for page in gpu + cpu:
            tokens = np.asarray(page.tokens)
            matched = remaining[tokens]
            if int(matched.sum()) < threshold:
                continue
            reused.append(
                Page(
                    page.page_id, page.tokens, "gpu" if is_gpu(page.page_id) else "cpu"
                )
            )
            masks.append(tuple(matched.tolist()))
            remaining[tokens] = False
        missing = np.flatnonzero(remaining[:-1]).tolist()
        aggregated = tuple(
            tuple(missing[i : i + self.block_size])
            for i in range(0, len(missing), self.block_size)
        )
        return RecallPlan(tuple(reused), tuple(masks), aggregated)
