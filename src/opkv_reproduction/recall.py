"""CPU oracle for Algorithm 1 and residual object aggregation (OPKV §3.3)."""

from dataclasses import dataclass
from math import ceil
from typing import Iterable, Literal


@dataclass(frozen=True)
class Page:
    page_id: int
    tokens: tuple[int, ...]
    tier: Literal["gpu", "cpu"] = "gpu"


@dataclass(frozen=True)
class RecallPlan:
    reused_pages: tuple[Page, ...]
    # True means attend to this slot. Padding is absent from the logical plan.
    reused_masks: tuple[tuple[bool, ...], ...]
    aggregated_tokens: tuple[tuple[int, ...], ...]

    @property
    def active_tokens(self) -> tuple[int, ...]:
        reused = tuple(
            token
            for page, mask in zip(self.reused_pages, self.reused_masks)
            for token, keep in zip(page.tokens, mask)
            if keep
        )
        return reused + tuple(t for page in self.aggregated_tokens for t in page)


def plan_recall(
    selected: Iterable[int],
    pages: Iterable[Page],
    *,
    block_size: int = 16,
    threshold_ratio: float = 0.6,
    strict_selection: bool = True,
) -> RecallPlan:
    """Reuse qualifying OP pages, then pack uncovered tokens into new pages.

    GPU pages precede CPU pages; input order breaks ties within a tier. A page
    must cover ceil(ratio * block_size) *remaining* selected tokens. Strict mode
    masks both duplicate and unselected slots, preserving selector semantics.
    Non-strict mode implements the paper's duplicate-only masking alternative.
    Selected IDs have set semantics. Residual aggregation uses ascending IDs.
    """
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    if not 0 < threshold_ratio <= 1:
        raise ValueError("threshold_ratio must be in (0, 1]")
    selected = set(selected)
    pages = tuple(pages)
    if any(type(t) is not int or t < 0 for t in selected):
        raise ValueError("selected tokens must be nonnegative integer IDs")
    if len({p.page_id for p in pages}) != len(pages):
        raise ValueError("page IDs must be unique within this request/layer")
    for page in pages:
        if page.tier not in ("gpu", "cpu"):
            raise ValueError("page tier must be gpu or cpu")
        if not 0 < len(page.tokens) <= block_size:
            raise ValueError("pages must contain 1..block_size valid tokens")
        if any(type(t) is not int or t < 0 for t in page.tokens):
            raise ValueError("page tokens must be nonnegative integer IDs")
        if len(set(page.tokens)) != len(page.tokens):
            raise ValueError("tokens within a page must be unique")

    remaining = selected.copy()
    recalled: set[int] = set()
    reused, masks = [], []
    threshold = ceil(threshold_ratio * block_size)
    for page in sorted(pages, key=lambda p: p.tier != "gpu"):
        tokens = set(page.tokens)
        if len(remaining & tokens) < threshold:
            continue
        reused.append(page)
        masks.append(
            tuple(
                t not in recalled and (not strict_selection or t in selected)
                for t in page.tokens
            )
        )
        remaining -= tokens
        recalled |= tokens
    missing = sorted(remaining)
    aggregated = tuple(
        tuple(missing[i : i + block_size]) for i in range(0, len(missing), block_size)
    )
    return RecallPlan(tuple(reused), tuple(masks), aggregated)
