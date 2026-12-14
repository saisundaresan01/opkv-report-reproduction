"""Strict OP-first recall followed by sequential Ordered-page retrieval."""

from math import ceil

from .recall import Page, RecallPlan, plan_recall


def plan_mixed_recall(
    selected,
    op_pages,
    *,
    token_count,
    block_size=16,
    threshold_ratio=0.6,
    gpu_ordered=(),
    aggregate=True,
    full_prefetch=False,
):
    """Reuse OP/Ordered coverage, or fetch only Ordered pages without aggregation.

    The full path applies the same full-page threshold to both page types and
    aggregates the residual. The no-aggregation path fetches every Ordered page
    touched by the selection, regardless of threshold, and creates no OP pages.
    Both return masks selecting each requested token exactly once.
    """
    # Validate shared numeric settings even for the threshold-free ablation.
    plan_recall([], [], block_size=block_size, threshold_ratio=threshold_ratio)
    if type(token_count) is not int or token_count < 0:
        raise ValueError("canonical token count must be a nonnegative integer")
    selected = set(selected)
    if any(type(t) is not int or not 0 <= t < token_count for t in selected):
        raise ValueError("selection is outside canonical Ordered storage")
    op_pages = tuple(op_pages)
    if full_prefetch and not aggregate:
        raise ValueError("full prefetch requires OP aggregation")
    if not aggregate and op_pages:
        raise ValueError("no-aggregation recall cannot contain OP pages")
    for page in op_pages:
        if type(page.page_id) is not int or page.page_id < 0:
            raise ValueError("OP IDs must be nonnegative integers")
        if any(type(t) is not int or not 0 <= t < token_count for t in page.tokens):
            raise ValueError("OP tokens are outside canonical Ordered storage")
    gpu_ordered = set(gpu_ordered)
    if any(
        type(i) is not int or not 0 <= i < ceil(token_count / block_size)
        for i in gpu_ordered
    ):
        raise ValueError("GPU Ordered block index is outside canonical storage")
    op_plan = plan_recall(
        selected,
        op_pages,
        block_size=block_size,
        threshold_ratio=1 / block_size if full_prefetch else threshold_ratio,
    )
    return _finish_ordered_pass(
        op_plan,
        token_count=token_count,
        block_size=block_size,
        threshold_ratio=threshold_ratio,
        gpu_ordered=gpu_ordered,
        aggregate=aggregate,
    )


def _finish_ordered_pass(
    op_plan, *, token_count, block_size, threshold_ratio, gpu_ordered, aggregate
):
    """Complete an already validated OP plan, including an indexed OP plan.

    The caller owns immutable OP metadata and monotonic canonical history. The
    public oracle validates arbitrary input; the physical indexed path trusts
    its existing PageIndex instead of revalidating every stored token per query.
    """
    gpu_ordered = set(gpu_ordered)
    remaining = {t for tokens in op_plan.aggregated_tokens for t in tokens}
    ordered = [
        Page(
            -(block + 1),
            tuple(
                range(block * block_size, min((block + 1) * block_size, token_count))
            ),
            "gpu" if block in gpu_ordered else "cpu",
        )
        for block in sorted({t // block_size for t in remaining})
    ]
    if aggregate:
        ordered_plan = plan_recall(
            remaining,
            ordered,
            block_size=block_size,
            threshold_ratio=threshold_ratio,
        )
    else:
        ordered.sort(key=lambda page: page.tier != "gpu")
        ordered_plan = RecallPlan(
            tuple(ordered),
            tuple(tuple(t in remaining for t in page.tokens) for page in ordered),
            (),
        )
    return RecallPlan(
        op_plan.reused_pages + ordered_plan.reused_pages,
        op_plan.reused_masks + ordered_plan.reused_masks,
        ordered_plan.aggregated_tokens,
    )


def direct_ordered_pass(
    op_plan, *, token_count, block_size, threshold_ratio, is_gpu, aggregate
):
    """Group the sorted unique OP residual by arithmetic Ordered block ID.

    Ordered blocks are disjoint. Examining a block's residual count once gives
    its final greedy coverage even when GPU hits precede lower-index CPU hits.
    """
    groups = {}
    for chunk in op_plan.aggregated_tokens:
        for token in chunk:
            groups.setdefault(token // block_size, []).append(token)
    threshold = ceil(block_size * threshold_ratio) if aggregate else 1
    gpu, cpu, residual = [], [], []
    for block, ids in groups.items():
        if len(ids) < threshold:
            residual.extend(ids)
            continue
        first = block * block_size
        tokens = tuple(range(first, min(token_count, first + block_size)))
        mask = [False] * len(tokens)
        for token in ids:
            mask[token - first] = True
        on_gpu = is_gpu(block)
        page = Page(-1 - block, tokens, "gpu" if on_gpu else "cpu")
        (gpu if on_gpu else cpu).append((page, tuple(mask)))
    accepted = gpu + cpu
    return RecallPlan(
        op_plan.reused_pages + tuple(page for page, _ in accepted),
        op_plan.reused_masks + tuple(mask for _, mask in accepted),
        tuple(
            tuple(residual[i : i + block_size])
            for i in range(0, len(residual), block_size)
        ),
    )
