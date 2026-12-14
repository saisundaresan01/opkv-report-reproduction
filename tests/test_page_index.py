import random

import pytest

from opkv_reproduction.page_index import PageIndex
from opkv_reproduction.recall import Page, plan_recall


@pytest.mark.parametrize("seed", range(20))
def test_index_matches_reference_with_wraparound_and_changing_gpu_residency(seed):
    rng = random.Random(seed)
    size = rng.choice([8, 16, 32])
    index = PageIndex(capacity=12, block_size=size)
    pages = []
    for step in range(100):
        if rng.random() < 0.8:
            page = Page(step, tuple(rng.sample(range(128), rng.randint(1, size))))
            expired = index.append(page)
            pages.append(page)
            expected = pages.pop(0) if len(pages) > 12 else None
            assert expired == expected
        assert list(index) == pages
        gpu = {p.page_id for p in pages if rng.random() < 0.5}
        selected = rng.sample(range(128), rng.randint(0, 128))
        ratio = rng.choice([0.5, 0.6, 0.8, 1.0])
        reference = plan_recall(
            selected,
            [
                Page(p.page_id, p.tokens, "gpu" if p.page_id in gpu else "cpu")
                for p in pages
            ],
            block_size=size,
            threshold_ratio=ratio,
        )
        actual = index.plan(
            selected, token_count=128, threshold_ratio=ratio, is_gpu=gpu.__contains__
        )
        assert actual == reference
