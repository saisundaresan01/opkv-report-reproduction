import pytest

from opkv_reproduction.budget import kv_capacity


def spec(**changes):
    values = dict(
        batch_size=2,
        prompt_tokens=1920,
        max_context=2048,
        layers=32,
        heads=32,
        head_dim=128,
        native_blocks=16,
    )
    values.update(changes)
    return kv_capacity(**values)


def test_budget_accounts_for_every_persistent_kv_pool_and_rounds_down():
    capacity = spec()
    assert capacity.original_bytes == 2 * 1920 * 32 * 2 * 32 * 128 * 2
    assert capacity.partial_key_bytes == 2 * 2048 * 30 * 32 * 25 * 2
    assert capacity.native_bytes == 16 * 16 * 32 * 2 * 32 * 128 * 2
    assert capacity.allocated_bound_bytes <= capacity.budget_bytes
    assert capacity.allocated_bound_bytes + capacity.page_bytes > capacity.budget_bytes
    assert capacity.scratch_pages == 128


@pytest.mark.parametrize("batch", [2, 4, 6, 8, 10])
def test_target_batch_sweep_fits_budget(batch):
    capacity = spec(batch_size=batch, native_blocks=max(16, 4 * batch + 2))
    assert capacity.hot_pages > 0
    assert capacity.allocated_bound_bytes <= capacity.budget_bytes


@pytest.mark.parametrize("block_size", [8, 16, 32])
def test_page_size_changes_keep_the_full_context_scratch_capacity(block_size):
    capacity = spec(block_size=block_size, native_blocks=10)
    assert capacity.scratch_pages * block_size == 2048
    assert capacity.scratch_pages * capacity.page_bytes == 2 * 2048 * 32 * 128 * 2
    assert capacity.allocated_bound_bytes <= capacity.budget_bytes
    assert capacity.allocated_bound_bytes + capacity.page_bytes > capacity.budget_bytes


@pytest.mark.parametrize(
    "changes",
    [
        {"fraction": 0.01},
        {"fraction": 0},
        {"fraction": float("nan")},
        {"prompt_tokens": 3000},
        {"batch_size": 0},
        {"partial_ratio": 0.001},
    ],
)
def test_invalid_or_insufficient_budget_fails(changes):
    with pytest.raises(ValueError):
        spec(**changes)


def test_batch_scratch_is_shared_with_full_layers_and_charged_to_hot_allowance():
    for batch, expected in ((2, 128), (8, 208)):
        normal = spec(batch_size=batch)
        grouped = spec(batch_size=batch, concurrent_recall_tokens=409)
        assert grouped.scratch_pages == expected
        assert grouped.hot_pages + expected == normal.hot_pages + normal.scratch_pages
        assert grouped.allocated_bound_bytes == normal.allocated_bound_bytes


def test_reduced_residency_debits_one_full_precision_shared_sketch_row():
    case = spec(batch_size=8, native_blocks=34, fraction=0.1, resident_sketch_layers=10)
    assert case.partial_key_bytes == (8 * 10 + 1) * 2048 * 32 * 25 * 2
    assert case.hot_pages > 0 and case.allocated_bound_bytes <= case.budget_bytes
    assert spec(resident_sketch_layers=30) == spec()
    assert spec(resident_sketch_layers=0).partial_key_bytes == 2048 * 32 * 25 * 2
    for invalid in (-1, 31, 1.5):
        with pytest.raises(ValueError):
            spec(resident_sketch_layers=invalid)


def test_full_layer_residency_charges_whole_context_and_preserves_total_cap():
    args = dict(batch_size=8, native_blocks=34, concurrent_recall_tokens=409)
    normal = spec(**args)
    resident = spec(**args, keep_full_layers=True)
    assert resident.resident_full_bytes == 2 * 8 * 128 * normal.page_bytes
    assert normal.hot_pages - resident.hot_pages == 2 * 8 * 128
    assert normal.allocated_bound_bytes == resident.allocated_bound_bytes


def test_window_reservation_includes_spilled_layers_and_limits_hot_pages():
    case = spec(partial_ratio=0.3, resident_sketch_layers=8, query_history_tokens=15)
    assert case.query_history_bytes == 2 * 30 * 15 * 32 * 38 * 2
    assert (
        case.allocated_bound_bytes
        <= case.budget_bytes
        < case.allocated_bound_bytes + case.page_bytes
    )
    assert case.hot_pages < spec(partial_ratio=0.3, resident_sketch_layers=8).hot_pages


def test_single_dense_reserve_is_half_of_legacy_both_and_reduces_hot_pages():
    case = spec(keep_full_layers=1)
    both = spec(keep_full_layers=True)
    assert case.resident_full_bytes * 2 == both.resident_full_bytes
    assert spec().hot_pages - case.hot_pages == case.hot_pages - both.hot_pages
    for invalid in (-1, 3, "1"):
        with pytest.raises(ValueError):
            spec(keep_full_layers=invalid)
