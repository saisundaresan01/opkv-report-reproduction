import numpy as np
import pytest

from opkv_reproduction.selection import select_per_head


def test_threshold_is_strict_and_count_is_shared_across_batch_and_heads():
    scores = np.array(
        [
            [[10.0, 9.0, 8.0, 0.0], [10.0, 0.0, -1.0, -2.0]],
            [[10.0, 9.0, 8.5, 8.1], [10.0, 9.0, 0.0, -1.0]],
        ]
    )
    # Counts 2, 1, 4, 2 => mean 2.25 => k=2, not per-head threshold sets.
    actual = select_per_head(scores, alpha=2, max_num_kv=4)
    assert actual.shape == (2, 2, 2)
    np.testing.assert_array_equal(actual, [[[0, 1], [0, 1]], [[0, 1], [0, 1]]])


def test_cap_ties_and_dynamic_count():
    scores = np.zeros((1, 2, 8))
    np.testing.assert_array_equal(
        select_per_head(scores, alpha=4, max_num_kv=3), [[[0, 1, 2], [0, 1, 2]]]
    )
    assert select_per_head(scores, alpha=4, max_num_kv=20).shape[-1] == 8
    scores[..., 0] = 10
    assert select_per_head(scores, alpha=4, max_num_kv=20).shape[-1] == 1


@pytest.mark.parametrize(
    "scores,alpha,cap",
    [
        (np.zeros((2, 3)), 4, 3),
        (np.zeros((1, 2, 0)), 4, 3),
        (np.array([[[np.nan]]]), 4, 3),
        (np.zeros((1, 1, 2)), 0, 3),
        (np.zeros((1, 1, 2)), 4, 0),
        (np.zeros((1, 1, 2)), float("inf"), 3),
    ],
)
def test_rejects_invalid_inputs(scores, alpha, cap):
    with pytest.raises(ValueError):
        select_per_head(scores, alpha=alpha, max_num_kv=cap)


def test_half_precision_count_rounding_matches_upstream_tensor_dtype():
    scores = np.zeros((1, 32, 128), dtype=np.float16)
    scores[..., :100] = 10
    scores[:, -1, 99] = 0
    assert select_per_head(scores, alpha=4, max_num_kv=128).shape[-1] == 100
    assert (
        select_per_head(scores.astype(np.float32), alpha=4, max_num_kv=128).shape[-1]
        == 99
    )


def test_explicit_layer_aggregation_preserves_recall_count():
    from opkv_reproduction.selection import select_per_layer

    scores = np.array([[[10.0, 0.0, 1.0], [0.0, 10.0, 2.0]]])
    assert select_per_head(scores, alpha=4, max_num_kv=3).shape[-1] == 1
    np.testing.assert_array_equal(
        select_per_layer(scores, alpha=4, max_num_kv=3, head_weights=[0.2, 0.8]), [[1]]
    )
    # Scaling all weights changes neither normalized weights nor selected IDs.
    np.testing.assert_array_equal(
        select_per_layer(scores, alpha=4, max_num_kv=3, head_weights=[2.0, 8.0]), [[1]]
    )
    with pytest.raises(ValueError):
        select_per_layer(scores, alpha=4, max_num_kv=3, head_weights=[0.0, 0.0])
    with pytest.raises(ValueError):
        select_per_layer(scores, alpha=4, max_num_kv=3, head_weights=[1.0])


def test_probability_aggregation_is_stable_and_shift_invariant():
    from opkv_reproduction.selection import select_per_layer

    scores = np.array([[[1000.0, 999.0, 997.0], [-1000.0, -999.0, -998.0]]])
    kwargs = dict(
        alpha=2, max_num_kv=3, head_weights=[1.0, 1.0], score_space="probabilities"
    )
    actual = select_per_layer(scores, **kwargs)
    shifted = scores + np.array([[[10000.0], [20000.0]]])
    np.testing.assert_array_equal(select_per_layer(shifted, **kwargs), actual)
    assert actual.shape == select_per_head(scores, alpha=2, max_num_kv=3).shape[::2]
