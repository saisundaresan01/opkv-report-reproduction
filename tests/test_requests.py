import pytest

from opkv_reproduction.requests import RequestRegistry


def test_changing_batch_order_keeps_identity_and_retires_finished_requests():
    registry = RequestRegistry()
    registry.begin({"a": [1], "b": [2]}, num_prefills=2)
    step = registry.begin({"b": [2], "a": [1]}, num_prefills=0)
    assert step.decode == (("b", 2), ("a", 1))
    step = registry.begin({"c": [3], "b": [2]}, num_prefills=1, finished=["a"])
    assert step.prefill == (("c", 3),) and step.decode == (("b", 2),)
    assert step.retired == frozenset({("a", 1)})
    assert registry.known == {("c", 3), ("b", 2)}


def test_recompute_resets_state_and_unscheduled_requests_remain_known():
    registry = RequestRegistry()
    registry.begin({"a": [1], "b": [2]}, num_prefills=2)
    step = registry.begin({"b": [2]}, num_prefills=1)
    assert step.retired == frozenset({("b", 2)})
    assert ("a", 1) in registry.known
    assert registry.begin({}, num_prefills=0, finished=["a", "b"]).retired == frozenset(
        {("a", 1), ("b", 2)}
    )


@pytest.mark.parametrize(
    "mapping,prefills,finished",
    [
        ({"a": [1, 1]}, 0, []),
        ({"a": [-1]}, 0, []),
        ({"a": [1]}, 2, []),
        ({"a": [1]}, 0, ["a"]),
    ],
)
def test_invalid_step_does_not_mutate_registry(mapping, prefills, finished):
    registry = RequestRegistry()
    registry.begin({"old": [9]}, num_prefills=1)
    before = registry.known.copy()
    with pytest.raises(ValueError):
        registry.begin(mapping, num_prefills=prefills, finished=finished)
    assert registry.known == before
