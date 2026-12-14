import random

import pytest

from opkv_reproduction.eviction import RequestHitRateEvictor, global_victim


def test_global_mru_respects_protected_pages_and_fifo_remains_default():
    resident = {"old": 1, "middle": 2, "new": 3}
    assert global_victim(resident, set()) == "old"
    assert global_victim(resident, set(), newest_first=True) == "new"
    assert global_victim(resident, {"new"}, newest_first=True) == "middle"
    assert global_victim(resident, set(resident), newest_first=True) is None


def test_request_priority_overrides_global_age_and_observes_all_its_layers():
    policy = RequestHitRateEvictor(capacity=4, fair_share_fraction=0)
    policy.observe("high", gpu_hits=9, recalled_pages=10)
    policy.observe("low", gpu_hits=1, recalled_pages=10)
    policy.admit(("high-layer2", 0), "high")
    policy.admit(("low-layer2", 1), "low")
    policy.admit(("low-layer3", 2), "low")
    assert policy.victim(set()) == ("low-layer2", 1)
    policy.observe("low", gpu_hits=90, recalled_pages=90)
    assert policy.victim(set()) == ("high-layer2", 0)


def test_equal_hit_fractions_use_fifo_and_hits_do_not_refresh_admission():
    policy = RequestHitRateEvictor(capacity=4, fair_share_fraction=0)
    policy.observe("one", gpu_hits=1, recalled_pages=3)
    policy.observe("two", gpu_hits=2, recalled_pages=6)
    policy.admit("oldest", "one")
    policy.admit("second", "two")
    policy.observe("one", gpu_hits=1, recalled_pages=3)
    assert policy.victim(set()) == "oldest"
    assert policy.victim({"oldest"}) == "second"


def test_soft_floor_prevents_starvation_but_protected_working_set_can_relax_it():
    policy = RequestHitRateEvictor(capacity=4, fair_share_fraction=0.5)
    policy.observe("low", gpu_hits=0, recalled_pages=10)
    policy.observe("high", gpu_hits=9, recalled_pages=10)
    policy.admit("low0", "low")
    for i in range(3):
        policy.admit(f"high{i}", "high")
    assert policy.resident_floor == 1
    assert policy.victim(set()) == "high0"
    assert policy.victim({"high0", "high1", "high2"}) == "low0"
    assert policy.fairness_relaxations == 1
    with pytest.raises(RuntimeError, match="unprotected"):
        policy.victim(set(policy.page_requests))


def test_request_lifecycle_changes_floor_without_losing_other_pages_or_history():
    policy = RequestHitRateEvictor(capacity=8, fair_share_fraction=0.5)
    policy.observe("first", gpu_hits=1, recalled_pages=2)
    policy.admit("first-page", "first")
    assert policy.resident_floor == 4
    policy.register("second")
    policy.admit("second-page", "second")
    assert policy.resident_floor == 2
    assert policy.discard("first-page")
    assert not policy.discard("first-page")
    policy.retire("first")
    assert policy.resident_floor == 4
    assert policy.page_requests == {"second-page": "second"}
    policy.clear_pages()
    assert not policy.page_requests and not policy.requests["second"].pages
    policy.observe("second", gpu_hits=1, recalled_pages=3)
    policy.clear_pages()
    assert policy.requests["second"].hits == 1
    assert policy.requests["second"].recalled == 3
    policy.retire("second")
    policy.retire("missing")
    assert not policy.requests and policy.resident_floor == 0
    policy.clear()
    assert policy.ordinal == policy.fairness_relaxations == 0


@pytest.mark.parametrize("seed", range(10))
def test_randomized_victims_match_slow_independent_request_oracle(seed):
    rng = random.Random(seed)
    policy = RequestHitRateEvictor(capacity=16, fair_share_fraction=0.5)
    observations = {}
    residents = {}
    next_id = 0
    for request in range(4):
        policy.register(request)
        observations[request] = [0, 0]
    for _ in range(200):
        request = rng.randrange(4)
        recalled = rng.randrange(1, 20)
        hits = rng.randrange(recalled + 1)
        policy.observe(request, gpu_hits=hits, recalled_pages=recalled)
        observations[request][0] += hits
        observations[request][1] += recalled
        if len(residents) == 16:
            protected = set(rng.sample(list(residents), rng.randrange(16)))
            candidates = [key for key in residents if key not in protected]
            floor = 2
            eligible = [
                key
                for key in candidates
                if list(residents.values()).count(residents[key]) > floor
            ] or candidates
            # Fractions give an independent exact ordering oracle.
            from fractions import Fraction

            expected = min(
                eligible,
                key=lambda key: (
                    Fraction(*observations[residents[key]]),
                    key,
                ),
            )
            actual = policy.victim(protected)
            assert actual == expected
            policy.discard(actual)
            del residents[actual]
        policy.admit(next_id, request)
        residents[next_id] = request
        next_id += 1
        assert policy.page_requests == residents


@pytest.mark.parametrize("capacity", [0, -1, 1.0, True])
def test_rejects_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        RequestHitRateEvictor(capacity=capacity)


@pytest.mark.parametrize("fraction", [-0.1, 1.1, float("inf"), float("nan")])
def test_rejects_invalid_fair_share(fraction):
    with pytest.raises(ValueError):
        RequestHitRateEvictor(capacity=4, fair_share_fraction=fraction)


@pytest.mark.parametrize("hits,recalled", [(-1, 2), (3, 2), (1.0, 2), (True, 2)])
def test_rejects_invalid_page_observations(hits, recalled):
    policy = RequestHitRateEvictor(capacity=1)
    with pytest.raises(ValueError):
        policy.observe("request", gpu_hits=hits, recalled_pages=recalled)


def test_rejects_duplicate_and_over_capacity_admissions():
    policy = RequestHitRateEvictor(capacity=1)
    policy.admit("page", "request")
    with pytest.raises(ValueError):
        policy.admit("page", "other")
    with pytest.raises(RuntimeError):
        policy.admit("other-page", "other")
