from opkv_reproduction.profile_modes import active_overlap_profile_allowed


def test_active_overlap_fixed_trace_allows_single_kineto_diagnostic():
    assert active_overlap_profile_allowed(
        compare_active_page_leases=True,
        profile_mode="1",
        force_reference=True,
        has_reference_trace=True,
        repeats=1,
        verify=False,
    )


def test_active_overlap_profile_rejects_timing_or_unfixed_comparisons():
    base = dict(
        compare_active_page_leases=True,
        profile_mode="1",
        force_reference=True,
        has_reference_trace=True,
        repeats=1,
        verify=False,
    )
    for changes in (
        {"compare_active_page_leases": False},
        {"profile_mode": "host"},
        {"force_reference": False},
        {"has_reference_trace": False},
        {"repeats": 3},
        {"verify": True},
    ):
        assert not active_overlap_profile_allowed(**(base | changes))
