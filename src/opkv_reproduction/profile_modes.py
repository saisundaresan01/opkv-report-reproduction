"""Rules for allowing diagnostic profilers in fixed-history comparisons."""


def active_overlap_profile_allowed(
    *,
    compare_active_page_leases,
    profile_mode,
    force_reference,
    has_reference_trace,
    repeats,
    verify,
):
    """Permit only the single-pass fixed-trace lease timeline diagnostic.

    Kineto distorts wall-clock timing, so its result must never be treated as a
    throughput comparison. The active-page experiment uses it to correlate
    the worker's H2D copies with attention kernels after a separate unprofiled
    timing run.
    """
    return (
        compare_active_page_leases
        and profile_mode == "1"
        and force_reference
        and has_reference_trace
        and repeats == 1
        and not verify
    )
