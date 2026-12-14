"""Summarize CPU stage scopes without colliding with CUDA annotation names."""


def summarize_stage_events(events, *, cpu_device):
    """Keep CPU record_function scopes and their correlated device service.

    Kineto also emits CUDA annotation ranges with the same names. Their counts
    and elapsed durations have different meanings and must not replace CPU rows.
    The raw Chrome trace retains those annotations for separate inspection.
    """
    stages = {}
    for event in events:
        if event.device_type != cpu_device or not event.key.startswith("opkv."):
            continue
        if event.key in stages:
            raise ValueError(f"ambiguous duplicate CPU stage: {event.key}")
        stages[event.key] = dict(
            calls=event.count,
            cpu_total_ms=event.cpu_time_total / 1000,
            self_cpu_ms=event.self_cpu_time_total / 1000,
            device_total_ms=event.device_time_total / 1000,
            self_device_ms=event.self_device_time_total / 1000,
        )
    return stages
