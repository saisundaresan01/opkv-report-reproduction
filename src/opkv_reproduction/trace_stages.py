"""Inclusive CPU stage durations directly from selected Chrome annotations."""


def summarize_trace_stages(events):
    result = {}
    for event in events:
        if (
            event.get("ph") != "X"
            or event.get("cat") != "user_annotation"
            or not event["name"].startswith("opkv.")
        ):
            continue
        row = result.setdefault(event["name"], dict(calls=0, cpu_total_ms=0.0))
        row["calls"] += 1
        row["cpu_total_ms"] += event["dur"] / 1000
    return result
