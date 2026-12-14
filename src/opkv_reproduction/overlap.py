"""Wall-time intersections of correlated Kineto device events, in microseconds."""

from bisect import bisect_right
from collections import defaultdict


def union(intervals):
    result = []
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError("negative event duration")
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def intersection_us(first, second):
    a, b = union(first), union(second)
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        total += max(0.0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def expected_plane_sizes(rows, *, batch, capacity, coalesce, plane_bytes):
    """Replay row packing and bounded flushes in device-stream order."""
    if len(rows) % batch:
        raise ValueError("partial batch in transfer trace")
    sizes = []
    for start in range(0, len(rows), batch):
        used = 0
        for pages in rows[start : start + batch]:
            if not 0 <= pages <= capacity:
                raise ValueError("predicted row exceeds upload stage")
            if used and (not coalesce or used + pages > capacity):
                sizes.extend([used * plane_bytes] * 2)
                used = 0
            used += pages
        if used:
            sizes.extend([used * plane_bytes] * 2)
    return sizes


def device_overlap(events, plane_bytes, *, worker_plane_sizes=None):
    """Link GPU events to their CPU launch via CUPTI correlation, then find
    the enclosing CPU range on that thread. Ranges of each name are disjoint.
    """
    scopes = defaultdict(list)
    runtime = {}
    for e in events:
        if e["ph"] != "X":
            continue
        if e.get("cat") == "user_annotation" and e["name"].startswith("opkv."):
            scopes[e["pid"], e["tid"], e["name"]].append((e["ts"], e["ts"] + e["dur"]))
        elif (
            e.get("cat") in ("cuda_runtime", "cuda_driver")
            and "correlation" in e["args"]
        ):
            runtime[e["args"]["correlation"]] = e
    for intervals in scopes.values():
        intervals.sort()

    def inside(launch, name):
        intervals = scopes.get((launch["pid"], launch["tid"], name), [])
        time = launch["ts"]
        i = bisect_right(intervals, (time, float("inf"))) - 1
        return i >= 0 and time < intervals[i][1]

    copies, kernels, ffn, attention = [], [], [], []
    worker_events, worker_lanes, main_streams = [], set(), set()
    compute_threads = {
        (pid, tid) for pid, tid, name in scopes if name == "opkv.ffn_projection"
    }
    transfer_bytes = 0
    streams = set()
    devices = set()
    for e in events:
        if e["ph"] != "X" or e.get("cat") not in ("gpu_memcpy", "kernel"):
            continue
        args = e["args"]
        launch = runtime.get(args.get("correlation"))
        interval = (e["ts"], e["ts"] + e["dur"])
        devices.add(args["device"])
        if e["cat"] == "kernel":
            kernels.append(interval)
            if launch:
                if inside(launch, "opkv.ffn_projection"):
                    ffn.append(interval)
                if inside(launch, "opkv.sparse_attention"):
                    attention.append(interval)
        elif (
            e["name"].startswith("Memcpy HtoD")
            and args["bytes"] >= plane_bytes
            and args["bytes"] % plane_bytes == 0
        ):
            if not launch:
                raise ValueError("missing CUDA launch for page-sized H2D")
            annotated = any(
                inside(launch, name)
                for name in ("opkv.transfer_total", "opkv.cpu_recall_total")
            )
            thread = (launch["pid"], launch["tid"])
            if worker_plane_sizes is not None and thread not in compute_threads:
                if launch["name"] != "cudaMemcpyAsync":
                    raise ValueError("unexpected worker CUDA copy API")
                worker_events.append((interval, args["bytes"]))
                worker_lanes.add((*thread, args["stream"]))
            elif annotated:
                main_streams.add(args["stream"])
            else:
                raise ValueError("unattributed page-sized H2D transfer")
            copies.append(interval)
            streams.add(args["stream"])
            transfer_bytes += args["bytes"]
    if len(devices) != 1 or not copies or not kernels:
        raise ValueError("expected a single GPU with both payload and kernel events")
    has_labels = any(name == "opkv.ffn_projection" for _, _, name in scopes)
    if has_labels and not ffn:
        raise ValueError("FFN annotations did not resolve to device kernels")
    has_attention_label = any(name == "opkv.sparse_attention" for _, _, name in scopes)
    if has_attention_label and not attention:
        raise ValueError(
            "sparse-attention annotations did not resolve to device kernels"
        )
    worker_counts = {}
    if worker_plane_sizes is not None:
        if len(compute_threads) != 1 or len(worker_lanes) != 1:
            raise ValueError("ambiguous compute/worker thread attribution")
        pid, tid, stream = worker_lanes.pop()
        ordered = sorted(worker_events)
        if (
            stream in main_streams
            or [size for _, size in ordered] != worker_plane_sizes
        ):
            raise ValueError(
                "worker stream differs from replayed sequence of K/V plane sizes"
            )
        sparse = [interval for interval, _ in ordered]
        worker_counts = dict(
            worker_tid=tid,
            worker_pid=pid,
            worker_stream=stream,
            worker_payload_events=len(sparse),
            worker_payload_bytes=sum(worker_plane_sizes),
            worker_h2d_union_us=sum(b - a for a, b in union(sparse)),
            worker_concurrent_kernel_us=intersection_us(sparse, kernels),
            worker_concurrent_attention_us=intersection_us(sparse, attention),
            worker_concurrent_ffn_us=intersection_us(sparse, ffn),
        )
    return dict(
        **worker_counts,
        kv_h2d_events=len(copies),
        kv_h2d_bytes=transfer_bytes,
        h2d_streams=sorted(streams),
        h2d_union_us=sum(b - a for a, b in union(copies)),
        concurrent_kernel_us=intersection_us(copies, kernels),
        concurrent_ffn_us=intersection_us(copies, ffn) if has_labels else None,
        concurrent_attention_us=(
            intersection_us(copies, attention) if has_attention_label else None
        ),
        ffn_kernel_events=len(ffn) if has_labels else None,
    )
