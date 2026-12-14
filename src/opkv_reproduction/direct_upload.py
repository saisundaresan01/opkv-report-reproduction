"""Pinned H2D copies directly into contiguous hot-page runs on the active stream."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache
def memcpy_async():
    import nvidia.cuda_runtime

    library = Path(nvidia.cuda_runtime.__file__).parent / "lib/libcudart.so.12"
    func = ctypes.CDLL(str(library)).cudaMemcpyAsync
    func.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    func.restype = ctypes.c_int
    return func


def contiguous_runs(transfers):
    runs = []
    for source, target in transfers:
        if (
            runs
            and source == runs[-1][0] + runs[-1][2]
            and target == runs[-1][1] + runs[-1][2]
        ):
            runs[-1][2] += 1
        else:
            runs.append([source, target, 1])
    return runs


def upload_runs(host, arena, runs):
    if (
        not host.is_pinned()
        or not arena.is_cuda
        or host.shape[0] != 2
        or host.dtype != arena.dtype
        or host.stride(1) != arena.stride(1)
    ):
        raise ValueError("incompatible direct upload arenas")
    page_bytes = host.stride(1) * host.element_size()
    host_plane = host.stride(0) * host.element_size()
    gpu_plane = arena.stride(0) * arena.element_size()
    copy = memcpy_async()
    stream = torch.cuda.current_stream(arena.device).cuda_stream
    for source, target, count in runs:
        if (
            min(source, target) < 0
            or count < 1
            or source + count > host.shape[1]
            or target + count > arena.shape[1]
        ):
            raise ValueError("direct upload range outside arena")
        for plane in (0, 1):
            status = copy(
                arena.data_ptr() + plane * gpu_plane + target * page_bytes,
                host.data_ptr() + plane * host_plane + source * page_bytes,
                count * page_bytes,
                1,
                stream,
            )
            if status:
                raise RuntimeError(f"cudaMemcpyAsync failed with CUDA status {status}")
