"""Optional FP16 CPU gather into the two paged KV planes."""

import ctypes
from functools import lru_cache

import torch


@lru_cache
def load_packer(path):
    func = ctypes.CDLL(path).opkv_pack
    ptr = ctypes.c_void_p
    func.argtypes = [ptr, ptr, ptr, *([ctypes.c_int] * 5), ptr, ptr]
    func.restype = ctypes.c_int
    return func


def pack(func, keys, values, ids, destination, block):
    history, heads, dim = keys.shape
    n = ids.numel()
    pages = (n + block - 1) // block
    if (
        keys.device.type != "cpu"
        or values.device != keys.device
        or destination.device != keys.device
        or ids.device != keys.device
        or keys.dtype != torch.float16
        or keys.dtype != values.dtype
        or destination.dtype != keys.dtype
        or ids.dtype != torch.int64
        or values.shape != keys.shape
        or not keys.is_contiguous()
        or not values.is_contiguous()
        or ids.ndim != 1
        or not ids.is_contiguous()
        or not n
        or dim % 8
        or destination.shape != (2, pages, block * heads * dim)
        or not destination[0].is_contiguous()
        or not destination[1].is_contiguous()
    ):
        raise ValueError("invalid FP16 host pack layout")
    if func(
        keys.data_ptr(),
        values.data_ptr(),
        ids.data_ptr(),
        n,
        history,
        heads,
        dim,
        block,
        destination[0].data_ptr(),
        destination[1].data_ptr(),
    ):
        raise ValueError("invalid host pack block size or canonical token index")
    return destination.numel() * destination.element_size()
