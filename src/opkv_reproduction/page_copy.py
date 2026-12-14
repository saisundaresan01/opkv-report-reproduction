"""Scatter staged native page bytes into the hot region on one CUDA stream."""

import triton
import triton.language as tl


@triton.jit
def _scatter(
    ARENA,
    MAPPING,
    PLANE_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    ELEMENTS: tl.constexpr,
    TILE: tl.constexpr,
):
    row, plane, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    source = tl.load(MAPPING + row * 2)
    destination = tl.load(MAPPING + row * 2 + 1)
    offset = tile * TILE + tl.arange(0, TILE)
    values = tl.load(
        ARENA + plane * PLANE_STRIDE + source * PAGE_STRIDE + offset,
        offset < ELEMENTS,
        0,
    )
    tl.store(
        ARENA + plane * PLANE_STRIDE + destination * PAGE_STRIDE + offset,
        values,
        offset < ELEMENTS,
    )


def scatter_pages(arena, mapping):
    _scatter[(mapping.shape[0], 2, triton.cdiv(arena.shape[2], 512))](
        arena, mapping, arena.stride(0), arena.stride(1), arena.shape[2], 512
    )


@triton.jit
def _gather_slots(
    K,
    V,
    M,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SIZE: tl.constexpr,
    PACK: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    src, dst = tl.load(M + row * 2), tl.load(M + row * 2 + 1)
    d = tl.arange(0, WIDTH)
    src_base = (src // SIZE * HEADS + head) * DIM * SIZE
    dst_base = (dst // SIZE * HEADS + head) * DIM * SIZE
    key_dim = (d // PACK) * SIZE * PACK + d % PACK
    k = tl.load(K + src_base + key_dim + (src % SIZE) * PACK, d < DIM, 0)
    v = tl.load(V + src_base + d * SIZE + src % SIZE, d < DIM, 0)
    tl.store(K + dst_base + key_dim + (dst % SIZE) * PACK, k, d < DIM)
    tl.store(V + dst_base + d * SIZE + dst % SIZE, v, d < DIM)


def gather_slots(key_cache, value_cache, mapping):
    """Assemble OP pages from disjoint Ordered sources in native cache layout."""
    _, heads, chunks, size, pack = key_cache.shape
    dim = chunks * pack
    _gather_slots[(len(mapping), heads)](
        key_cache,
        value_cache,
        mapping,
        heads,
        dim,
        size,
        pack,
        triton.next_power_of_2(dim),
    )
