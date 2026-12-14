// Gather FP16 payload bits into vLLM V0's K-chunk and V-transposed layouts.
#include <cstdint>
#include <cstring>

template<int Block>
static void pack(const uint16_t *keys, const uint16_t *values,
                 const int64_t *ids, int n, int heads, int dim,
                 uint16_t *out_k, uint16_t *out_v) {
    const int pages = (n + Block - 1) / Block;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int page = 0; page < pages; ++page) {
        for (int head = 0; head < heads; ++head) {
            const int64_t base = (int64_t(page) * heads + head) * dim * Block;
            for (int slot = 0; slot < Block; ++slot) {
                const int pos = page * Block + slot;
                const int64_t token = pos < n ? ids[pos] : -1;
                const int64_t source = (token * heads + head) * dim;
                for (int d = 0; d < dim; d += 8) {
                    auto *k = out_k + base + (d * Block + slot * 8);
                    if (token < 0) std::memset(k, 0, 16);
                    else std::memcpy(k, keys + source + d, 16);
                    for (int x = 0; x < 8; ++x)
                        out_v[base + (d + x) * Block + slot] =
                            token < 0 ? 0 : values[source + d + x];
                }
            }
        }
    }
}

extern "C" int opkv_pack(const uint16_t *keys, const uint16_t *values,
                         const int64_t *ids, int n, int history, int heads,
                         int dim, int block, uint16_t *out_k, uint16_t *out_v) {
    for (int i = 0; i < n; ++i)
        if (ids[i] < -1 || ids[i] >= history) return 1;
    switch (block) {
        case 8: pack<8>(keys,values,ids,n,heads,dim,out_k,out_v); break;
        case 16: pack<16>(keys,values,ids,n,heads,dim,out_k,out_v); break;
        case 32: pack<32>(keys,values,ids,n,heads,dim,out_k,out_v); break;
        default: return 1;
    }
    return 0;
}
