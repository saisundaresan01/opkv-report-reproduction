// Thin FP16 MHA launcher for the patched vLLM 0.7.2 paged attention template.
// The upstream kernel and its license are retained in the private build tree.
#include "attention_kernels.cuh"
#include <torch/library.h>
#include <optional>
#include <type_traits>
#include <c10/cuda/CUDAException.h>

namespace {
template<int Size, bool HasCurrent>
__global__ void attend(uint16_t* out, const uint16_t* q, const uint16_t* k,
                       const uint16_t* v, const int* tables, const bool* mask,
                       int heads, int pages, int q_stride, float scale,
                       const uint16_t* current_k, const uint16_t* current_v,
                       int current_stride) {
  constexpr int dim = 128;
  vllm::paged_attention_kernel<uint16_t, uint16_t, dim, Size, 128,
                               vllm::Fp8KVCacheDataType::kAuto, false, 0, HasCurrent>(
      nullptr, nullptr, out, q, k, v, heads, scale, tables, nullptr, pages,
      nullptr, q_stride, heads * dim * Size, dim * Size,
      nullptr, nullptr, 0, 0, 1, Size, 0, mask, current_k, current_v, current_stride);
}

template<int Size, bool HasCurrent>
void launch(at::Tensor& out, const at::Tensor& q, const at::Tensor& k,
            const at::Tensor& v, const at::Tensor& tables, const at::Tensor& mask,
            float scale, const at::Tensor& ck, const at::Tensor& cv) {
  const int heads = q.size(1), pages = tables.size(1);
  const dim3 grid(heads, q.size(0), 1);
  // v1 uses the same shared memory for logits and warp partial outputs.
  const size_t shared = std::max(pages * Size, 2 * 128) * sizeof(float);
  // Sparse physical tables may exceed the logical context: even one live slot
  // can require an entire OP page. SM86 supports a 64 KiB opt-in logits array.
  if (shared > 32 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(attend<Size, HasCurrent>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
  }
  attend<Size, HasCurrent><<<grid, 128, shared, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<uint16_t*>(out.data_ptr<at::Half>()),
      reinterpret_cast<const uint16_t*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const uint16_t*>(k.data_ptr<at::Half>()),
      reinterpret_cast<const uint16_t*>(v.data_ptr<at::Half>()),
      tables.data_ptr<int>(), mask.data_ptr<bool>(), heads, pages, q.stride(0), scale,
      HasCurrent ? reinterpret_cast<const uint16_t*>(ck.data_ptr<at::Half>()) : nullptr,
      HasCurrent ? reinterpret_cast<const uint16_t*>(cv.data_ptr<at::Half>()) : nullptr,
      HasCurrent ? ck.stride(0) : 0);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor masked(const at::Tensor& q, const at::Tensor& k,
                  const at::Tensor& v, const at::Tensor& tables,
                  const at::Tensor& mask, double scale,
                  const std::optional<at::Tensor>& current_k,
                  const std::optional<at::Tensor>& current_v) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.size(0) > 0 && q.size(1) > 0 &&
              q.size(2) == 128 && q.stride(2) == 1 && q.stride(1) == 128 &&
              q.scalar_type() == at::kHalf, "expected FP16 CUDA MHA query, head dim 128");
  for (const auto* tensor : {&k, &v, &tables, &mask}) {
    TORCH_CHECK(tensor->device() == q.device() && tensor->is_contiguous(),
                "cache, tables and mask must be contiguous on the query device");
  }
  TORCH_CHECK(k.dim() == 5 && v.dim() == 4 && k.scalar_type() == at::kHalf &&
              v.scalar_type() == at::kHalf && k.size(0) > 0 &&
              k.size(1) == q.size(1) && k.size(2) == 16 && k.size(4) == 8,
              "expected FP16 vLLM packed K cache");
  const auto size = k.size(3);
  TORCH_CHECK(v.size(0) == k.size(0) && v.size(1) == q.size(1) &&
              v.size(2) == 128 && v.size(3) == size, "V layout mismatch");
  TORCH_CHECK(tables.dim() == 2 && tables.size(0) == q.size(0) &&
              tables.scalar_type() == at::kInt && tables.size(1) > 0,
              "expected a nonempty int32 page table per query, got ", tables.sizes(),
              " for query ", q.sizes());
  TORCH_CHECK(tables.size(1) * size <= 16384, "native v1 logits exceed the 64 KiB "
              "SM86 launch limit: ", tables.size(1), " pages of ", size, " slots");
  TORCH_CHECK(mask.dim() == 2 && mask.size(0) == q.size(0) &&
              mask.size(1) == tables.size(1) * size && mask.scalar_type() == at::kBool,
              "invalid packed slot mask");
  const c10::cuda::OptionalCUDAGuard guard(device_of(q));
  auto out = at::empty(q.sizes(), q.options());
  TORCH_CHECK(current_k.has_value() == current_v.has_value(), "expected a current K/V pair");
  if (current_k) {
    for (const auto* t : {&*current_k, &*current_v}) {
      TORCH_CHECK(t->sizes() == q.sizes() && t->device() == q.device() &&
                  t->scalar_type() == at::kHalf && t->stride(1) == 128 && t->stride(2) == 1,
                  "invalid direct current K/V");
    }
    TORCH_CHECK(current_k->stride(0) == current_v->stride(0), "current row strides differ");
  }
  auto dispatch = [&](auto page) {
    constexpr int Page = decltype(page)::value;
    if (current_k) {
      launch<Page, true>(out,q,k,v,tables,mask,scale,*current_k,*current_v);
    } else {
      launch<Page, false>(out,q,k,v,tables,mask,scale,q,q);
    }
  };
  switch (size) {
    case 8: dispatch(std::integral_constant<int,8>{}); break;
    case 16: dispatch(std::integral_constant<int,16>{}); break;
    case 32: dispatch(std::integral_constant<int,32>{}); break;
    default: TORCH_CHECK(false, "supported page sizes are 8, 16 and 32");
  }
  return out;
}
}  // namespace

TORCH_LIBRARY(opkv_native, m) {
  m.def("masked(Tensor q, Tensor k, Tensor v, Tensor tables, Tensor mask, float scale, Tensor? current_k=None, Tensor? current_v=None) -> Tensor");
}
TORCH_LIBRARY_IMPL(opkv_native, CUDA, m) {
  m.impl("masked", &masked);
}
