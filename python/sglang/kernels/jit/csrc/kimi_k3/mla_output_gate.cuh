// K3 MLA output gate: out = bf16(bf16(x) * bf16(sigmoid(gate))), replacing
// the torch.sigmoid + mul elementwise pair (two launches, two memory passes)
// with one kernel. sigmoid is computed in fp32 and rounded to bf16 before the
// multiply, reproducing the unfused pair's double rounding bit-for-bit.

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/type.cuh>   // For bf16_t, fp32_t, device::cast
#include <sgl_kernel/utils.cuh>  // For LaunchKernel
#include <sgl_kernel/vec.cuh>    // For AlignedVector

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct MlaOutputGateParams {
  const bf16_t* __restrict__ x;     // [T, W] contiguous
  const bf16_t* __restrict__ gate;  // [T, W], rows gate_row_vecs vectors apart
  bf16_t* __restrict__ out;         // [T, W] contiguous
  uint32_t n_vecs;
  uint32_t row_vecs;       // W / 4
  uint32_t gate_row_vecs;  // gate row stride / 4
};

template <int kThreads, bool kUsePDL>
__global__ void mla_output_gate_kernel(const MlaOutputGateParams __grid_constant__ params) {
  using namespace device;

  constexpr int kVecN = 4;
  using vec_bf16_t = AlignedVector<bf16_t, kVecN>;

  const uint32_t v = blockIdx.x * kThreads + threadIdx.x;
  if (v >= params.n_vecs) return;
  const uint32_t gate_v = v / params.row_vecs * params.gate_row_vecs + v % params.row_vecs;

  PDLWaitPrimary<kUsePDL>();

  vec_bf16_t xv, gv, ov;
  xv.load(params.x, v);
  gv.load(params.gate, gate_v);
#pragma unroll
  for (int i = 0; i < kVecN; ++i) {
    // Match torch.sigmoid(bf16): fp32 sigmoid, round to bf16, then the bf16
    // multiply upcasts both operands to fp32 and rounds once more.
    const float g = cast<fp32_t>(gv[i]);
    const bf16_t s = cast<bf16_t>(activation::sigmoid<false>(g));
    ov[i] = cast<bf16_t>(cast<fp32_t>(xv[i]) * cast<fp32_t>(s));
  }
  ov.store(params.out, v);

  PDLTriggerSecondary<kUsePDL>();
}

template <int kThreads, bool kUsePDL>
struct MlaOutputGateKernel {
  static constexpr auto kernel = mla_output_gate_kernel<kThreads, kUsePDL>;

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView gate, const tvm::ffi::TensorView out) {
    using namespace host;

    auto T_ = SymbolicSize{"num_tokens"};
    auto W_ = SymbolicSize{"width"};
    auto S_ = SymbolicSize{"gate_row_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({T_, W_}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({T_, W_}).with_strides({S_, 1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(
        gate);
    TensorMatcher({T_, W_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const auto T = static_cast<uint32_t>(T_.unwrap());
    const auto W = static_cast<uint32_t>(W_.unwrap());
    const auto S = static_cast<uint32_t>(S_.unwrap());
    const auto N = T * W;
    RuntimeCheck(N % 8 == 0, "numel must be divisible by 8");
    RuntimeCheck(W % 4 == 0 && S % 4 == 0, "width and gate row stride must be divisible by 4");
    if (N == 0) return;

    const auto params = MlaOutputGateParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .gate = static_cast<const bf16_t*>(gate.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .n_vecs = N / 4,
        .row_vecs = W / 4,
        .gate_row_vecs = S / 4,
    };
    const uint32_t n_blocks = (params.n_vecs + kThreads - 1) / kThreads;
    LaunchKernel(n_blocks, kThreads, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
