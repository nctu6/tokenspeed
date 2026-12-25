/*
 * Copyright (c) 2026 LightSeek Foundation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 */
// DeepSeek-V4.1 mHC boundary on the CUDA-IPC Lamport one-shot workspace: the
// same all-reduce + hc=4 post + shifted pre-mix + RMSNorm epilogue as
// trtllm_mnnvl_mhc.cu, for hosts where NVLS multicast (the MNNVL workspace) is
// unavailable. One launch replaces the all-reduce, the mHC post kernel and the
// pre-mix RMSNorm kernel.
#include "flashinfer/comm/trtllm_allreduce_fusion.cuh"
#include "tvm_ffi_utils.h"

using namespace flashinfer::trtllm_allreduce_fusion;

// The Python side admits a call only when the payload fits the registered
// Lamport buffers; this bound only stops an absurd row count reaching the grid.
static constexpr int64_t kMaxTokens = 2048;

void trtllm_ipc_mhc(TensorView x, TensorView residual, TensorView post, TensorView comb,
                    TensorView pre, TensorView weight, TensorView residual_out,
                    TensorView norm_out, double eps, int64_t rank, int64_t nranks,
                    TensorView workspace_ptrs, bool pdl) {
  TVM_FFI_ICHECK(x.ndim() == 2);
  int64_t const tokens = x.size(0);
  int64_t const hidden = x.size(1);
  TVM_FFI_ICHECK(nranks == 2 || nranks == 4 || nranks == 8 || nranks == 16);
  TVM_FFI_ICHECK(hidden == 5120 && tokens > 0 && tokens <= kMaxTokens)
      << "tokens must be in [1, " << kMaxTokens << "] with hidden 5120";
  TVM_FFI_ICHECK(rank >= 0 && rank < nranks);
  for (auto t : {x, residual, weight, residual_out, norm_out}) {
    TVM_FFI_ICHECK(t.IsContiguous() && t.device().device_type == kDLCUDA);
    TVM_FFI_ICHECK(t.device().device_id == x.device().device_id);
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(t.dtype()), bfloat16_code);
  }
  for (auto t : {post, comb, pre}) {
    TVM_FFI_ICHECK(t.IsContiguous() && t.device().device_type == kDLCUDA);
    TVM_FFI_ICHECK(t.device().device_id == x.device().device_id);
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(t.dtype()), float32_code);
  }
  TVM_FFI_ICHECK(residual.numel() == tokens * 4 * hidden);
  TVM_FFI_ICHECK(residual_out.numel() == residual.numel());
  TVM_FFI_ICHECK(norm_out.numel() == x.numel() && weight.numel() == hidden);
  TVM_FFI_ICHECK(post.numel() == tokens * 4 && pre.numel() == tokens * 4);
  TVM_FFI_ICHECK(comb.numel() == tokens * 16 && eps > 0);
  TVM_FFI_ICHECK(workspace_ptrs.IsContiguous() && workspace_ptrs.device().device_type == kDLCUDA);
  TVM_FFI_ICHECK(workspace_ptrs.device().device_id == x.device().device_id);
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(workspace_ptrs.dtype()),
                    encode_dlpack_dtype(dl_int64));
  // Lamport slots: three rotating buffers of (nranks, max_token, hidden) are
  // registered at workspace creation; the caller checks the payload fits.
  cudaSetDevice(x.device().device_id);
  AllReduceFusionParams<__nv_bfloat16> params{};
  params.nranks = nranks;
  params.rank = rank;
  params.size = tokens * hidden;
  params.hidden_dim = hidden;
  params.workspace = reinterpret_cast<void**>(workspace_ptrs.data_ptr());
  params.allreduce_in = x.data_ptr();
  params.residual_in = residual.data_ptr();
  params.residual_out = residual_out.data_ptr();
  params.mhc_post = static_cast<float*>(post.data_ptr());
  params.mhc_pre = static_cast<float*>(pre.data_ptr());
  params.mhc_comb = static_cast<float*>(comb.data_ptr());
  params.rms_gamma = weight.data_ptr();
  params.norm_out = norm_out.data_ptr();
  params.rms_eps = static_cast<float>(eps);
  params.use_oneshot = true;
  params.pattern = AllReduceFusionPattern::kAllReduceMhcNorm;
  params.trigger_completion_at_end = true;
  params.stream = get_stream(x.device());
  int const max_sm = get_sm_count();
  cudaError_t status = cudaSuccess;
  switch (nranks) {
    case 2:
      status = allreduce_fusion_kernel_launcher<AllReduceFusionPattern::kAllReduceMhcNorm,
                                                __nv_bfloat16, 2, false>(params, pdl, max_sm);
      break;
    case 4:
      status = allreduce_fusion_kernel_launcher<AllReduceFusionPattern::kAllReduceMhcNorm,
                                                __nv_bfloat16, 4, false>(params, pdl, max_sm);
      break;
    case 8:
      status = allreduce_fusion_kernel_launcher<AllReduceFusionPattern::kAllReduceMhcNorm,
                                                __nv_bfloat16, 8, false>(params, pdl, max_sm);
      break;
    default:
      status = allreduce_fusion_kernel_launcher<AllReduceFusionPattern::kAllReduceMhcNorm,
                                                __nv_bfloat16, 16, false>(params, pdl, max_sm);
      break;
  }
  TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_ipc_mhc, trtllm_ipc_mhc);
