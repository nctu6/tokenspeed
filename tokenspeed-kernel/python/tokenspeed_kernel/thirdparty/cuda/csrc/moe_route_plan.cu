// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
/*
 * One-CTA route plan of the DeepGEMM FP8 x FP4 MoE for a small batch.
 *
 * `moe_align_block_size` (count, scan, expert of each block), the route sort
 * (`count_and_sort_expert_tokens_kernel`) and the Triton `prepare_rows` are
 * three launches; at decode sizes (up to a few thousand routes) each is a
 * fraction of a microsecond of work behind a launch. This kernel does all of it
 * in one CTA with shared-memory counters:
 *
 *   sorted_ids[row]  route id (token * top_k + k) of every padded GEMM row,
 *                    `num_routes` for padding rows (valid below `total`)
 *   total[0]         padded row count
 *   layout[start]    GEMM group of the block starting at row `start` (the expert
 *                    of the block, -1 past `total`); written at block starts only
 *   route_row[i]     the GEMM row of route i (route_row[num_routes] is not written)
 *
 * Lane 0 collects routes whose expert id is -1 (masked) and lane e + 1 expert e,
 * as in `moe_align_block_size`; every lane is padded to `block_m` rows. Rows of
 * one expert are handed out in arrival order (the same atomic order the sort
 * kernel has); every later kernel is row-local, so the result does not depend
 * on it.
 */
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include "tvm_ffi_utils.h"
namespace tokenspeed {
constexpr int kRoutePlanThreads = 1024;
__device__ __forceinline__ int warp_exclusive_sum(int v) {
  int inclusive = v;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    int n = __shfl_up_sync(0xffffffffu, inclusive, offset);
    if ((threadIdx.x & 31) >= offset) inclusive += n;
  }
  return inclusive - v;
}
__global__ void __launch_bounds__(kRoutePlanThreads)
    moeRoutePlanKernel(int const* __restrict__ topk_ids, int* __restrict__ sorted_ids,
                       int* __restrict__ total_out, int* __restrict__ layout,
                       int* __restrict__ route_row, int num_lanes, int block_m, int num_routes,
                       int num_rows) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaGridDependencySynchronize();
#endif
  extern __shared__ int smem[];
  int* counts = smem;                 // [num_lanes]
  int* prefix = counts + num_lanes;   // [num_lanes + 1] exclusive scan of the padded counts
  int* cursor = prefix + num_lanes + 1;  // [num_lanes] next free row of each lane
  __shared__ int warp_sums[32];
  __shared__ int s_total;
  int const tid = threadIdx.x;
  for (int i = tid; i < num_lanes; i += kRoutePlanThreads) counts[i] = 0;
  __syncthreads();
  for (int i = tid; i < num_routes; i += kRoutePlanThreads) {
    int const lane = topk_ids[i] + 1;
    if (static_cast<unsigned>(lane) >= static_cast<unsigned>(num_lanes)) {
      printf("moe_route_plan: route %d has expert id %d outside [-1, %d)\n", i, lane - 1,
             num_lanes - 1);
      __trap();
    }
    atomicAdd(&counts[lane], 1);
  }
  __syncthreads();
  // Exclusive scan of the padded counts, one lane per thread (num_lanes <= 1024).
  int const padded = tid < num_lanes ? (counts[tid] + block_m - 1) / block_m * block_m : 0;
  int const warp_id = tid >> 5;
  int const within_warp = warp_exclusive_sum(padded);
  if ((tid & 31) == 31) warp_sums[warp_id] = within_warp + padded;
  __syncthreads();
  if (warp_id == 0) {
    int const v = warp_sums[tid];
    warp_sums[tid] = warp_exclusive_sum(v);
    if (tid == 31) s_total = warp_sums[31] + v;  // the value is the inclusive total of all warps
  }
  __syncthreads();
  int const exclusive = within_warp + warp_sums[warp_id];
  if (tid < num_lanes) {
    prefix[tid] = exclusive;
    cursor[tid] = exclusive;
  }
  int const total = s_total;
  if (tid == 0) {
    prefix[num_lanes] = total;
    total_out[0] = total;
  }
  // Padding rows hold num_routes; the activation kernel reads every row below `total`.
  for (int r = tid; r < total; r += kRoutePlanThreads) sorted_ids[r] = num_routes;
  __syncthreads();
  for (int i = tid; i < num_routes; i += kRoutePlanThreads) {
    int const row = atomicAdd(&cursor[topk_ids[i] + 1], 1);
    sorted_ids[row] = i;
    route_row[i] = row;
  }
  // The block starting at `start` belongs to the last lane whose rows begin at or before it.
  for (int b = tid; b * block_m < num_rows; b += kRoutePlanThreads) {
    int const start = b * block_m;
    int group = -1;
    if (start < total) {
      int left = 0, right = num_lanes;
      while (left < right) {
        int const mid = (left + right) >> 1;
        if (prefix[mid] <= start) {
          left = mid + 1;
        } else {
          right = mid;
        }
      }
      group = left - 2;
    }
    layout[start] = group;
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}
}  // namespace tokenspeed
// topk_ids int32 [num_routes]; sorted_ids int32 [>= padded rows]; total int32 [1];
// layout int32 [num_rows]; route_row int32 [num_routes + 1].
void moe_route_plan(TensorView topk_ids, TensorView sorted_ids, TensorView total, TensorView layout,
                    TensorView route_row, int64_t num_experts, int64_t block_m, bool enable_pdl) {
  constexpr int kMaxLanes = tokenspeed::kRoutePlanThreads;
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(topk_ids.dtype()), int32_code) << "topk_ids must be int32";
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(sorted_ids.dtype()), int32_code);
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(total.dtype()), int32_code);
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(layout.dtype()), int32_code);
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(route_row.dtype()), int32_code);
  CHECK_CONTIGUOUS(topk_ids);
  CHECK_CONTIGUOUS(sorted_ids);
  CHECK_CONTIGUOUS(total);
  CHECK_CONTIGUOUS(layout);
  CHECK_CONTIGUOUS(route_row);
  int64_t const num_routes = topk_ids.numel();
  int64_t const num_lanes = num_experts + 1;
  TVM_FFI_ICHECK(num_experts >= 1 && num_lanes <= kMaxLanes)
      << "moe_route_plan takes 1.." << kMaxLanes - 1 << " experts, got " << num_experts;
  TVM_FFI_ICHECK(block_m >= 1 && block_m <= 1024) << "block_m out of range: " << block_m;
  // Every padded row holds at most one route and each lane adds at most block_m - 1 padding rows.
  int64_t const max_padded = num_routes < num_lanes ? num_routes * block_m
                                                    : num_routes + num_lanes * (block_m - 1);
  TVM_FFI_ICHECK(num_routes >= 1 && max_padded <= INT32_MAX) << "route count out of range";
  TVM_FFI_ICHECK_GE(sorted_ids.numel(), max_padded);
  TVM_FFI_ICHECK_EQ(total.numel(), 1);
  TVM_FFI_ICHECK_EQ(route_row.numel(), num_routes + 1);
  TVM_FFI_ICHECK(layout.numel() >= max_padded && layout.numel() <= INT32_MAX)
      << "layout must cover every padded row";
  cudaSetDevice(topk_ids.device().device_id);
  cudaStream_t const stream = get_stream(topk_ids.device());
  size_t const smem_bytes = (2 * num_lanes + num_lanes + 1) * sizeof(int);
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = enable_pdl;
  cudaLaunchConfig_t config;
  config.gridDim = dim3(1);
  config.blockDim = dim3(tokenspeed::kRoutePlanThreads);
  config.dynamicSmemBytes = smem_bytes;
  config.stream = stream;
  config.numAttrs = 1;
  config.attrs = attrs;
  cudaLaunchKernelEx(&config, tokenspeed::moeRoutePlanKernel,
                     static_cast<int const*>(topk_ids.data_ptr()),
                     static_cast<int*>(sorted_ids.data_ptr()), static_cast<int*>(total.data_ptr()),
                     static_cast<int*>(layout.data_ptr()), static_cast<int*>(route_row.data_ptr()),
                     static_cast<int>(num_lanes), static_cast<int>(block_m),
                     static_cast<int>(num_routes), static_cast<int>(layout.numel()));
  cudaError_t const err = cudaGetLastError();
  TVM_FFI_ICHECK(err == cudaSuccess) << "moe_route_plan launch failed: " << cudaGetErrorString(err);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(moe_route_plan, moe_route_plan);
