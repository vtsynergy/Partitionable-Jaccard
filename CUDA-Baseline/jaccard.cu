/*
 * Original CUDA Copyright (c) 2019-2021, NVIDIA CORPORATION.
 * Modifications and edge-centric components Copyright (c) 2021-2026, Virginia Tech
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * See NOTICE.md for detailed description of derivative portions and their origins
 */
/** ---------------------------------------------------------------------------*
 * @brief The cugraph Jaccard core functionality
 *
 * @file jaccard.cu
 * ---------------------------------------------------------------------------**/

#ifndef STANDALONE
  #include "graph.hpp"
  #include "utilities/graph_utils.cuh"
  #include <rmm/thrust_rmm_allocator.h>
  #include <utilities/error.hpp>
#else
  #include "standalone_algorithms.hpp"
  #include "standalone_csr.hpp"
  #include <chrono>
  #include <iostream>
  #define EC_MAX_THREADS_PER_BLOCK 512
// from chpltypes.h

typedef double _real64;

  #define chpl_seconds_timer(time) ((_real64)((time).tv_sec))

  #define chpl_microseconds_timer(time) ((_real64)((time).tv_usec))

// current timer, in fractional seconds
double gettimer(struct timeval *timer) {
  int dummy = gettimeofday(timer, NULL); // ignore the return code
  return chpl_seconds_timer(*timer) + 1.0e-6 * chpl_microseconds_timer(*timer);
}
// From RAFT at commit 48063dc08
__host__ __device__ constexpr inline int warp_size() {
  return 32;
}

__host__ __device__ constexpr inline unsigned int warp_full_mask() {
  return 0xffffffff;
}
// From utilties/graph_utils.cuh
template <typename count_t, typename index_t, typename value_t>
__inline__ __device__ value_t parallel_prefix_sum(count_t n, index_t const *ind, value_t const *w) {
  count_t i, j, mn;
  value_t v, last;
  value_t sum = 0.0;
  bool valid;

  // Parallel prefix sum (using __shfl)
  mn = (((n + blockDim.x - 1) / blockDim.x) * blockDim.x); // n in multiple of blockDim.x
  for (i = threadIdx.x; i < mn; i += blockDim.x) {
    // All threads (especially the last one) must always participate
    // in the shfl instruction, otherwise their sum will be undefined.
    // So, the loop stopping condition is based on multiple of n in loop increments,
    // so that all threads enter into the loop and inside we make sure we do not
    // read out of bounds memory checking for the actual size n.

    // check if the thread is valid
    valid = i < n;

    // Notice that the last thread is used to propagate the prefix sum.
    // For all the threads, in the first iteration the last is 0, in the following
    // iterations it is the value at the last thread of the previous iterations.

    // get the value of the last thread
    last = __shfl_sync(warp_full_mask(), sum, blockDim.x - 1, blockDim.x);

    // if you are valid read the value from memory, otherwise set your value to 0
    sum = (valid) ? w[ind[i]] : 0.0;

    // do prefix sum (of size warpSize=blockDim.x =< 32)
    for (j = 1; j < blockDim.x; j *= 2) {
      v = __shfl_up_sync(warp_full_mask(), sum, j, blockDim.x);
      if (threadIdx.x >= j) sum += v;
    }
    // shift by last
    sum += last;
    // notice that no __threadfence or __syncthreads are needed in this implementation
  }
  // get the value of the last thread (to all threads)
  last = __shfl_sync(warp_full_mask(), sum, blockDim.x - 1, blockDim.x);

  return last;
}

// Custom Thrust simplifications
template <typename T>
void __global__ fill_kernel(T *ptr, T value, size_t n) {
  int idx = threadIdx.x + blockIdx.x * blockDim.x;
  int incr = blockDim.x * gridDim.x;
  for (; idx < n; idx += incr) {
    ptr[idx] = value;
  }
}

template <typename T>
void fill(size_t n, T *x, T value) {
  size_t block = std::min((size_t)n, (size_t)CUDA_MAX_KERNEL_THREADS);
  size_t grid = std::min((size_t)(n / block) + ((n % block) ? 1 : 0), (size_t)CUDA_MAX_BLOCKS);
  // TODO, do we need to emulate their stream behavior?
  struct timeval kernel_time;
  double fill_start = gettimer(&kernel_time);
  fill_kernel<<<grid, block>>>(x, value, n);
  cudaError_t error = cudaDeviceSynchronize();
  double fill_stop = gettimer(&kernel_time);
  std::cout << "VC_Fill Elapsed (s): " << fill_stop - fill_start << std::endl;
  if (error != cudaSuccess) std::cerr << "Error in fill_kernel " << error << std::endl;
}
  // Directly from the CUDA programming guide
  #if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
  #else
__device__ double atomicAdd(double *address, double val) {
  unsigned long long int *address_as_ull = (unsigned long long int *)address;
  unsigned long long int old = *address_as_ull, assumed;

  do {
    assumed = old;
    old = atomicCAS(address_as_ull, assumed,
                    __double_as_longlong(val + __longlong_as_double(assumed)));

    // Note: uses integer comparison to avoid hang in case of NaN (since NaN != NaN)
  } while (assumed != old);

  return __longlong_as_double(old);
}
  #endif

#endif

namespace cugraph {
namespace detail {

template <typename vertex_t, typename edge_t, typename weight_t>
__global__ void jaccard_ec_scan(vertex_t n, edge_t const *csrPtr, vertex_t const *csrInd,
                                vertex_t *dest_ind) {
  edge_t tid, i;
  tid = blockIdx.x * EC_MAX_THREADS_PER_BLOCK + threadIdx.x;
  if (tid <= n) {

    // Ni=csrPtr[tid+1]-csrPtr[tid];
    for (i = csrPtr[tid]; i < csrPtr[tid + 1]; i++) {
      dest_ind[i] = tid;
    }
  }
}

template <typename vertex_t, typename edge_t, typename weight_t>
__global__ void jaccard_ec_unweighted(vertex_t n, edge_t e, edge_t const *csrPtr,
                                      vertex_t const *csrInd, vertex_t const *dest_Ind,
                                      weight_t *weight_j) {
  edge_t tid, i, Ni, Nj;
  vertex_t row, col;
  vertex_t ref, cur, ref_col, cur_col;
  // weight_t ref_val, intersections=0;

  tid = blockIdx.x * EC_MAX_THREADS_PER_BLOCK + threadIdx.x;
  if (tid < e) {
    row = csrInd[tid];
    col = dest_Ind[tid];
    Ni = csrPtr[row + 1] - csrPtr[row];
    Nj = csrPtr[col + 1] - csrPtr[col];
    ref = (Ni < Nj) ? row : col;
    cur = (Ni < Nj) ? col : row;
#ifdef LINEAR_SEARCH
    edge_t curDepth;
    edge_t refLen = (Ni < Nj) ? Ni : Nj;
    edge_t curLen = (Ni < Nj) ? Nj : Ni;
    if constexpr (sizeof(edge_t) == 4) {
      curDepth = 32 - __clz(curLen); // Fast Int Log2
    } else {
      curDepth = 64 - __clzll(curLen);
    }
    bool useLinear = ((curLen + refLen) < (refLen * curDepth));
#endif

    // col = csrInd[j];

#ifdef LINEAR_SEARCH
    if (!useLinear) {
#endif
      // compute new intersection weights
      // search for the element with the same column index in the reference row
      for (i = csrPtr[ref]; i < csrPtr[ref + 1]; i++) {
        ref_col = csrInd[i];
        // binary search (column indices are sorted within each row)
        edge_t left = csrPtr[cur];
        edge_t right = csrPtr[cur + 1] - 1;
        while (left <= right) {
          // edge_t middle = (left + right) >> 1;
          int64_t mid = int64_t(left);
          mid += int64_t(right);
          mid = mid >> 1;
          edge_t middle = int32_t(mid);
          cur_col = csrInd[middle];
          if (cur_col > ref_col) {
            right = middle - 1;
          } else if (cur_col < ref_col) {
            left = middle + 1;
          } else {
            weight_j[tid] = weight_j[tid] + 1;
            break;
          }
        }
        // compute JS
        // weight_j[tid]= weight_j[tid]/((weight_t)(Ni+Nj)-weight_j[tid]);

        // brute force
        /*
        ref_col = csrInd[i];
        edge_t left  = csrPtr[cur];
        edge_t right = csrPtr[cur + 1] - 1;
        for ( edge_t k=left; k<= right;k++)
                                    {
                            if (csrInd[k]==ref_col) { //found the element in the referense set,
        increment the cost weight_j[tid] = weight_j[tid]+1; k=right+1;
                                            }

        }
        */
      }
#ifdef LINEAR_SEARCH
    } else {
      edge_t ref_idx = csrPtr[ref], ref_end = csrPtr[ref + 1] - 1;
      edge_t cur_idx = csrPtr[cur], cur_end = csrPtr[cur + 1] - 1;
      while (ref_idx <= ref_end && cur_idx <= cur_end) {
        cur_col = csrInd[cur_idx];
        ref_col = csrInd[ref_idx];
        if (ref_col == cur_col) {
          weight_j[tid] = weight_j[tid] + 1;
          cur_idx++;
          ref_idx++;
        } else if (cur_col > ref_col) {
          ref_idx++;
        } else {
          cur_idx++;
        }
      }
    }
#endif // LINEAR_SEARCH
    weight_j[tid] = weight_j[tid] / ((weight_t)(Ni + Nj) - weight_j[tid]);
  }
}
// Volume of neighboors (*weight_s)
template <bool weighted, typename vertex_t, typename edge_t, typename weight_t>
__global__ void jaccard_row_sum(vertex_t n, edge_t const *csrPtr, vertex_t const *csrInd,
                                weight_t const *v, weight_t *work) {
  vertex_t row;
  edge_t start, end, length;
  weight_t sum;

  for (row = threadIdx.y + blockIdx.y * blockDim.y; row < n; row += gridDim.y * blockDim.y) {
    start = csrPtr[row];
    end = csrPtr[row + 1];
    length = end - start;

    // compute row sums
    if constexpr (weighted) {
      sum = parallel_prefix_sum(length, csrInd + start, v);
      if (threadIdx.x == 0) work[row] = sum;
    } else {
      work[row] = static_cast<weight_t>(length);
    }
  }
}

// Volume of intersections (*weight_i) and cumulated volume of neighboors (*weight_s)
template <bool weighted, typename vertex_t, typename edge_t, typename weight_t>
__global__ void jaccard_is(vertex_t n, edge_t const *csrPtr, vertex_t const *csrInd,
                           weight_t const *v, weight_t *work, weight_t *weight_i,
                           weight_t *weight_s) {
  edge_t i, j, Ni, Nj;
  vertex_t row, col;
  vertex_t ref, cur, ref_col, cur_col, match;
  weight_t ref_val;

  for (row = threadIdx.z + blockIdx.z * blockDim.z; row < n; row += gridDim.z * blockDim.z) {
    for (j = csrPtr[row] + threadIdx.y + blockIdx.y * blockDim.y; j < csrPtr[row + 1];
         j += gridDim.y * blockDim.y) {
      col = csrInd[j];
      // find which row has least elements (and call it reference row)
      Ni = csrPtr[row + 1] - csrPtr[row];
      Nj = csrPtr[col + 1] - csrPtr[col];
      ref = (Ni < Nj) ? row : col;
      cur = (Ni < Nj) ? col : row;
#ifdef LINEAR_SEARCH
      edge_t curDepth;
      edge_t refLen = (Ni < Nj) ? Ni : Nj;
      edge_t curLen = (Ni < Nj) ? Nj : Ni;
      if constexpr (sizeof(edge_t) == 4) {
        curDepth = 32 - __clz(curLen); // Fast Int Log2
      } else {
        curDepth = 64 - __clzll(curLen);
      }
      bool useLinear = ((curLen + (refLen / (gridDim.x * blockDim.x))) <
                        ((refLen / (gridDim.x * blockDim.x)) * curDepth));
      // Cur is now fixed, and we want to retain progress inside the linear search across for i
      // iterations
      edge_t cur_idx = csrPtr[cur], cur_end = csrPtr[cur + 1] - 1;
#endif

      // compute new sum weights
      weight_s[j] = work[row] + work[col];

      // compute new intersection weights
      // search for the element with the same column index in the reference row
      for (i = csrPtr[ref] + threadIdx.x + blockIdx.x * blockDim.x; i < csrPtr[ref + 1];
           i += gridDim.x * blockDim.x) {
        match = -1;
        ref_col = csrInd[i];
        if constexpr (weighted) {
          ref_val = v[ref_col];
        } else {
          ref_val = 1.0;
        }

#ifdef LINEAR_SEARCH
        if (!useLinear) {
#endif
          // binary search (column indices are sorted within each row)
          edge_t left = csrPtr[cur];
          edge_t right = csrPtr[cur + 1] - 1;
          while (left <= right) {
            edge_t middle = static_cast<edge_t>((static_cast<int64_t>(left) + right) >> 1);
            cur_col = csrInd[middle];
            if (cur_col > ref_col) {
              right = middle - 1;
            } else if (cur_col < ref_col) {
              left = middle + 1;
            } else {
              match = middle;
              break;
            }
          }
#ifdef LINEAR_SEARCH
        } else {
          while (cur_idx <= cur_end) {
            cur_col = csrInd[cur_idx];
            if (ref_col == cur_col) {
              match = cur_idx;
              cur_idx++; // Advance the comparison, since this thread's next value necessarily must
                         // be > ref_col
              break;
            } else if (cur_col > ref_col) {
              break; // neighbor lists are sorted, abort early, but do not advance the comparison,
                     // since this thread's next value may be < cur_col
            } else {
              cur_idx++;
            }
          }
        }
#endif // LINEAR_SEARCH
       // if the element with the same column index in the reference row has been found
        if (match != -1) {
          atomicAdd(&weight_i[j], ref_val);
        }
      }
    }
  }
}

// Volume of intersections (*weight_i) and cumulated volume of neighboors (*weight_s)
// Using list of node pairs
template <bool weighted, typename vertex_t, typename edge_t, typename weight_t>
__global__ void jaccard_is_pairs(edge_t num_pairs, edge_t const *csrPtr, vertex_t const *csrInd,
                                 vertex_t const *first_pair, vertex_t const *second_pair,
                                 weight_t const *v, weight_t *work, weight_t *weight_i,
                                 weight_t *weight_s) {
  edge_t i, idx, Ni, Nj, match;
  vertex_t row, col, ref, cur, ref_col, cur_col;
  weight_t ref_val;

  for (idx = threadIdx.z + blockIdx.z * blockDim.z; idx < num_pairs;
       idx += gridDim.z * blockDim.z) {
    row = first_pair[idx];
    col = second_pair[idx];

    // find which row has least elements (and call it reference row)
    Ni = csrPtr[row + 1] - csrPtr[row];
    Nj = csrPtr[col + 1] - csrPtr[col];
    ref = (Ni < Nj) ? row : col;
    cur = (Ni < Nj) ? col : row;

    // compute new sum weights
    weight_s[idx] = work[row] + work[col];

    // compute new intersection weights
    // search for the element with the same column index in the reference row
    for (i = csrPtr[ref] + threadIdx.x + blockIdx.x * blockDim.x; i < csrPtr[ref + 1];
         i += gridDim.x * blockDim.x) {
      match = -1;
      ref_col = csrInd[i];
      if constexpr (weighted) {
        ref_val = v[ref_col];
      } else {
        ref_val = 1.0;
      }

      // binary search (column indices are sorted within each row)
      edge_t left = csrPtr[cur];
      edge_t right = csrPtr[cur + 1] - 1;
      while (left <= right) {
        edge_t middle = (left + right) >> 1;
        cur_col = csrInd[middle];
        if (cur_col > ref_col) {
          right = middle - 1;
        } else if (cur_col < ref_col) {
          left = middle + 1;
        } else {
          match = middle;
          break;
        }
      }

      // if the element with the same column index in the reference row has been found
      if (match != -1) {
        atomicAdd(&weight_i[idx], ref_val);
      }
    }
  }
}

// Jaccard  weights (*weight)
template <bool weighted, typename vertex_t, typename edge_t, typename weight_t>
__global__ void jaccard_jw(edge_t e, weight_t const *weight_i, weight_t const *weight_s,
                           weight_t *weight_j) {
  edge_t j;
  weight_t Wi, Ws, Wu;

  for (j = threadIdx.x + blockIdx.x * blockDim.x; j < e; j += gridDim.x * blockDim.x) {
    Wi = weight_i[j];
    Ws = weight_s[j];
    Wu = Ws - Wi;
    weight_j[j] = (Wi / Wu);
  }
}

template <bool edge_centric, bool weighted, typename vertex_t, typename edge_t, typename weight_t>
int jaccard(vertex_t n, edge_t e, edge_t const *csrPtr, vertex_t const *csrInd,
            weight_t const *weight_in, weight_t *weight_j) {
  struct timeval kernel_time;
  if constexpr (edge_centric) { // Edge-Centric
    vertex_t *dest_ind;
    cudaError_t error = cudaSuccess;
    error = cudaMalloc(&dest_ind, static_cast<int64_t>(e) * sizeof(vertex_t));
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
    // if (error != cudaSuccess) std::cerr << "Error in initializing dest_ind " << error <<
    // std::endl; dest_ind_host=(VT)malloc(sizeof(VT) *
    // static_cast<int64_t>(graph.number_of_edges));

    int num_of_blocks = 1;
    int num_of_threads_per_block = n;
    vertex_t *dest_ind_host;
    vertex_t *csr_ind_host;
    // printf("came here 1\n");
    dest_ind_host = (vertex_t *)malloc(sizeof(vertex_t) * static_cast<int64_t>(e));
    csr_ind_host = (vertex_t *)malloc(sizeof(vertex_t) * static_cast<int64_t>(e));
    // Make execution Parameters according to the number of nodes
    // Distribute threads across multiple Blocks if necessary
    if (n > EC_MAX_THREADS_PER_BLOCK) {
      num_of_blocks = (int)ceil(n / (double)EC_MAX_THREADS_PER_BLOCK);
      num_of_threads_per_block = EC_MAX_THREADS_PER_BLOCK;
    }

    // printf("came here 2\n");
    error = cudaDeviceSynchronize();
    double scan_start = gettimer(&kernel_time);
    jaccard_ec_scan<vertex_t, edge_t, weight_t>
        <<<num_of_blocks, num_of_threads_per_block>>>(n, csrPtr, csrInd, dest_ind);
    error = cudaDeviceSynchronize();
    double scan_stop = gettimer(&kernel_time);
    std::cout << "EC_Scan Elapsed (s): " << scan_stop - scan_start << std::endl;
    if (error != cudaSuccess) std::cerr << "sync error " << error << std::endl;
    error = cudaMemcpy(dest_ind_host, dest_ind, sizeof(vertex_t) * static_cast<int64_t>(e),
                       cudaMemcpyDeviceToHost);
    // error =cudaMemcpy(csr_ind_host, dest_ind, sizeof(vertex_t)* static_cast<int64_t>(e),
    // cudaMemcpyDeviceToHost);
    error = cudaMemcpy(csr_ind_host, csrInd, sizeof(vertex_t) * static_cast<int64_t>(e),
                       cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
    // printf("came here 3\n");
    // std::cout << "num edges" << e << std::endl;

    // for (edge_t k =0; k< e; k++)
    //{
    // printf("%d %d\n", csrInd[k], dest_ind_host[k]);
    // std::cout  << csr_ind_host[k] <<" " <<dest_ind_host[k] << std::endl;
    //     }
    // printf("came here 4\n");

    num_of_threads_per_block = e;
    if (e > EC_MAX_THREADS_PER_BLOCK) {
      num_of_blocks = (int)ceil(e / (double)EC_MAX_THREADS_PER_BLOCK);
      num_of_threads_per_block = EC_MAX_THREADS_PER_BLOCK;
    }

    dim3 grid(num_of_blocks, 1, 1);
    dim3 threads(num_of_threads_per_block, 1, 1);
    auto t1 = std::chrono::high_resolution_clock::now();
    double intersect_start = gettimer(&kernel_time);
    jaccard_ec_unweighted<vertex_t, edge_t, weight_t>
        <<<num_of_blocks, num_of_threads_per_block>>>(n, e, csrPtr, csrInd, dest_ind, weight_j);
    error = cudaDeviceSynchronize();
    double intersect_stop = gettimer(&kernel_time);
    std::cout << "EC_Intersect Elapsed (s): " << intersect_stop - intersect_start << std::endl;
    auto t2 = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();

    cudaFree(dest_ind);
  } else { // Vertex-Centric
    cudaError_t error = cudaSuccess;
    weight_t *weight_i;
    error = cudaMalloc(&weight_i, static_cast<int64_t>(e) * sizeof(weight_t));
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
    weight_t *weight_s;
    error = cudaMalloc(&weight_s, static_cast<int64_t>(e) * sizeof(weight_t));
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
    weight_t *work;
    error = cudaMalloc(&work, static_cast<int64_t>(n) * sizeof(weight_t));
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
    dim3 nthreads, nblocks;
    int y = 4;

    // setup launch configuration
    nthreads.x = 32;
    nthreads.y = y;
    nthreads.z = 1;
    nblocks.x = 1;
    nblocks.y =
        std::min((size_t)(n + nthreads.y - 1) / nthreads.y, (size_t)vertex_t{CUDA_MAX_BLOCKS});
    nblocks.z = 1;

    // launch kernel
    error = cudaDeviceSynchronize();
    double rowsum_start = gettimer(&kernel_time);
    jaccard_row_sum<weighted, vertex_t, edge_t, weight_t>
        <<<nblocks, nthreads>>>(n, csrPtr, csrInd, weight_in, work);
    error = cudaDeviceSynchronize();
    double rowsum_stop = gettimer(&kernel_time);
    std::cout << "VC_RowSum Elapsed (s): " << rowsum_stop - rowsum_start << std::endl;
    if (error != cudaSuccess) std::cerr << "Error in jaccard_row_sum " << error << std::endl;
#ifdef DEBUG_2
    std::cout << "DEBUG: Post-RowSum Work matrix of " << n << " elements" << std::endl;
    weight_t *debug_work = new weight_t[n];
    cudaMemcpy(debug_work, work, static_cast<int64_t>(n) * sizeof(weight_t),
               cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; i++) {
      std::cout << debug_work[i] << std::endl;
    }
    delete debug_work;
#endif // DEBUG_2
    fill(e, weight_i, weight_t{0.0});
#ifdef DEBUG_2
    std::cout << "DEBUG: Post-Fill Weight_i matrix of " << e << " elements" << std::endl;
    weight_t *debug_wi = new weight_t[e];
    cudaMemcpy(debug_wi, weight_i, static_cast<int64_t>(e) * sizeof(weight_t),
               cudaMemcpyDeviceToHost);
    for (int i = 0; i < e; i++) {
      std::cout << debug_wi[i] << std::endl;
    }
    delete debug_wi;
#endif // DEBUG_2

    // setup launch configuration
    nthreads.x = 32 / y;
    nthreads.y = y;
    nthreads.z = 8;
    nblocks.x = 1;
    nblocks.y = 1;
    nblocks.z = std::min((size_t)(n + nthreads.z - 1) / nthreads.z,
                         (size_t)vertex_t{CUDA_MAX_BLOCKS}); // 1;

    // launch kernel
    double intersect_start = gettimer(&kernel_time);
    jaccard_is<weighted, vertex_t, edge_t, weight_t>
        <<<nblocks, nthreads>>>(n, csrPtr, csrInd, weight_in, work, weight_i, weight_s);
    error = cudaDeviceSynchronize(); // Added, not necessary
    double intersect_stop = gettimer(&kernel_time);
    std::cout << "VC_Intersect Elapsed (s): " << intersect_stop - intersect_start << std::endl;
    if (error != cudaSuccess) std::cerr << "Error in jaccard_is " << error << std::endl;
#ifdef DEBUG_2
    std::cout << "DEBUG: Post-IS Weight_i and Weight_s matrices of " << e << " elements"
              << std::endl;
    debug_wi = new weight_t[e];
    weight_t *debug_ws = new weight_t[e];
    cudaMemcpy(debug_wi, weight_i, static_cast<int64_t>(e) * sizeof(weight_t),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(debug_ws, weight_s, static_cast<int64_t>(e) * sizeof(weight_t),
               cudaMemcpyDeviceToHost);
    for (int i = 0; i < e; i++) {
      std::cout << debug_wi[i] << " " << debug_ws[i] << std::endl;
    }
    delete debug_wi;
    delete debug_ws;
#endif // DEBUG_2

    // setup launch configuration
    nthreads.x = std::min((size_t)e, (size_t)edge_t{CUDA_MAX_KERNEL_THREADS});
    nthreads.y = 1;
    nthreads.z = 1;
    nblocks.x =
        std::min((size_t)(e + nthreads.x - 1) / nthreads.x, (size_t)edge_t{CUDA_MAX_BLOCKS});
    nblocks.y = 1;
    nblocks.z = 1;

    // launch kernel
    double weights_start = gettimer(&kernel_time);
    jaccard_jw<weighted, vertex_t, edge_t, weight_t>
        <<<nblocks, nthreads>>>(e, weight_i, weight_s, weight_j);
    // FIXME, remove this
    // cudaMemcpy(weight_j, weight_s, sizeof(weight_t) * static_cast<int64_t>(e),
    // cudaMemcpyDeviceToDevice);
    error = cudaDeviceSynchronize(); // Added, not necessary
    double weights_stop = gettimer(&kernel_time);
    std::cout << "VC_Weights Elapsed (s): " << weights_stop - weights_start << std::endl;
    if (error != cudaSuccess) std::cerr << "Error in jaccard_jw " << error << std::endl;
    cudaFree(weight_i);
    cudaFree(weight_s);
    cudaFree(work);
  }
  return 0;
}

template <bool weighted, typename vertex_t, typename edge_t, typename weight_t>
int jaccard_pairs(vertex_t n, edge_t num_pairs, edge_t const *csrPtr, vertex_t const *csrInd,
                  vertex_t const *first_pair, vertex_t const *second_pair,
                  weight_t const *weight_in, weight_t *work, weight_t *weight_i, weight_t *weight_s,
                  weight_t *weight_j) {
  dim3 nthreads, nblocks;
  int y = 4;

  // setup launch configuration
  nthreads.x = 32;
  nthreads.y = y;
  nthreads.z = 1;
  nblocks.x = 1;
  nblocks.y =
      std::min((size_t)(n + nthreads.y - 1) / nthreads.y, (size_t)vertex_t{CUDA_MAX_BLOCKS});
  nblocks.z = 1;

  // launch kernel
  jaccard_row_sum<weighted, vertex_t, edge_t, weight_t>
      <<<nblocks, nthreads>>>(n, csrPtr, csrInd, weight_in, work);
  cudaDeviceSynchronize();

  // NOTE: initilized weight_i vector with 0.0
  // fill(num_pairs, weight_i, weight_t{0.0});

  // setup launch configuration
  nthreads.x = 32;
  nthreads.y = 1;
  nthreads.z = 8;
  nblocks.x = 1;
  nblocks.y = 1;
  nblocks.z =
      std::min((size_t)(n + nthreads.z - 1) / nthreads.z, (size_t)vertex_t{CUDA_MAX_BLOCKS}); // 1;

  // launch kernel
  jaccard_is_pairs<weighted, vertex_t, edge_t, weight_t><<<nblocks, nthreads>>>(
      num_pairs, csrPtr, csrInd, first_pair, second_pair, weight_in, work, weight_i, weight_s);

  // setup launch configuration
  nthreads.x = std::min((size_t)num_pairs, (size_t)edge_t{CUDA_MAX_KERNEL_THREADS});
  nthreads.y = 1;
  nthreads.z = 1;
  nblocks.x =
      std::min((size_t)(num_pairs + nthreads.x - 1) / nthreads.x, (size_t)edge_t{CUDA_MAX_BLOCKS});
  nblocks.y = 1;
  nblocks.z = 1;

  // launch kernel
  jaccard_jw<weighted, vertex_t, edge_t, weight_t>
      <<<nblocks, nthreads>>>(num_pairs, weight_i, weight_s, weight_j);

  return 0;
}
} // namespace detail

template <bool edge_centric, typename VT, typename ET, typename WT>
void jaccard(GraphCSRView<VT, ET, WT> const &graph, WT const *weights, WT *result) {
  CUGRAPH_EXPECTS(result != nullptr, "Invalid input argument: result pointer is NULL");
  if (weights == nullptr) {
    cugraph::detail::jaccard<edge_centric, false, VT, ET, WT>(graph.number_of_vertices,
                                                              graph.number_of_edges, graph.offsets,
                                                              graph.indices, weights, result);
  } else {
    cugraph::detail::jaccard<edge_centric, true, VT, ET, WT>(graph.number_of_vertices,
                                                             graph.number_of_edges, graph.offsets,
                                                             graph.indices, weights, result);
  }
}

template <typename VT, typename ET, typename WT>
void jaccard_list(GraphCSRView<VT, ET, WT> const &graph, WT const *weights, ET num_pairs,
                  VT const *first, VT const *second, WT *result) {
  CUGRAPH_EXPECTS(result != nullptr, "Invalid input argument: result pointer is NULL");
  CUGRAPH_EXPECTS(first != nullptr, "Invalid input argument: first is NULL");
  CUGRAPH_EXPECTS(second != nullptr, "Invalid input argument: second in NULL");

  WT *weight_i;
  cudaMalloc(&weight_i, static_cast<int64_t>(graph.number_of_edges) * sizeof(WT));
  fill(graph.number_of_edges, weight_i, (WT)0.0);
  WT *weight_s;
  cudaMalloc(&weight_s, static_cast<int64_t>(graph.number_of_edges) * sizeof(WT));
  WT *work;
  cudaMalloc(&work, static_cast<int64_t>(graph.number_of_vertices) * sizeof(WT));

  if (weights == nullptr) {
    cugraph::detail::jaccard_pairs<false, VT, ET, WT>(graph.number_of_vertices, num_pairs,
                                                      graph.offsets, graph.indices, first, second,
                                                      weights, work, weight_i, weight_s, result);
  } else {
    cugraph::detail::jaccard_pairs<true, VT, ET, WT>(graph.number_of_vertices, num_pairs,
                                                     graph.offsets, graph.indices, first, second,
                                                     weights, work, weight_i, weight_s, result);
  }
  cudaFree(weight_i);
  cudaFree(weight_s);
  cudaFree(work);
}

template void jaccard<true, int32_t, int32_t, float>(GraphCSRView<int32_t, int32_t, float> const &,
                                                     float const *, float *);
template void jaccard<false, int32_t, int32_t, float>(GraphCSRView<int32_t, int32_t, float> const &,
                                                      float const *, float *);
#ifndef DISABLE_DP_WEIGHT
template void
jaccard<true, int32_t, int32_t, double>(GraphCSRView<int32_t, int32_t, double> const &,
                                        double const *, double *);
template void
jaccard<false, int32_t, int32_t, double>(GraphCSRView<int32_t, int32_t, double> const &,
                                         double const *, double *);
#endif // DISABLE_DP_WEIGHT
#ifndef DISABLE_DP_INDEX
template void jaccard<true, int64_t, int64_t, float>(GraphCSRView<int64_t, int64_t, float> const &,
                                                     float const *, float *);
template void jaccard<false, int64_t, int64_t, float>(GraphCSRView<int64_t, int64_t, float> const &,
                                                      float const *, float *);
  #ifndef DISABLE_DP_WEIGHT
template void
jaccard<true, int64_t, int64_t, double>(GraphCSRView<int64_t, int64_t, double> const &,
                                        double const *, double *);
template void
jaccard<false, int64_t, int64_t, double>(GraphCSRView<int64_t, int64_t, double> const &,
                                         double const *, double *);
  #endif // DISABLE_DP_WEIGHT
#endif   // DISABLE_DP_INDEX
#ifndef DISABLE_LIST
template void jaccard_list<int32_t, int32_t, float>(GraphCSRView<int32_t, int32_t, float> const &,
                                                    float const *, int32_t, int32_t const *,
                                                    int32_t const *, float *);
  #ifndef DISABLE_DP_WEIGHT
template void jaccard_list<int32_t, int32_t, double>(GraphCSRView<int32_t, int32_t, double> const &,
                                                     double const *, int32_t, int32_t const *,
                                                     int32_t const *, double *);
  #endif // DISABLE_DP_WEIGHT
  #ifndef DISABLE_DP_INDEX
template void jaccard_list<int64_t, int64_t, float>(GraphCSRView<int64_t, int64_t, float> const &,
                                                    float const *, int64_t, int64_t const *,
                                                    int64_t const *, float *);
    #ifndef DISABLE_DP_WEIGHT
template void jaccard_list<int64_t, int64_t, double>(GraphCSRView<int64_t, int64_t, double> const &,
                                                     double const *, int64_t, int64_t const *,
                                                     int64_t const *, double *);
    #endif // DISABLE_DP_WEIGHT
  #endif   // DISABLE_DP_INDEX
#endif     // DISABLE_LIST

} // namespace cugraph
