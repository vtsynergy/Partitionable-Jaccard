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
 * @brief The Jaccard core functionality
 *
 * @file jaccard.cu
 * ---------------------------------------------------------------------------**/

#include "CSR.hpp"
#include "jaccard.cuh"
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

//To prevent MPI ranks from overwriting
extern std::ofstream mpiout;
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
  fill_kernel<<<grid, block>>>(x, value, n);
  cudaError_t error = cudaStreamSynchronize(0);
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

template <typename vertex_t, typename edge_t, typename weight_t>
__global__ void jaccard_ec_scan(vertex_t numVerts, edge_t const *offsets, edge_t const offsetsRemap,
                                vertex_t const *indices, vertex_t const indicesRemap,
                                vertex_t *dest_ind) {
  edge_t tid, i;
  tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < numVerts) {
    edge_t low = offsets[tid] - indicesRemap;
    edge_t high = offsets[tid + 1] - indicesRemap;
    // Ni=csrPtr[tid+1]-csrPtr[tid];
    for (i = low; i < high; i++) {
      dest_ind[i] = tid + offsetsRemap;
    }
  }
}

template <typename vertex_t, typename edge_t, typename weight_t>
__global__ void jaccard_ec_intersect(vertex_t row_verts, edge_t row_edges, edge_t const *rowOffsets,
                                     edge_t const rowOffsetsStart, edge_t const rowOffsetsEnd,
                                     vertex_t const *rowIndices, vertex_t const rowIndicesStart,
                                     vertex_t const rowIndicesEnd, vertex_t const *rowDest_Ind,
                                     vertex_t col_verts, edge_t col_edges, edge_t const *colOffsets,
                                     edge_t const colOffsetsStart, edge_t const colOffsetsEnd,
                                     vertex_t const *colIndices, vertex_t const colIndicesStart,
                                     vertex_t const colIndicesEnd, vertex_t const *colDest_Ind,
                                     weight_t *weight_j) {
  edge_t tid, i, Ni, Nj;
  vertex_t row, col;
  vertex_t ref, cur, ref_col, cur_col;
  // weight_t ref_val, intersections=0;

  tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < row_edges) {
    col = rowIndices[tid];
    row = rowDest_Ind[tid];
    if (row >= rowOffsetsStart && row < rowOffsetsEnd && col >= colOffsetsStart &&
        col < colOffsetsEnd) {
      // Remap row and col IDs so they are usable as partitioned array indices
      row -= rowOffsetsStart;
      col -= colOffsetsStart;
      // Compute remapped start and ends for neighbors in the indices arrays
      edge_t rowStart = rowOffsets[row] - rowIndicesStart,
             rowEnd = rowOffsets[row + 1] - rowIndicesStart;
      edge_t colStart = colOffsets[col] - colIndicesStart,
             colEnd = colOffsets[col + 1] - colIndicesStart;
      Ni = rowEnd - rowStart;
      Nj = colEnd - colStart;
      edge_t refStart = colStart, refEnd = colEnd;
      edge_t curStart = rowStart, curEnd = rowEnd;
      const vertex_t *refIndices = colIndices;
      const vertex_t *curIndices = rowIndices;
      ref = col;
      cur = row;
      if (Ni < Nj) {
        refStart = rowStart, refEnd = rowEnd;
        curStart = colStart, curEnd = colEnd;
        refIndices = rowIndices;
        curIndices = colIndices;
        ref = row;
        cur = col;
      }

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
        for (i = refStart; i < refEnd; i++) {
          ref_col = refIndices[i];
          // binary search (column indices are sorted within each row)
          edge_t left = curStart;
          edge_t right = curEnd - 1;
          while (left <= right) {
            // edge_t middle = (left + right) >> 1;
            int64_t mid = int64_t(left);
            mid += int64_t(right);
            mid = mid >> 1;
            edge_t middle = static_cast<edge_t>((static_cast<int64_t>(left) + right) >> 1);
            cur_col = curIndices[middle];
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
        edge_t ref_idx = refStart, ref_end = refEnd - 1;
        edge_t cur_idx = curStart, cur_end = curEnd - 1;
        while (ref_idx <= ref_end && cur_idx <= cur_end) {
          cur_col = curIndices[cur_idx];
          ref_col = refIndices[ref_idx];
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
}
// Volume of neighboors (*weight_s)
//FIXME, doesn't use the edges param
template <typename vertex_t, typename edge_t, typename weight_t>
__global__ void jaccard_row_sum(vertex_t n, edge_t const *offsets, vertex_t const *edges,
                                weight_t *work) {
  vertex_t row;
  edge_t start, end, length;
  weight_t sum;

  for (row = threadIdx.y + blockIdx.y * blockDim.y; row < n; row += gridDim.y * blockDim.y) {
    start = offsets[row];
    end = offsets[row + 1];
    length = end - start;

    // compute row sums
    work[row] = static_cast<weight_t>(length);
  }
}

// Volume of intersections (*weight_i) and cumulated volume of neighboors (*weight_s)
template <typename vertex_t, typename edge_t, typename weight_t>
__global__ void
jaccard_is(vertex_t row_verts, edge_t row_edges, edge_t const *rowOffsets,
           edge_t const rowOffsetsStart, edge_t const rowOffsetsEnd, vertex_t const *rowIndices,
           vertex_t const rowIndicesStart, vertex_t const rowIndicesEnd, weight_t const *rowWork,
           vertex_t col_verts, edge_t col_edges, edge_t const *colOffsets,
           edge_t const colOffsetsStart, edge_t const colOffsetsEnd, vertex_t const *colIndices,
           vertex_t const colIndicesStart, vertex_t const colIndicesEnd, weight_t const *colWork,
           weight_t *weight_i, weight_t *weight_s) {
  edge_t i, j, Ni, Nj;
  vertex_t row, col;
  vertex_t ref, cur, ref_col, cur_col, match;
  weight_t ref_val;

  for (row = rowOffsetsStart + threadIdx.z + blockIdx.z * blockDim.z; row < rowOffsetsEnd;
       row += gridDim.z * blockDim.z) {
    vertex_t remappedRow = row - rowOffsetsStart; // Only for indexing into rowOffsets

    for (j = rowOffsets[remappedRow] + threadIdx.y + blockIdx.y * blockDim.y - rowIndicesStart;
         j < rowOffsets[remappedRow + 1] - rowIndicesStart; j += gridDim.y * blockDim.y) {
      col = rowIndices[j];
      if (col < colOffsetsStart || col >= colOffsetsEnd) {
        continue; // Skip, outside current tile
      }
      col -= colOffsetsStart; // Now remap
      // Compute remapped start and ends for neighbors in the indices arrays
      edge_t rowStart = rowOffsets[remappedRow] - rowIndicesStart,
             rowEnd = rowOffsets[remappedRow + 1] - rowIndicesStart;
      edge_t colStart = colOffsets[col] - colIndicesStart,
             colEnd = colOffsets[col + 1] - colIndicesStart;
      // find which row has least elements (and call it reference row)
      Ni = rowEnd - rowStart;
      Nj = colEnd - colStart;
      edge_t refStart = colStart, refEnd = colEnd;
      edge_t curStart = rowStart, curEnd = rowEnd;
      const vertex_t *refIndices = colIndices;
      const vertex_t *curIndices = rowIndices;
      ref = col;
      cur = row;
      if (Ni < Nj) {
        refStart = rowStart, refEnd = rowEnd;
        curStart = colStart, curEnd = colEnd;
        refIndices = rowIndices;
        curIndices = colIndices;
        ref = row;
        cur = col;
      }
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
      edge_t cur_idx = curStart, cur_end = curEnd - 1;
#endif

      // compute new sum weights
      weight_s[j] = rowWork[remappedRow] + colWork[col];

      // compute new intersection weights
      // search for the element with the same column index in the reference row
      for (i = refStart + threadIdx.x + blockIdx.x * blockDim.x; i < refEnd;
           i += gridDim.x * blockDim.x) {
        match = -1;
        ref_col = refIndices[i];
        ref_val = 1.0;

#ifdef LINEAR_SEARCH
        if (!useLinear) {
#endif
          // binary search (column indices are sorted within each row)
          edge_t left = curStart;
          edge_t right = curEnd - 1;
          while (left <= right) {
            edge_t middle = static_cast<edge_t>((static_cast<int64_t>(left) + right) >> 1);
            cur_col = curIndices[middle];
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
            cur_col = curIndices[cur_idx];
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
template <typename vertex_t, typename edge_t, typename weight_t>
__global__ void jaccard_is_pairs(edge_t num_pairs, edge_t const *csrPtr, vertex_t const *csrInd,
                                 vertex_t const *first_pair, vertex_t const *second_pair,
                                 weight_t *work, weight_t *weight_i, weight_t *weight_s) {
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
      ref_val = 1.0;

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
template <typename vertex_t, typename edge_t, typename weight_t>
__global__ void jaccard_jw(edge_t e, vertex_t const *rowIndices, edge_t const colOffsetsStart,
                           edge_t const colOffsetsEnd, weight_t const *weight_i,
                           weight_t const *weight_s, weight_t *weight_j) {
  edge_t j;
  weight_t Wi, Ws, Wu;

  for (j = threadIdx.x + blockIdx.x * blockDim.x; j < e; j += gridDim.x * blockDim.x) {
    vertex_t col = rowIndices[j];
    if (col >= colOffsetsStart && col < colOffsetsEnd) {
      Wi = weight_i[j];
      Ws = weight_s[j];
      Wu = Ws - Wi;
      weight_j[j] = (Wi / Wu);
    }
  }
}

template <bool edge_centric, typename edge_t, typename vertex_t, typename weight_t>
void jaccard(CSR_part<edge_t, vertex_t, weight_t, true> &inOutRows,
             CSR_part<edge_t, vertex_t, weight_t, false> const &inCols) {
  struct timeval tile_time;
  double tile_start, tile_stop;
  vertex_t row_verts = inOutRows.partEnd - inOutRows.partStart;
  vertex_t col_verts = inCols.partEnd - inCols.partStart;
  edge_t row_edges = inOutRows.partEndIndices - inOutRows.partStartIndices;
  edge_t col_edges = inCols.partEndIndices - inCols.partStartIndices;
  if constexpr (edge_centric) { // Edge-Centric
    struct timeval scan_time;
    struct timeval intersect_time;
    vertex_t *rowDest_ind, *colDest_ind;
    cudaError_t error = cudaSuccess;
    error = cudaMalloc(&rowDest_ind, static_cast<int64_t>(row_edges) * sizeof(vertex_t));
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
    error = cudaMalloc(&colDest_ind, static_cast<int64_t>(col_edges) * sizeof(vertex_t));
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }

#ifdef DEBUG_2
    vertex_t *rowDest_ind_host;
    vertex_t *colDest_ind_host;
    vertex_t *rowCsr_ind_host;
    vertex_t *colCsr_ind_host;
    rowDest_ind_host = (vertex_t *)malloc(sizeof(vertex_t) * static_cast<int64_t>(row_edges));
    colDest_ind_host = (vertex_t *)malloc(sizeof(vertex_t) * static_cast<int64_t>(col_edges));
    rowCsr_ind_host = (vertex_t *)malloc(sizeof(vertex_t) * static_cast<int64_t>(row_edges));
    colCsr_ind_host = (vertex_t *)malloc(sizeof(vertex_t) * static_cast<int64_t>(col_edges));
#endif
    // Make execution Parameters according to the number of nodes
    // Distribute threads across multiple Blocks if necessary
    // Scan the rows
    int num_of_blocks = 1;
    int num_of_threads_per_block = row_verts;
    if (row_verts > EC_MAX_THREADS_PER_BLOCK) {
      num_of_blocks = (int)ceil(row_verts / (double)EC_MAX_THREADS_PER_BLOCK);
      num_of_threads_per_block = EC_MAX_THREADS_PER_BLOCK;
    }
    tile_start = gettimer(&tile_time);
    double scan_start = gettimer(&scan_time);
    jaccard_ec_scan<vertex_t, edge_t, weight_t><<<num_of_blocks, num_of_threads_per_block>>>(
        row_verts, inOutRows.offsets, inOutRows.partStart, inOutRows.indices,
        inOutRows.partStartIndices, rowDest_ind);
    error = cudaStreamSynchronize(0);
    if (error != cudaSuccess) std::cerr << "sync error " << error << std::endl;
    // Scan the columns
    num_of_threads_per_block = col_verts;
    if (col_verts > EC_MAX_THREADS_PER_BLOCK) {
      num_of_blocks = (int)ceil(col_verts / (double)EC_MAX_THREADS_PER_BLOCK);
      num_of_threads_per_block = EC_MAX_THREADS_PER_BLOCK;
    }
    scan_start = gettimer(&scan_time);
    jaccard_ec_scan<vertex_t, edge_t, weight_t><<<num_of_blocks, num_of_threads_per_block>>>(
        col_verts, inCols.offsets, inCols.partStart, inCols.indices, inCols.partStartIndices,
        colDest_ind);
    error = cudaStreamSynchronize(0);
    double scan_stop = gettimer(&scan_time);
    scan_stop = gettimer(&scan_time);
  #pragma omp critical(cout)
    mpiout << "EC_Scan Elapsed (s): " << scan_stop - scan_start << std::endl;
    if (error != cudaSuccess) std::cerr << "sync error " << error << std::endl;
#ifdef DEBUG_2
    error = cudaMemcpy(rowDest_ind_host, rowDest_ind,
                       sizeof(vertex_t) * static_cast<int64_t>(row_edges), cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
    error = cudaMemcpy(colDest_ind_host, colDest_ind,
                       sizeof(vertex_t) * static_cast<int64_t>(col_edges), cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
    error = cudaMemcpy(rowCsr_ind_host, inOutRows.indices,
                       sizeof(vertex_t) * static_cast<int64_t>(row_edges), cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
    error = cudaMemcpy(csr_ind_host, inCols.indices,
                       sizeof(vertex_t) * static_cast<int64_t>(col_edges), cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
#endif

    num_of_threads_per_block = inOutRows.header.numEdges;
    if (row_edges > EC_MAX_THREADS_PER_BLOCK) {
      num_of_blocks = (int)ceil(row_edges / (double)EC_MAX_THREADS_PER_BLOCK);
      num_of_threads_per_block = EC_MAX_THREADS_PER_BLOCK;
    }

    dim3 grid(num_of_blocks, 1, 1);
    dim3 threads(num_of_threads_per_block, 1, 1);
    auto t1 = std::chrono::high_resolution_clock::now();
    double intersect_start = gettimer(&intersect_time);
    jaccard_ec_intersect<vertex_t, edge_t, weight_t><<<num_of_blocks, num_of_threads_per_block>>>(
        row_verts, row_edges, inOutRows.offsets, inOutRows.partStart, inOutRows.partEnd,
        inOutRows.indices, inOutRows.partStartIndices, inOutRows.partEndIndices, rowDest_ind,
        col_verts, col_edges, inCols.offsets, inCols.partStart, inCols.partEnd, inCols.indices,
        inCols.partStartIndices, inCols.partEndIndices, colDest_ind, inOutRows.weights);
    error = cudaStreamSynchronize(0);
    double intersect_stop = gettimer(&intersect_time);
    intersect_stop = gettimer(&intersect_time);
    tile_stop = gettimer(&tile_time);
  #pragma omp critical(cout)
    mpiout << "EC_Intersect Elapsed (s): " << intersect_stop - intersect_start << std::endl;
    auto t2 = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();

#ifdef DEBUG
  #pragma omp critical(cout)
    mpiout << "Total time spent for APJS computation (us)" << duration << "\n";
  #pragma omp critical(cout)
    mpiout << "PPPS: " << (float)(inOutRows.header.numEdges) / (float)(2 * duration) << "\n";
    if (error != cudaSuccess) std::cerr << "sync error " << error << std::endl;
    weight_t *w_host;
    w_host = (weight_t *)malloc(sizeof(weight_t) * static_cast<int64_t>(row_edges));
    error = cudaMemcpy(w_host, inOutRows.weights,
                       sizeof(weight_t) * static_cast<int64_t>(row_edges), cudaMemcpyDeviceToHost);
    weight_t thresh = 0.00001;
    int count = 0;
    for (edge_t k = 0; k < row_edges; k++) {
      if (w_host[k] > thresh) count++;
  #ifdef DEBUG_2
  #pragma omp critical(cout)
      mpiout << dest_ind_host[k] << " " << csr_ind_host[k] << " " << w_host[k] << std::endl;
  #endif
    }
  #pragma omp critical(cout)
    mpiout << "non zero pairs" << count << std::endl;
#endif

    cudaFree(rowDest_ind);
    cudaFree(colDest_ind);
  } else { // Vertex-Centric
    struct timeval rowsum_time;
    struct timeval intersect_time;
    struct timeval weights_time;
    cudaError_t error = cudaSuccess;
    weight_t *weight_i;
    error = cudaMalloc(&weight_i, static_cast<int64_t>(row_edges) * sizeof(weight_t));
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
    weight_t *weight_s;
    error = cudaMalloc(&weight_s, static_cast<int64_t>(row_edges) * sizeof(weight_t));
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
    weight_t *rowWork;
    error = cudaMalloc(&rowWork, static_cast<int64_t>(row_edges) * sizeof(weight_t));
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
    weight_t *colWork;
    error = cudaMalloc(&colWork, static_cast<int64_t>(col_edges) * sizeof(weight_t));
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
    nblocks.y = std::min((size_t)(row_verts + nthreads.y - 1) / nthreads.y,
                         (size_t)vertex_t{CUDA_MAX_BLOCKS});
    nblocks.z = 1;

    // launch kernel
    // For 2-chunk partitionable, the kernel doesn't actually need modification, we just need to
    // call it twice
    tile_start = gettimer(&tile_time);
    double rowsum_start = gettimer(&rowsum_time);
    jaccard_row_sum<vertex_t, edge_t, weight_t>
        <<<nblocks, nthreads>>>(row_verts, inOutRows.offsets, inOutRows.indices, rowWork);
    error = cudaStreamSynchronize(0);
    if (error != cudaSuccess) std::cerr << "Error in row jaccard_row_sum " << error << std::endl;
    nblocks.y = std::min((size_t)(col_verts + nthreads.y - 1) / nthreads.y,
                         (size_t)vertex_t{CUDA_MAX_BLOCKS});
    jaccard_row_sum<vertex_t, edge_t, weight_t>
        <<<nblocks, nthreads>>>(col_verts, inCols.offsets, inCols.indices, colWork);
    error = cudaStreamSynchronize(0);
    if (error != cudaSuccess) std::cerr << "Error in col jaccard_row_sum " << error << std::endl;
    double rowsum_stop = gettimer(&rowsum_time);
  #pragma omp critical(cout)
    mpiout << "VC_RowSum Elapsed (s): " << rowsum_stop - rowsum_start << std::endl;
#ifdef DEBUG_2
  #pragma omp critical(cout)
    mpiout << "DEBUG: Post-RowSum Work matrix of " << row_verts << " elements" << std::endl;
    weight_t *debug_work = new weight_t[row_verts];
    cudaMemcpy(debug_work, rowWork, static_cast<int64_t>(row_verts) * sizeof(weight_t),
               cudaMemcpyDeviceToHost);
    for (int i = 0; i < row_verts; i++) {
  #pragma omp critical(cout)
      mpiout << debug_Rwork[i] << std::endl;
    }
    delete debug_work;
  #pragma omp critical(cout)
    mpiout << "DEBUG: Post-RowSum Work matrix of " << col_verts << " elements" << std::endl;
    ebug_work = new weight_t[col_verts];
    cudaMemcpy(debug_work, work, static_cast<int64_t>(col_verts) * sizeof(weight_t),
               cudaMemcpyDeviceToHost);
    for (int i = 0; i < col_verts; i++) {
  #pragma omp critical(cout)
      mpiout << debug_work[i] << std::endl;
    }
    delete debug_work;
#endif // DEBUG_2
    // FIXME: Fill can't be here, needs to be at tileRow scope. Move it?
    struct timeval fill_time;
    double fill_start = gettimer(&fill_time);
    fill(row_edges, weight_i, weight_t{0.0});
    double fill_stop = gettimer(&fill_time);
    #pragma omp critical(cout)
    mpiout << "VC_Fill Elapsed (s): " << fill_stop - fill_start << std::endl;
#ifdef DEBUG_2
  #pragma omp critical(cout)
    mpiout << "DEBUG: Post-Fill Weight_i matrix of " << inOutRows.header.numEdges << " elements"
              << std::endl;
    weight_t *debug_wi = new weight_t[inOutRows.header.numEdges];
    cudaMemcpy(debug_wi, weight_i,
               static_cast<int64_t>(inOutRows.header.numEdges) * sizeof(weight_t),
               cudaMemcpyDeviceToHost);
    for (int i = 0; i < inOutRows.header.numEdges; i++) {
  #pragma omp critical(cout)
      mpiout << debug_wi[i] << std::endl;
    }
    delete debug_wi;
#endif // DEBUG_2

    // setup launch configuration
    nthreads.x = 32 / y;
    nthreads.y = y;
    nthreads.z = 8;
    nblocks.x = 1;
    nblocks.y = 1;
    nblocks.z = std::min((size_t)(std::min(row_verts, col_verts) + nthreads.z - 1) / nthreads.z,
                         (size_t)vertex_t{CUDA_MAX_BLOCKS}); // 1;

    // launch kernel
    double intersect_start = gettimer(&intersect_time);
    jaccard_is<vertex_t, edge_t, weight_t><<<nblocks, nthreads>>>(
        row_verts, row_edges, inOutRows.offsets, inOutRows.partStart, inOutRows.partEnd,
        inOutRows.indices, inOutRows.partStartIndices, inOutRows.partEndIndices, rowWork, col_verts,
        col_edges, inCols.offsets, inCols.partStart, inCols.partEnd, inCols.indices,
        inCols.partStartIndices, inCols.partEndIndices, colWork, weight_i, weight_s);
    error = cudaStreamSynchronize(0); // Added, not necessary
    double intersect_stop = gettimer(&intersect_time);
  #pragma omp critical(cout)
    mpiout << "VC_Intersect Elapsed (s): " << intersect_stop - intersect_start << std::endl;
    if (error != cudaSuccess) std::cerr << "Error in jaccard_is " << error << std::endl;
#ifdef DEBUG_2
  #pragma omp critical(cout)
    mpiout << "DEBUG: Post-IS Weight_i and Weight_s matrices of " << row_edges << " elements"
              << std::endl;
    debug_wi = new weight_t[row_edges];
    weight_t *debug_ws = new weight_t[row_edges];
    cudaMemcpy(debug_wi, weight_i, static_cast<int64_t>(row_edges) * sizeof(weight_t),
               cudaMemcpyDeviceToHost);
    cudaMemcpy(debug_ws, weight_s, static_cast<int64_t>(row_edges) * sizeof(weight_t),
               cudaMemcpyDeviceToHost);
    for (int i = 0; i < row_edges; i++) {
  #pragma omp critical(cout)
      mpiout << debug_wi[i] << " " << debug_ws[i] << std::endl;
    }
    delete debug_wi;
    delete debug_ws;
#endif // DEBUG_2

    // setup launch configuration
    nthreads.x = std::min((size_t)row_edges, (size_t)edge_t{CUDA_MAX_KERNEL_THREADS});
    nthreads.y = 1;
    nthreads.z = 1;
    nblocks.x = std::min((size_t)(row_edges + nthreads.x - 1) / nthreads.x,
                         (size_t)edge_t{CUDA_MAX_BLOCKS});
    nblocks.y = 1;
    nblocks.z = 1;

    // launch kernel
    double weights_start = gettimer(&weights_time);
    jaccard_jw<vertex_t, edge_t, weight_t>
        <<<nblocks, nthreads>>>(row_edges, inOutRows.indices, inCols.partStart, inCols.partEnd,
                                weight_i, weight_s, inOutRows.weights);
    error = cudaStreamSynchronize(0); // Added, not necessary
    double weights_stop = gettimer(&weights_time);
    tile_stop = gettimer(&tile_time);
  #pragma omp critical(cout)
    mpiout << "VC_Weights Elapsed (s): " << weights_stop - weights_start << std::endl;
    if (error != cudaSuccess) std::cerr << "Error in jaccard_jw " << error << std::endl;
    cudaFree(weight_i);
    cudaFree(weight_s);
    cudaFree(rowWork);
    cudaFree(colWork);
  }
  #pragma omp critical(cout)
    mpiout << "Tile Elapsed (s): " << tile_stop - tile_start << std::endl;
}

template <typename edge_t, typename vertex_t, typename weight_t>
void jaccard_list(CSR_part<edge_t, vertex_t, weight_t, true> const &graph, edge_t num_pairs,
                  vertex_t const *first_pair, vertex_t const *second_pair) {

  weight_t *weight_i;
  cudaMalloc(&weight_i, static_cast<int64_t>(graph.header.numEdges) * sizeof(weight_t));
  fill(graph.number_of_edges, weight_i, (weight_t)0.0);
  weight_t *weight_s;
  cudaMalloc(&weight_s, static_cast<int64_t>(graph.header.numEdges) * sizeof(weight_t));
  weight_t *work;
  cudaMalloc(&work, static_cast<int64_t>(graph.header.numVerts) * sizeof(weight_t));

  vertex_t n = graph.header.numVerts;
  edge_t const *csrPtr = graph.offsets;
  vertex_t const *csrInd = graph.indices;
  weight_t *weight_j = graph.weights;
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
  jaccard_row_sum<vertex_t, edge_t, weight_t><<<nblocks, nthreads>>>(n, csrPtr, csrInd, work);
  cudaStreamSynchronize(0);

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
  jaccard_is_pairs<vertex_t, edge_t, weight_t><<<nblocks, nthreads>>>(
      num_pairs, csrPtr, csrInd, first_pair, second_pair, work, weight_i, weight_s);

  // setup launch configuration
  nthreads.x = std::min((size_t)num_pairs, (size_t)edge_t{CUDA_MAX_KERNEL_THREADS});
  nthreads.y = 1;
  nthreads.z = 1;
  nblocks.x =
      std::min((size_t)(num_pairs + nthreads.x - 1) / nthreads.x, (size_t)edge_t{CUDA_MAX_BLOCKS});
  nblocks.y = 1;
  nblocks.z = 1;

  // launch kernel
  jaccard_jw<vertex_t, edge_t, weight_t>
      <<<nblocks, nthreads>>>(num_pairs, weight_i, weight_s, weight_j);

  cudaFree(weight_i);
  cudaFree(weight_s);
  cudaFree(work);
}

template void
fill<float>(size_t n, float *x, float value);

template void
jaccard<true, int32_t, int32_t, float>(CSR_part<int32_t, int32_t, float, true> &,
                                       CSR_part<int32_t, int32_t, float, false> const &);
template void
jaccard<false, int32_t, int32_t, float>(CSR_part<int32_t, int32_t, float, true> &,
                                        CSR_part<int32_t, int32_t, float, false> const &);
#ifndef DISABLE_DP_WEIGHT
template void
fill<double>(size_t n, double *x, double value);

template void
jaccard<true, int32_t, int32_t, double>(GraphCSRView<int32_t, int32_t, double, true> const &,
                                        double const *, double *);
template void
jaccard<false, int32_t, int32_t, double>(GraphCSRView<int32_t, int32_t, double, true> const &,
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
