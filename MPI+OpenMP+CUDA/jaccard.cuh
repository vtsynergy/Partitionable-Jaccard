/*
 * Original CUDA function prototypes Copyright (c) 2019-2021, NVIDIA CORPORATION.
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

#ifndef __JACCARD_CUH__
  #define __JACCARD_CUH__

  #include <sys/time.h>
double gettimer(struct timeval *timer);

template <typename T>
void fill(size_t n, T *x, T value);

/**
 * @brief     Compute jaccard similarity coefficient for all vertices
 *
 * Computes the Jaccard similarity coefficient for every pair of vertices in the graph
 * which are connected by an edge.
 *
 * @tparam edge-centric    Whether to use the edge-centric (true), or vertex-centric (false)
 * approach
 * @tparam VT              Type of vertex identifiers. Supported value : int (signed, 32-bit)
 * @tparam ET              Type of edge identifiers. Supported value : int (signed, 32-bit)
 * @tparam WT              Type of edge weights. Supported value : float or double.
 *
 * @param[in,out] inOutRows        The row of tiles to be intersected, also used for storing the
 * output weights
 * @param[in] inCols        The column (of a bidirectional, symmetric graph) of tiles to be
 * intersected, still row-major (i.e. interchangeable with tileRows)
 */
template <bool edge_centric, typename ET, typename VT, typename WT>
void jaccard(CSR_part<ET, VT, WT, true> &inOutRows, CSR_part<ET, VT, WT, false> const &inCols);

/**
 * @brief     Compute jaccard similarity coefficient for selected vertex pairs
 *
 * Computes the Jaccard similarity coefficient for each pair of specified vertices.
 * Vertices are specified as pairs where pair[n] = (first[n], second[n])
 *
 * @tparam edge-centric    Whether to use the edge-centric (true), or vertex-centric (false)
 * approach
 * @tparam VT              Type of vertex identifiers. Supported value : int (signed, 32-bit)
 * @tparam ET              Type of edge identifiers. Supported value : int (signed, 32-bit)
 * @tparam WT              Type of edge weights. Supported value : float or double.
 *
 * @param[in,out] graph        The input graph partition with all arrays on the device
 * @param[in] v_weights    The input vertex weights for weighted Jaccard, may be NULL for
 *                         unweighted Jaccard.
 * @param[in] num_pairs    The number of vertex ID pairs specified
 * @param[in] first        Device pointer to first vertex ID of each pair
 * @param[in] second       Device pointer to second vertex ID of each pair
 * caller
 */
template <typename VT, typename ET, typename WT>
void jaccard_list(CSR_part<ET, VT, WT, true> *graph, WT *v_weights, ET num_pairs, VT const *first,
                  VT const *second);
#endif
