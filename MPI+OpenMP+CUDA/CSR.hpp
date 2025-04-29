/*
 * Copyright (c) 2021-2026, Virginia Tech.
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
 */

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#ifndef __CSR_HPP__
  #define __CSR_HPP__
  #define CSR_BINARY_FORMAT_VERSION 2

  // Handwritten
  #ifndef __CUDACC__
    #define CU_ASSERT(cond, str)                                                                   \
      {                                                                                            \
        if (!((cond))) {                                                                           \
          fprintf(stderr, str);                                                                    \
          exit((cond));                                                                            \
        }                                                                                          \
      }
  #else
    #define CU_ASSERT(cond, str)                                                                   \
      {}
  #endif
  // From utilities/graph_utils.cuh
  #define CUDA_MAX_BLOCKS 65535
  //#define CUDA_MAX_BLOCKS 33554432
  #define CUDA_MAX_KERNEL_THREADS 256
  #define US
  #ifndef WEIGHT_TYPE
    #ifndef DISABLE_DP_WEIGHT
      #define WEIGHT_TYPE double
    #else
      #define WEIGHT_TYPE float
    #endif
  #endif

void * arrAlloc(size_t size);

typedef struct CSRFileHeader {
  std::int64_t binaryFormatVersion = CSR_BINARY_FORMAT_VERSION;
  std::int64_t numVerts = 0;
  std::int64_t numEdges = 0;
  ;
  struct alignas(alignof(std::int64_t)) flags {
    bool isWeighted : 1;      // Whether an edge-weight vector is present
    bool isZeroIndexed : 1;   // Whether the vertex indices start at 0 (true) or false (1)
    bool isDirected : 1;      // Whether the graph was original read as general (true) or symmetric
                              // (false)
    bool hasReverseEdges : 1; // Only used if !isDirected to indicate whether the file contains just
                              // one direction for each bidirectional edge (and thus needs reverse
                              // edges to be generated) or whether the reverse edges are already
                              // included
    bool isVertexT64 : 1; // Whether the vertex type is std::int64_t (8 bytes wide) or int32_t (4
                          // bytes wide
    bool isEdgeT64 : 1; // Whether the edge type is std::int64_t (8 bytes wide) or int32_t (4 bytes)
    bool isWeightT64 : 1; // whether the weight type is double (8 bytes wide) or float (4 bytes
                          // wide)
  #ifdef NO_CXX20
    long long zeroPad : 57; // Rely on the user to zero-initialize
  #else
    long long zeroPad : 57 = 0; // Make sure the remaining bits are initialized to zero (C++20)
  #endif
    bool operator==(const flags &rhs) const {
      return (this->isWeighted == rhs.isWeighted && this->isZeroIndexed == rhs.isZeroIndexed &&
              this->isDirected == rhs.isDirected && this->hasReverseEdges == rhs.hasReverseEdges &&
              this->isVertexT64 == rhs.isVertexT64 && this->isEdgeT64 == rhs.isEdgeT64 &&
              this->isWeightT64 == rhs.isWeightT64 && this->zeroPad == rhs.zeroPad);
    }
  } flags;

  bool operator==(const CSRFileHeader &rhs) const {
    return (this->binaryFormatVersion == rhs.binaryFormatVersion &&
            this->numVerts == rhs.numVerts && this->numEdges == rhs.numEdges &&
            this->flags == rhs.flags);
  }
} CSRFileHeader;

class CSR_base {
public:
  CSRFileHeader header;
  std::filesystem::path pathToFile = "";
  virtual void ToFile();
  virtual void FromFile(char *inFile);
  template <typename IDtype>
  void computeEqualVertexPartition(std::int64_t numParts, std::int64_t partID, IDtype &partStart,
                                   IDtype &partEnd);
  CSR_base *getEqualPartition(std::int64_t numParts, std::int64_t partID);
  virtual CSR_base *cloneForOutput(char *outFile);
  CSR_base *getNewArrays(); // Entrypoint returns an elaborated CSR_arrays type
private:
  template <typename ET>
  CSR_base *getNewArrays();
  template <typename ET, typename VT>
  CSR_base *getNewArrays();
  template <typename ET, typename VT, typename WT>
  CSR_base *getNewArrays();
  template <typename ET>
  CSR_base *getEqualPartition(std::int64_t numParts, std::int64_t partID);
  template <typename ET, typename VT>
  CSR_base *getEqualPartition(std::int64_t numParts, std::int64_t partID);
  template <typename ET, typename VT, typename WT>
  CSR_base *getEqualPartition(std::int64_t numParts, std::int64_t partID);
  template <typename ET, typename VT, typename WT, bool isWeighted>
  CSR_base *getEqualPartition(std::int64_t numParts, std::int64_t partID);
};

template <typename ET, typename VT, typename WT, bool isWeighted>
class CSR_arrays : public CSR_base {
public:
  ET *indices = nullptr;
  VT *offsets = nullptr;
  WT *weights = nullptr;
  bool arraysAreLoaded = false;
  CSR_arrays(CSR_base base);
  void ToFile() override;
  void FromFile(char *inFile) override;
  // TODO implement the getEqualPartition specialization
  CSR_base *cloneForOutput(char *outFile) override;
};

template <typename ET, typename VT, typename WT, bool isWeighted>
class CSR_part : public CSR_arrays<ET, VT, WT, isWeighted> {
public:
  std::int64_t numParts = 1;
  std::int64_t partID = 0;
  VT partStart = 0;                          // inclusive
  VT partEnd = this->header.numVerts;        // exclusive
  ET partStartIndices = 0;                   // inclusive
  ET partEndIndices = this->header.numEdges; // exclusive
  // implement the ToFile and FromFile specializations
  CSR_part(CSR_base base, int64_t numParts, int64_t partID);
  void ToFile() override;
  void FromFile(char *inFile) override;
  // TODO delete the getEqualPartition specialization
  //  implement the cloneForOutput specialization
  CSR_base *cloneForOutput(char *outFile) override;
};

#endif //__CSR_HPP__
