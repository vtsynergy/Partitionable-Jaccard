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

#include "CSR.hpp"
#include "filetypes.hpp"
#include "jaccard.cuh"
#include <chrono>
#include <cstring>
#include <cuda_runtime.h>
#include <iostream>
#include <mpi.h>
#include <omp.h>
#include <thread>
#include <vector>
#include <unistd.h>
//Align allocs to hugepages

// FIXME: To make it apples-to-apples we have to remove a number of things
//  The vertex-weighted mode and all the preprocessing that goes into it
//  The list-based mode

#ifndef WEIGHT_TYPE
  #ifndef DISABLE_DP_WEIGHT
    #define WEIGHT_TYPE double
  #else
    #define WEIGHT_TYPE float
  #endif
#endif

//To prevent MPI ranks from overwriting
std::ofstream mpiout;

template <typename vertex_t>
__global__ void presum_kernel(vertex_t *indices, vertex_t n) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid < n) {
    indices[tid] = tid;
  }
}

template <typename vertex_t, typename edge_t, typename weight_t, bool isWeighted>
void cudaAllocateCSR(CSR_arrays<edge_t, vertex_t, weight_t, isWeighted> *arr) {
  cudaError_t error = cudaSuccess;
  int64_t allocVerts = static_cast<int64_t>(arr->header.numVerts) + 1;
  int64_t allocEdges = static_cast<int64_t>(arr->header.numEdges);
  CSR_part<edge_t, vertex_t, weight_t, isWeighted> *arr_part =
      dynamic_cast<CSR_part<edge_t, vertex_t, weight_t, isWeighted> *>(arr);
  if (arr_part != nullptr) {
    allocVerts = arr_part->partEnd - arr_part->partStart + 1;
    allocEdges = arr_part->partEndIndices - arr_part->partStartIndices;
  }
  error = cudaMalloc(&(arr->offsets), sizeof(int32_t) * allocVerts);
  if (error != cudaSuccess) {
    std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
    error = cudaSuccess;
  }
  error = cudaMalloc(&(arr->indices), sizeof(int32_t) * allocEdges);
  if (error != cudaSuccess) {
    std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
    error = cudaSuccess;
  }
  if constexpr (isWeighted) {
    error = cudaMalloc(&(arr->weights), sizeof(WEIGHT_TYPE) * allocEdges);
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
  }
}

template <typename vertex_t, typename edge_t, typename weight_t, bool srcIsWeighted,
          bool dstIsWeighted>
void cudaMemcpyCSR(CSR_arrays<edge_t, vertex_t, weight_t, dstIsWeighted> *dst,
                   CSR_arrays<edge_t, vertex_t, weight_t, srcIsWeighted> *src,
                   enum cudaMemcpyKind dir) {
  cudaError_t error = cudaSuccess;
  int64_t copyVerts = static_cast<int64_t>(dst->header.numVerts) + 1;
  int64_t copyEdges = static_cast<int64_t>(dst->header.numEdges);
  CSR_part<edge_t, vertex_t, weight_t, dstIsWeighted> *dst_part =
      dynamic_cast<CSR_part<edge_t, vertex_t, weight_t, dstIsWeighted> *>(dst);
  CSR_part<edge_t, vertex_t, weight_t, srcIsWeighted> *src_part =
      dynamic_cast<CSR_part<edge_t, vertex_t, weight_t, srcIsWeighted> *>(src);
  if (dst_part != nullptr && src_part != nullptr) {
    copyVerts = ((dst_part->partEnd - dst_part->partStart > src_part->partEnd - src_part->partStart)
                     ? src_part->partEnd - src_part->partStart
                     : dst_part->partEnd - dst_part->partStart) +
                1;
    copyEdges = ((dst_part->partEndIndices - dst_part->partStartIndices >
                  src_part->partEndIndices - src_part->partStartIndices)
                     ? src_part->partEndIndices - src_part->partStartIndices
                     : dst_part->partEndIndices - dst_part->partStartIndices);
  }

  if (dst->offsets != nullptr && src->offsets != nullptr)
    error = cudaMemcpy(dst->offsets, src->offsets, sizeof(edge_t) * copyVerts, dir);
  if (error != cudaSuccess) {
    std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
    error = cudaSuccess;
  }
  if (dst->indices != nullptr && src->indices != nullptr)
    error = cudaMemcpy(dst->indices, src->indices, sizeof(vertex_t) * copyEdges, dir);
  if (error != cudaSuccess) {
    std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
    error = cudaSuccess;
  }
  if constexpr (srcIsWeighted && dstIsWeighted) {
    error = cudaMemcpy(dst->weights, src->weights, sizeof(weight_t) * copyEdges, dir);
    if (error != cudaSuccess) {
      std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
      error = cudaSuccess;
    }
  }
}

typedef enum {
  noChoice = 0,
  isForced = 1,
  ec_coarse = 2,
  vc_coarse = 4,
  undefined = -1
} implSelect;

implSelect selectImplementation() {
  implSelect retVal = noChoice;
  char *force_ec = std::getenv("JACCARD_FORCE_EDGE_CENTRIC");
  if (force_ec != nullptr) {
    retVal = (implSelect)(ec_coarse | isForced);
  }
  char *force_vc = std::getenv("JACCARD_FORCE_VERTEX_CENTRIC");
  if (force_vc != nullptr) {
    retVal = (implSelect)(vc_coarse | isForced);
  }
  return retVal;
}

int64_t gpuMaxVRAM = 77309411328; //(90% of 80GB)
//int64_t gpuMaxVRAM = 15461882265; //(90% of 16GB)
//int64_t gpuMaxVRAM = 23192823398; //(90% of 24GB)
volatile int64_t *vramCounters;
void reserveVRAM(volatile int64_t &counter, int64_t relBytes) {
  // FIXME This could be more efficient with a CAS loop
  bool success = false;
  while (!success) {
#pragma omp flush(counter)
    if (counter + relBytes < gpuMaxVRAM) {
#pragma omp critical(VRAM)
      {
        counter += relBytes;
        if (counter < gpuMaxVRAM) {
          success = true;
        } else {
          counter -= relBytes;
        }
      }
    } else {
#pragma omp taskyield
      std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
  }
}
void releaseVRAM(volatile int64_t &counter, int64_t relBytes) {
// FIXME This could be more efficient with a CAS loop
#pragma omp critical(VRAM)
  { counter -= relBytes; }
}

inline int sgn(int x) {
  return (x > 0) - (x < 0);
}
int safeWriteSleepUSec = 1;
int32_t safeWriteLock = 0;
void safeWrite(MPI_Win win, CSR_part<int32_t, int32_t, WEIGHT_TYPE, true> *data) {
  int myRank;
  int ranks;
  int err = MPI_SUCCESS;
  err = MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  if (err != MPI_SUCCESS) {
  #pragma omp critical(cout)
      mpiout << "MPI Error on " << __LINE__ << ": " << err << std::endl;
      err = MPI_SUCCESS;
  }
  err = MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
  if (err != MPI_SUCCESS) {
  #pragma omp critical(cout)
      mpiout << "MPI Error on " << __LINE__ << ": " << err << std::endl;
      err = MPI_SUCCESS;
  }
  myRank = (myRank == 0 ? ranks : myRank);         // replace rank 0's reserved value
  myRank = ((myRank & 1 != 0) ? -myRank : myRank); // replace odd ranks' values
  int32_t cur = 0; //This is what it's globally initialized to, if the first CAS shows its not that, then we'll have a new value
  while (true) {
    int mySleepUSec = safeWriteSleepUSec;
    if (cur == 0 || sgn(cur) == sgn(myRank)) { // try to acquire
      int32_t newVal = cur + myRank;
      int32_t oldCur = cur;
      err = MPI_Compare_and_swap(&newVal, &oldCur, &cur, MPI_INT32_T, 0, 0, win);
  if (err != MPI_SUCCESS) {
  #pragma omp critical(cout)
      mpiout << "MPI Error on " << __LINE__ << ": " << err << std::endl;
      err = MPI_SUCCESS;
  }
      err = MPI_Win_flush(0, win);
  if (err != MPI_SUCCESS) {
  #pragma omp critical(cout)
      mpiout << "MPI Error on " << __LINE__ << ": " << err << std::endl;
      err = MPI_SUCCESS;
  }
      if (oldCur == cur) { // Success
        mySleepUSec = safeWriteSleepUSec;
        cur = newVal;
        struct timeval partWrite_time, writeSync_time;
        double partWrite_start = gettimer(&partWrite_time);
        data->ToFile(); // Write
        double writeSync_start = gettimer(&writeSync_time);
        sync();
        double writeSync_stop = gettimer(&writeSync_time);
        double partWrite_stop = gettimer(&partWrite_time);
#pragma omp critical(cout)
        mpiout << "Partition_WriteSync Elapsed (s): " << writeSync_stop - writeSync_start << std::endl;
#pragma omp critical(cout)
        mpiout << "Partition_WriteIO Elapsed (s): " << partWrite_stop - partWrite_start << std::endl;
        while (true) {
          newVal = cur - myRank;
          oldCur = cur;
          err = MPI_Compare_and_swap(&newVal, &oldCur, &cur, MPI_INT32_T, 0, 0, win);
  if (err != MPI_SUCCESS) {
  #pragma omp critical(cout)
      mpiout << "MPI Error on " << __LINE__ << ": " << err << std::endl;
      err = MPI_SUCCESS;
  }
          err = MPI_Win_flush(0, win);
  if (err != MPI_SUCCESS) {
  #pragma omp critical(cout)
      mpiout << "MPI Error on " << __LINE__ << ": " << err << std::endl;
      err = MPI_SUCCESS;
  }
          if (oldCur == cur) { // success
            return;
          }
          std::this_thread::sleep_for(std::chrono::microseconds(safeWriteSleepUSec));
          mySleepUSec = mySleepUSec << 1;
        }
      }
    }
//#pragma omp critical(cout)
//    mpiout << myRank << " failed to acquire writeLock" << std::endl;
    std::this_thread::sleep_for(std::chrono::microseconds(safeWriteSleepUSec));
    mySleepUSec = mySleepUSec << 1;
    //This Get is required, otherwise the process won't know when the semaphore has cleared of competing ranks
    err = MPI_Get(&cur, 1, MPI_INT32_T, 0, 0, 1, MPI_INT32_T, win);
    // err = MPI_Get_accumulate(NULL, 0, MPI_INT32_T, &cur, 1, MPI_INT32_T, 0, 0, 1, MPI_INT32_T, MPI_NO_OP, win);
  if (err != MPI_SUCCESS) {
  #pragma omp critical(cout)
      mpiout << "MPI Error on " << __LINE__ << ": " << err << std::endl;
      err = MPI_SUCCESS;
  }
      err = MPI_Win_flush(0, win);
  if (err != MPI_SUCCESS) {
  #pragma omp critical(cout)
      mpiout << "MPI Error on " << __LINE__ << ": " << err << std::endl;
      err = MPI_SUCCESS;
  }
  }
}

int main(int argc, char *argv[]) {

  // Initialize MPI
  int threadSupported = MPI_THREAD_SINGLE;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &threadSupported);
  if (threadSupported != MPI_THREAD_MULTIPLE) {
    std::cerr << "Require MPI support for operations from arbitrary threads (MPI_THREAD_MULTIPLE), "
                 "but not present, aborting"
              << std::endl;
    exit(threadSupported);
  }
  cudaSetDevice(0); //Explicitly initialize the CUDA runtime
  cudaFree(0); //Explicitly initialize the runtime
  //Timers start after MPI and CUDA init, beacuse Chapel user main starts after GASNet and GPU initialization
  struct timeval userMain_time;
  double userMain_start = gettimer(&userMain_time);
  // Open the specified file for reading
  // TODO arg bounds safety
  graphFileType inType = other, outType = other;
  if (std::filesystem::path(argv[1]).extension() == ".csr") inType = csr;
  if (std::filesystem::path(argv[2]).extension() == ".csr") outType = csr;
  bool keepReverseEdges = true;
  bool isWeighted = false, isDirected = false, hasReverseEdges = false, isZeroIndexed = false;
  if (inType != csr || outType != csr) {
    std::cerr
        << "Error: Supported CSR is the only supported format, use fileConvert to pre/postprocess";
    exit(1);
  }
  int numParts = 2;
  if (argc >= 4) {
    numParts = atoi(argv[3]);
  }
  int ranks = 1;
  int myRank = 1;
  MPI_Group globalGroup;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
  MPI_Comm_group(MPI_COMM_WORLD, &globalGroup);
  mpiout = std::ofstream(std::filesystem::path(argv[2]).concat(".rank" + std::to_string(myRank) + ".log"), std::ofstream::out | std::ofstream::trunc);

  // TODO Get gpusPerRank from CUDA
  int gpusPerRank = 0;
  cudaGetDeviceCount(&gpusPerRank);
  vramCounters = new volatile int64_t[gpusPerRank];
  for (int i = 0; i < gpusPerRank; i++)
    vramCounters[i] = 0;

  // Just the high-level, concrete descriptor
  CSR_base inBase;
  inBase.FromFile(argv[1]); // Every rank should read the input header
  {                         // MPI rank scope
    if (myRank == 0) {
      inBase.cloneForOutput(argv[2])->ToFile(); // Populate the output headers
    }
    // Need to have a local array of all rows
    CSR_part<int32_t, int32_t, WEIGHT_TYPE, false> **sharedRows =
        new CSR_part<int32_t, int32_t, WEIGHT_TYPE, false> *[numParts];
    // NFS safeWrite window
    MPI_Win safeWriteWin;
    MPI_Win_create(&safeWriteLock, (MPI_Aint)(sizeof(int32_t)), sizeof(int32_t), MPI_INFO_NULL,
                   MPI_COMM_WORLD, &safeWriteWin);
    MPI_Win_lock_all(0, safeWriteWin);
    MPI_Win_sync(safeWriteWin);
    // Offset-related window
    MPI_Win *rowWinOffsets = new MPI_Win[numParts];  // The long buffer's window
    MPI_Aint *rowOffDisps = new MPI_Aint[numParts];  // The displacement memory
    MPI_Win *rowWinOffDisps = new MPI_Win[numParts]; // The window for displacement memory
    // Indices-related windows
    MPI_Win *rowWinIndices = new MPI_Win[numParts]; // The long buffer's window
    MPI_Win *rowWinStartIndices =
        new MPI_Win[numParts];                         // Window for reading the index start offset
    MPI_Win *rowWinEndIndices = new MPI_Win[numParts]; // Window for reading the index end offset
    MPI_Aint *rowIdxDisps = new MPI_Aint[numParts];    // The displacement memory
    MPI_Win *rowWinIdxDisps = new MPI_Win[numParts];   // the window for displacement memory

    for (int tileRow = 0; tileRow < numParts; tileRow++) {
      sharedRows[tileRow] = reinterpret_cast<CSR_part<int32_t, int32_t, WEIGHT_TYPE, false> *>(
          inBase.getEqualPartition(numParts, tileRow));
      // Turn the two indices counters of the pointed-to instances into windows
      MPI_Win_create(&sharedRows[tileRow]->partStartIndices, (MPI_Aint)(sizeof(int32_t)),
                     sizeof(int32_t), MPI_INFO_NULL, MPI_COMM_WORLD, &rowWinStartIndices[tileRow]);
      MPI_Win_create(&sharedRows[tileRow]->partEndIndices, (MPI_Aint)(sizeof(int32_t)),
                     sizeof(int32_t), MPI_INFO_NULL, MPI_COMM_WORLD, &rowWinEndIndices[tileRow]);
      // Create static windows to read the displacements of remote long buffers
      rowOffDisps[tileRow] = 0;
      MPI_Win_create(&rowOffDisps[tileRow], (MPI_Aint)(sizeof(MPI_Aint)), sizeof(MPI_Aint),
                     MPI_INFO_NULL, MPI_COMM_WORLD, &rowWinOffDisps[tileRow]);
      rowIdxDisps[tileRow] = 0;
      MPI_Win_create(&rowIdxDisps[tileRow], (MPI_Aint)(sizeof(MPI_Aint)), sizeof(MPI_Aint),
                     MPI_INFO_NULL, MPI_COMM_WORLD, &rowWinIdxDisps[tileRow]);
      // Mark the long buffers as dynamic, they'll be attached by the owner later
      MPI_Win_create_dynamic(MPI_INFO_NULL, MPI_COMM_WORLD, &rowWinOffsets[tileRow]);
      MPI_Win_create_dynamic(MPI_INFO_NULL, MPI_COMM_WORLD, &rowWinIndices[tileRow]);
    }
    int totalGPUs = ranks * gpusPerRank;
    int myRowCount = (numParts / totalGPUs) * gpusPerRank;
    // Distribute any remainder rows
    int remRows = numParts % totalGPUs;
    myRowCount +=
        (myRank < (remRows / gpusPerRank) ? gpusPerRank : 0); // Whole ranks with an extra lap
    myRowCount += (myRank == (remRows / gpusPerRank) ? (remRows % gpusPerRank)
                                                     : 0); // Partial final rank with an extra lap
    // The OpenMP loop needs to be flat and a valid sequential ordering, which means the first
    // myRowCount threads need to be the ones doing disk IO Beyond that, we only care that rows use
    // the right GPU
    CSR_part<int32_t, int32_t, WEIGHT_TYPE, true> **sharedOuts =
        new CSR_part<int32_t, int32_t, WEIGHT_TYPE, true> *[myRowCount];
    // This is required to get overlap between tiles within the same row
      struct timeval tileRowTask_region_time;
      double rowTask_region_start = gettimer(&tileRowTask_region_time);
#if defined(_OPENMP)
    omp_set_max_active_levels(2);
#endif
#pragma omp parallel num_threads(myRowCount)
#pragma omp single
#pragma omp taskloop num_tasks(myRowCount)
    for (int localRow = 0; localRow < myRowCount; localRow++) {
      int localLap = localRow / gpusPerRank;
      int gpuID = localRow % gpusPerRank;
      cudaSetDevice(gpuID);
      cudaFree(0); //Explicitly initialize the runtime
      int globalRow = localLap * (totalGPUs) + (myRank * gpusPerRank) + gpuID;
      // But only do file IO on the ranks that belong to me
      bool rowBelongsToMe = (globalRow / gpusPerRank) % ranks == myRank;
      struct timeval tileRow_region_time;
      double row_region_start = gettimer(&tileRow_region_time);
      if (rowBelongsToMe) {
        struct timeval partRead_time;
        double partRead_start = gettimer(&partRead_time);
        sharedRows[globalRow]->FromFile(argv[1]); // Read the full arrays
        double partRead_stop = gettimer(&partRead_time);
#pragma omp critical(cout)
        mpiout << "Partition_ReadIO Elapsed (s): " << partRead_stop - partRead_start << std::endl;
        // Attach the long buffers to their respective windows
        int64_t indicesElems =
            sharedRows[globalRow]->partEndIndices - sharedRows[globalRow]->partStartIndices;
        int64_t offsetsElems =
            sharedRows[globalRow]->partEnd - sharedRows[globalRow]->partStart + 1;
        MPI_Win_attach(rowWinIndices[globalRow], sharedRows[globalRow]->indices,
                       sizeof(int32_t) * indicesElems);
        MPI_Win_attach(rowWinOffsets[globalRow], sharedRows[globalRow]->offsets,
                       sizeof(int32_t) * offsetsElems);
        // Figure out their displacements for other processes to read
        MPI_Get_address(sharedRows[globalRow]->offsets, &rowOffDisps[globalRow]);
        MPI_Get_address(sharedRows[globalRow]->indices, &rowIdxDisps[globalRow]);
        // Expose with the NOPUT flag, since they will never be written by anyone else
        MPI_Group readerGroup;
        MPI_Group_excl(globalGroup, 1, &myRank, &readerGroup);
        MPI_Win_post(readerGroup, MPI_MODE_NOPUT, rowWinOffsets[globalRow]);
        MPI_Win_post(readerGroup, MPI_MODE_NOPUT, rowWinOffDisps[globalRow]);
        MPI_Win_post(readerGroup, MPI_MODE_NOPUT, rowWinIndices[globalRow]);
        MPI_Win_post(readerGroup, MPI_MODE_NOPUT, rowWinStartIndices[globalRow]);
        MPI_Win_post(readerGroup, MPI_MODE_NOPUT, rowWinEndIndices[globalRow]);
        MPI_Win_post(readerGroup, MPI_MODE_NOPUT, rowWinIdxDisps[globalRow]);
      }
      // lead threads allocate sharedOuts, read sharedRows, and copy their sharedRow to GPU
      CSR_part<int32_t, int32_t, WEIGHT_TYPE, false> *partInRows = sharedRows[globalRow];
      sharedOuts[localRow] = reinterpret_cast<CSR_part<int32_t, int32_t, WEIGHT_TYPE, true> *>(
          partInRows->cloneForOutput(argv[2]));

      CSR_part<int32_t, int32_t, WEIGHT_TYPE, true> *outPart = sharedOuts[localRow];
      CSR_part<int32_t, int32_t, WEIGHT_TYPE, true> *gpu_row =
          new CSR_part<int32_t, int32_t, WEIGHT_TYPE, true>(*outPart);
      //outPart->weights[0] = 0.0;
      cudaError_t error = cudaSuccess;
      int64_t rowIndicesElems = outPart->partEndIndices - outPart->partStartIndices;
      int64_t rowOffsetsElems = outPart->partEnd - outPart->partStart + 1;
      int64_t resvTRBytes = sizeof(int32_t) * rowIndicesElems + sizeof(int32_t) * rowOffsetsElems +
                            sizeof(WEIGHT_TYPE) * rowIndicesElems;
//        #pragma omp critical(cout)
//        mpiout << "Partition host inIndices: " << &partInRows->indices[0] << std::endl;
          struct timeval tileRow_vramAcq_time;
          double tileRow_vramAcq_start = gettimer(&tileRow_vramAcq_time);
      reserveVRAM(vramCounters[gpuID], resvTRBytes);
        double tileRow_vramAcq_stop = gettimer(&tileRow_vramAcq_time);
        #pragma omp critical(cout)
        mpiout << "TileRow_VRAMAcquire Elapsed (s): " << tileRow_vramAcq_stop - tileRow_vramAcq_start << std::endl;
      { // tileRow Memory scope
        // Allocate gpu buffers
        struct timeval rowH2D_time;
        struct timeval fill_time;
        double rowH2D_start = gettimer(&rowH2D_time);
        cudaAllocateCSR(gpu_row);
        //  Copy data to it
        cudaMemcpyCSR(gpu_row, partInRows, cudaMemcpyHostToDevice);
        // zero-init the weights values
        double fill_start = gettimer(&fill_time);
        fill(rowIndicesElems, gpu_row->weights, WEIGHT_TYPE{0.0});
        double fill_stop = gettimer(&fill_time);
        double rowH2D_stop = gettimer(&rowH2D_time);
        #pragma omp critical(cout)
        mpiout << "Row_Fill Elapsed (s): " << fill_stop - fill_start << std::endl;
#pragma omp critical(cout)
        mpiout << "TileRow_Init_and_H2D Elapsed (s): " << rowH2D_stop - rowH2D_start << std::endl;
          struct timeval tileColTask_region_time;
          double colTask_region_start = gettimer(&tileColTask_region_time);
#pragma omp parallel num_threads(numParts)
#pragma omp single
#pragma omp taskloop num_tasks(numParts)
        for (int localCol = 0; localCol < numParts; localCol++) {
          int ompIter = localRow * numParts + localCol;
          // New threads for non-diagonal tiles get launched, which also need to be set to the right
          // device
          cudaSetDevice(gpuID);
          cudaFree(0); //Explicitly initialize the runtime
          // Remap to global row
          int iter = localCol + globalRow;
          int globalCol =
              (localCol + globalRow) % numParts; // This makes sure we start on the diagonal

          // Copy in the relevant bits
          isWeighted = inBase.header.flags.isWeighted;
          isDirected = inBase.header.flags.isDirected;
          hasReverseEdges = inBase.header.flags.hasReverseEdges;
          isZeroIndexed = inBase.header.flags.isZeroIndexed;
          if (inBase.header.flags.isVertexT64 || inBase.header.flags.isEdgeT64 ||
              (inBase.header.flags.isWeighted &&
               ((inBase.header.flags.isWeightT64 && !std::is_same<WEIGHT_TYPE, double>::value) ||
                (!inBase.header.flags.isWeightT64 && !std::is_same<WEIGHT_TYPE, float>::value)))) {
            std::cerr << "Binary CSR Input Header does not match required data types" << std::endl;
            exit(3);
          }

          struct timeval tileCol_region_time;
          double col_region_start = gettimer(&tileCol_region_time);
          int count = 0;
          while (!sharedRows[globalCol]->arraysAreLoaded) {
            bool rowAligns = (globalRow % gpusPerRank == globalCol % gpusPerRank);
            if (myRowCount < gpusPerRank) { // remainder row
              rowAligns = (globalRow % myRowCount == globalCol % myRowCount);
            }
            int ownerRank = (globalCol / gpusPerRank) % ranks;
            bool isSameNode = (myRank == ownerRank);
            bool isSameLap = (iter > globalRow && iter < globalRow + totalGPUs);
            int remainders = numParts % totalGPUs;
            if (!isSameLap && globalCol < totalGPUs) { // copy from remainder rank(s)
              // Offset assigned reader forward
              int fakeIter = iter - remainders;
              isSameLap = (fakeIter > globalRow && fakeIter < globalRow + totalGPUs);
            }
            if (rowAligns && !isSameNode && isSameLap) {
              // The source group is just the ownerRank
              struct timeval partRemote_time;
              double partRemote_start = gettimer(&partRemote_time);
              MPI_Group sourceGroup;
              MPI_Group_incl(globalGroup, 1, &ownerRank, &sourceGroup);
              // Just read the two integers
              MPI_Win_start(sourceGroup, 0, rowWinStartIndices[globalCol]);
              MPI_Get(&sharedRows[globalCol]->partStartIndices, 1, MPI_INT32_T, ownerRank, 0, 1,
                      MPI_INT32_T, rowWinStartIndices[globalCol]);

              MPI_Win_complete(rowWinStartIndices[globalCol]);
              MPI_Win_start(sourceGroup, 0, rowWinEndIndices[globalCol]);
              MPI_Get(&sharedRows[globalCol]->partEndIndices, 1, MPI_INT32_T, ownerRank, 0, 1,
                      MPI_INT32_T, rowWinEndIndices[globalCol]);
              MPI_Win_complete(rowWinEndIndices[globalCol]);
              int64_t indicesElems =
                  sharedRows[globalCol]->partEndIndices - sharedRows[globalCol]->partStartIndices;
              int64_t offsetsElems =
                  sharedRows[globalCol]->partEnd - sharedRows[globalCol]->partStart + 1;
              sharedRows[globalCol]->offsets = static_cast<int32_t*>(arrAlloc(sizeof(int32_t)*offsetsElems));
              sharedRows[globalCol]->indices = static_cast<int32_t*>(arrAlloc(sizeof(int32_t)*indicesElems));
//              sharedRows[globalCol]->offsets = new int32_t[offsetsElems];
//              sharedRows[globalCol]->indices = new int32_t[indicesElems];
              // Then read the two displacements
              MPI_Win_start(sourceGroup, 0, rowWinOffDisps[globalCol]);
              MPI_Get(&rowOffDisps[globalCol], 1, MPI_AINT, ownerRank, 0, 1, MPI_AINT,
                      rowWinOffDisps[globalCol]);
              MPI_Win_complete(rowWinOffDisps[globalCol]);
              MPI_Win_start(sourceGroup, 0, rowWinIdxDisps[globalCol]);
              MPI_Get(&rowIdxDisps[globalCol], 1, MPI_AINT, ownerRank, 0, 1, MPI_AINT,
                      rowWinIdxDisps[globalCol]);
              MPI_Win_complete(rowWinIdxDisps[globalCol]);
              // Finally, read the two actual long buffers
              MPI_Win_start(sourceGroup, 0, rowWinOffsets[globalCol]);
              MPI_Get(sharedRows[globalCol]->offsets, offsetsElems, MPI_INT32_T, ownerRank,
                      rowOffDisps[globalCol], offsetsElems, MPI_INT32_T, rowWinOffsets[globalCol]);
              MPI_Win_complete(rowWinOffsets[globalCol]);
              MPI_Win_start(sourceGroup, 0, rowWinIndices[globalCol]);
              MPI_Get(sharedRows[globalCol]->indices, indicesElems, MPI_INT32_T, ownerRank,
                      rowIdxDisps[globalCol], indicesElems, MPI_INT32_T, rowWinIndices[globalCol]);
              MPI_Win_complete(rowWinIndices[globalCol]);
              // And notify co-local tasks that they are ready to be used
              double partRemote_stop = gettimer(&partRemote_time);
#pragma omp critical(cout)
              mpiout << "Partition_ReadRemote Elapsed (s): " << partRemote_stop - partRemote_start << std::endl;
              sharedRows[globalCol]->arraysAreLoaded = true;
            } else {
#pragma omp taskyield
              std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
          }
          CSR_part<int32_t, int32_t, WEIGHT_TYPE, false> *gpu_col =
              new CSR_part<int32_t, int32_t, WEIGHT_TYPE, false>(*sharedRows[globalCol]);
          // Pick an implementation to use
          // TODO: Automatic selection based on graph properties
          implSelect implementation = selectImplementation();
          int64_t colIndicesElems = gpu_col->partEndIndices - gpu_col->partStartIndices;
          int64_t colOffsetsElems = gpu_col->partEnd - gpu_col->partStart + 1;
          int64_t resvTCBytes =
              sizeof(int32_t) * colIndicesElems + sizeof(int32_t) * colOffsetsElems;
          if (implementation & ec_coarse) {
            resvTCBytes += sizeof(int32_t) * (rowIndicesElems + colIndicesElems);
          } else if (implementation & vc_coarse) {
            resvTCBytes += sizeof(WEIGHT_TYPE) * (3 * rowIndicesElems + colIndicesElems);
          }
          struct timeval tileCol_vramAcq_time;
          double tileCol_vramAcq_start = gettimer(&tileCol_vramAcq_time);
          reserveVRAM(vramCounters[gpuID], resvTCBytes);
        double tileCol_vramAcq_stop = gettimer(&tileCol_vramAcq_time);
        #pragma omp critical(cout)
        mpiout << "TileCol_VRAMAcquire Elapsed (s): " << tileCol_vramAcq_stop - tileCol_vramAcq_start << std::endl;
          { // tileCol memory scope
            struct timeval colH2D_time;
            double colH2D_start = gettimer(&colH2D_time);
            cudaAllocateCSR(gpu_col);
            cudaMemcpyCSR(gpu_col, sharedRows[globalCol], cudaMemcpyHostToDevice);
            double colH2D_stop = gettimer(&colH2D_time);
#pragma omp critical(cout)
            mpiout << "TileCol_Init_and_H2D Elapsed (s): " << colH2D_stop - colH2D_start << std::endl;

            if (implementation & ec_coarse) {
              jaccard<true, int32_t, int32_t, WEIGHT_TYPE>(*gpu_row, *gpu_col);
            } else if (implementation & vc_coarse) {
              jaccard<false, int32_t, int32_t, WEIGHT_TYPE>(*gpu_row, *gpu_col);
            }
            error = cudaPeekAtLastError();
            if (error != cudaSuccess) {
              std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
              error = cudaSuccess;
            }
            double col_region_stop = gettimer(&tileCol_region_time);
            cudaFree(gpu_col->offsets);
            cudaFree(gpu_col->indices);
          } // tileCol memory scope
          struct timeval tileCol_vramRel_time;
          double tileCol_vramRel_start = gettimer(&tileCol_vramRel_time);
          releaseVRAM(vramCounters[gpuID], resvTCBytes);
        double tileCol_vramRel_stop = gettimer(&tileCol_vramRel_time);
        #pragma omp critical(cout)
        mpiout << "TileCol_VRAMRelease Elapsed (s): " << tileCol_vramRel_stop - tileCol_vramRel_start << std::endl;
          double col_region_stop = gettimer(&tileCol_region_time);
#pragma omp critical(cout)
        mpiout << "TileCol_Region Elapsed (s): " << col_region_stop - col_region_start << std::endl;
        } // localCol loop
          double colTask_region_stop = gettimer(&tileColTask_region_time);
#pragma omp critical(cout)
        mpiout << "TileColTask_Region Elapsed (s): " << colTask_region_stop - colTask_region_start << std::endl;
        struct timeval rowD2H_time;
//        WEIGHT_TYPE * foobar = (float *)malloc(sizeof(WEIGHT_TYPE) * rowIndicesElems);
        //cudaMallocHost((void **) &foobar, sizeof(WEIGHT_TYPE) * rowIndicesElems);
  //      cudaStreamSynchronize(0);
//        #pragma omp critical(cout)
//        mpiout << "Partition host outWeights: " << &outPart->weights[0] << std::endl;
        double rowD2H_start = gettimer(&rowD2H_time);
        error = cudaMemcpy(outPart->weights, gpu_row->weights,
    //    error = cudaMemcpy(foobar, gpu_row->weights,
                           sizeof(WEIGHT_TYPE) * rowIndicesElems,
                           cudaMemcpyDeviceToHost);
        double rowD2H_stop = gettimer(&rowD2H_time);
#pragma omp critical(cout)
        mpiout << "TileRow_D2H Elapsed (s): " << rowD2H_stop - rowD2H_start << std::endl;
        if (error != cudaSuccess) {
          std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
          error = cudaSuccess;
        }
        // Release GPU buffers
        error = cudaFree(gpu_row->offsets);
        if (error != cudaSuccess) {
          std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
          error = cudaSuccess;
        }
        error = cudaFree(gpu_row->indices);
        if (error != cudaSuccess) {
          std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
          error = cudaSuccess;
        }
        error = cudaFree(gpu_row->weights);
        if (error != cudaSuccess) {
          std::cerr << " CUDA ERROR " << error << " at line " << __LINE__ << std::endl;
          error = cudaSuccess;
        }
        // Don't need GPU graph anymore
        delete gpu_row;
      } // tileRow Memory scope
          struct timeval tileRow_vramRel_time;
          double tileRow_vramRel_start = gettimer(&tileRow_vramRel_time);
      releaseVRAM(vramCounters[gpuID], resvTRBytes);
        double tileRow_vramRel_stop = gettimer(&tileRow_vramRel_time);
        #pragma omp critical(cout)
        mpiout << "TileRow_VRAMRelease Elapsed (s): " << tileRow_vramRel_stop - tileRow_vramRel_start << std::endl;
      // Write the finished array
      struct timeval safeWrite_time;
      double safeWrite_start = gettimer(&safeWrite_time);
      safeWrite(safeWriteWin, outPart);
      double safeWrite_stop = gettimer(&safeWrite_time);
#pragma omp critical(cout)
        mpiout << "Partition_SafeWrite Elapsed (s): " << safeWrite_stop - safeWrite_start << std::endl;
      // Can't delete offsets or rows yet, because they are owned by the sharedRows
      delete outPart->weights;
      delete outPart;
        //IO to IO for the entire tileRow
        double row_region_stop = gettimer(&tileRow_region_time);
#pragma omp critical(cout)
        mpiout << "TileRow_Region Elapsed (s): " << row_region_stop - row_region_start
                  << std::endl;
    } // localRow loop
      double rowTask_region_stop = gettimer(&tileRowTask_region_time);
#pragma omp critical(cout)
        mpiout << "TileRowTask_Region Elapsed (s): " << rowTask_region_stop - rowTask_region_start
                  << std::endl;
    // Make sure all rows on all procs are finished before we start tearing down
    MPI_Barrier(MPI_COMM_WORLD);
    // Release the NFS safeWrite windoe
    MPI_Win_unlock_all(safeWriteWin);
    MPI_Win_free(&safeWriteWin);
    // Now it is safe to delete the local tileRows
    for (int globalRow = 0; globalRow < numParts; globalRow++) {
      // Release the array windows
      bool rowBelongsToMe = (globalRow / gpusPerRank) % ranks == myRank;
      if (rowBelongsToMe) {
        MPI_Win_wait(rowWinIndices[globalRow]);
        MPI_Win_wait(rowWinStartIndices[globalRow]);
        MPI_Win_wait(rowWinEndIndices[globalRow]);
        MPI_Win_wait(rowWinIdxDisps[globalRow]);
        MPI_Win_wait(rowWinOffsets[globalRow]);
        MPI_Win_wait(rowWinOffDisps[globalRow]);
        MPI_Win_detach(rowWinIndices[globalRow], sharedRows[globalRow]->indices);
        MPI_Win_detach(rowWinOffsets[globalRow], sharedRows[globalRow]->offsets);
      }
      delete sharedRows[globalRow]->indices;
      delete sharedRows[globalRow]->offsets;
      MPI_Win_free(&rowWinIndices[globalRow]);
      MPI_Win_free(&rowWinStartIndices[globalRow]);
      MPI_Win_free(&rowWinEndIndices[globalRow]);
      MPI_Win_free(&rowWinIdxDisps[globalRow]);
      MPI_Win_free(&rowWinOffsets[globalRow]);
      MPI_Win_free(&rowWinOffDisps[globalRow]);
      // Release the instance window
      delete sharedRows[globalRow];
    }
    delete sharedRows;
  } // MPI rank scope
  //Timers finish before MPI_Finalize because Chapel user main stops before GASNet/CUDA Deinit
  double userMain_stop = gettimer(&userMain_time);
  if (myRank == 0) {
    mpiout << "User_Main Elapsed (s): " << userMain_stop - userMain_start << std::endl;
  }
  MPI_Finalize();
  mpiout.close();
}
