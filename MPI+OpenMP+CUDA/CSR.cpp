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
#include <cassert>
#include <chrono>
#include <iostream>
#include <sys/time.h>
#include <unistd.h>
//Align allocs to hugepages
//#define ALLOC_ALIGN 0x200000    
#define ALLOC_ALIGN 0x1000
#include <sys/mman.h>

//To prevent MPI ranks from overwriting
extern std::ofstream mpiout;

void * arrAlloc(size_t size) {
  void * ret = aligned_alloc(ALLOC_ALIGN, size);
//  madvise(ret, size, MADV_HUGEPAGE | MADV_SEQUENTIAL);
  madvise(ret, size, MADV_SEQUENTIAL);
  mlock(ret, size);
  return ret;
}

double gettimer(struct timeval *timer);
typedef double _real64;

void CSR_base::ToFile() {
  std::ofstream fileOut =
      std::ofstream(this->pathToFile, std::ios_base::out | std::ios_base::binary);
  fileOut.write(reinterpret_cast<char *>(&(this->header)), sizeof(CSRFileHeader));
  fileOut.close();
}
void CSR_base::FromFile(char *inFile) {
  this->pathToFile = std::filesystem::path(inFile);
  std::ifstream fileIn = std::ifstream(pathToFile, std::ios_base::in | std::ios_base::binary);
  fileIn.read(reinterpret_cast<char *>(&(this->header)), sizeof(CSRFileHeader));
  fileIn.close();
}
template <typename IDtype>
inline void CSR_base::computeEqualVertexPartition(std::int64_t numParts, std::int64_t partID,
                                                  IDtype &partStart, IDtype &partEnd) {
  int32_t rem = this->header.numVerts % numParts;
  int32_t size = this->header.numVerts / numParts;
  partStart = (partID * size + ((partID < rem) ? partID : rem));
  partEnd = ((partID + 1) * size + ((partID < rem) ? (partID + 1) : rem));
}
CSR_base *CSR_base::cloneForOutput(char *outFile) {
  CSR_base *ret = new CSR_base(*this);
  ret->header.flags.isWeighted = true;
  ret->pathToFile = std::filesystem::path(outFile);
  return ret;
}
CSR_base *CSR_base::getNewArrays() { // Entrypoint returns an elaborated CSR_arrays type
  if (this->header.flags.isEdgeT64)
    return CSR_base::getNewArrays<int64_t>();
  else
    return CSR_base::getNewArrays<int32_t>();
}
template <typename ET>
CSR_base *CSR_base::getNewArrays() {
  if (this->header.flags.isVertexT64)
    return CSR_base::getNewArrays<ET, int64_t>();
  else
    return CSR_base::getNewArrays<ET, int32_t>();
}
template <typename ET, typename VT>
CSR_base *CSR_base::getNewArrays() {
  if (this->header.flags.isWeightT64)
    return CSR_base::getNewArrays<ET, VT, int64_t>();
  else
    return CSR_base::getNewArrays<ET, VT, int32_t>();
}
template <typename ET, typename VT, typename WT>
CSR_base *CSR_base::getNewArrays() {
  if (this->header.flags.isWeighted)
    return new CSR_arrays<ET, VT, WT, true>(*this);
  else
    return new CSR_arrays<ET, VT, WT, false>(*this);
}
CSR_base *CSR_base::getEqualPartition(
    std::int64_t numParts,
    std::int64_t partID) { // Entrypoint returns an elaborated CSR_arrays type
  if (this->header.flags.isEdgeT64)
    return CSR_base::getEqualPartition<int64_t>(numParts, partID);
  else
    return CSR_base::getEqualPartition<int32_t>(numParts, partID);
}
template <typename ET>
CSR_base *CSR_base::getEqualPartition(std::int64_t numParts, std::int64_t partID) {
  if (this->header.flags.isVertexT64)
    return CSR_base::getEqualPartition<ET, int64_t>(numParts, partID);
  else
    return CSR_base::getEqualPartition<ET, int32_t>(numParts, partID);
}
template <typename ET, typename VT>
CSR_base *CSR_base::getEqualPartition(std::int64_t numParts, std::int64_t partID) {
  if (this->header.flags.isWeightT64)
    return CSR_base::getEqualPartition<ET, VT, double>(numParts, partID);
  else
    return CSR_base::getEqualPartition<ET, VT, float>(numParts, partID);
}
template <typename ET, typename VT, typename WT>
CSR_base *CSR_base::getEqualPartition(std::int64_t numParts, std::int64_t partID) {
  if (this->header.flags.isWeightT64)
    return CSR_base::getEqualPartition<ET, VT, WT, true>(numParts, partID);
  else
    return CSR_base::getEqualPartition<ET, VT, WT, false>(numParts, partID);
}
template <typename ET, typename VT, typename WT, bool isWeighted>
CSR_base *CSR_base::getEqualPartition(std::int64_t numParts, std::int64_t partID) {
  CSR_part<ET, VT, WT, isWeighted> *ret =
      new CSR_part<ET, VT, WT, isWeighted>(*this, numParts, partID);
  return ret;
}

template <typename ET, typename VT, typename WT, bool isWeighted>
CSR_arrays<ET, VT, WT, isWeighted>::CSR_arrays(CSR_base base) {
  header = base.header;
  pathToFile = base.pathToFile;
  arraysAreLoaded = false;
  // Don't allocate arrays, let FromFile or copyForOutput
}
template <typename ET, typename VT, typename WT, bool isWeighted>
void CSR_arrays<ET, VT, WT, isWeighted>::ToFile() {
  // Must be in and out to avoid overwriting the header
  std::ofstream fileOut = std::ofstream(this->pathToFile, std::ios_base::in | std::ios_base::out |
                                                              std::ios_base::binary);
  // Do not write the header, it should already be in place from a CSR_base write and can cause a
  // parallel write conflict
  fileOut.seekp(sizeof(CSRFileHeader));
  fileOut.write(reinterpret_cast<char *>(this->offsets),
                sizeof(VT) * (static_cast<int64_t>(this->header.numVerts) + 1));
  fileOut.write(reinterpret_cast<char *>(this->indices),
                sizeof(ET) * static_cast<int64_t>(this->header.numEdges));
  if (this->header.flags.isWeighted)
    fileOut.write(reinterpret_cast<char *>(this->weights),
                  sizeof(WT) * static_cast<int64_t>(this->header.numEdges));
  fileOut.close();
}
template <typename ET, typename VT, typename WT, bool isWeighted>
void CSR_arrays<ET, VT, WT, isWeighted>::FromFile(char *inFile) {
  this->pathToFile = std::filesystem::path(inFile);
  std::ifstream fileIn = std::ifstream(this->pathToFile, std::ios_base::in | std::ios_base::binary);
  CSRFileHeader check;
  fileIn.read(reinterpret_cast<char *>(&check), sizeof(CSRFileHeader));
  assert((check == this->header, "inFile doesn't match allocated CSR_arrays"));
  this->offsets = static_cast<VT*>(arrAlloc(sizeof(VT)*((int64_t)this->header.numVerts + 1)));
  this->indices = static_cast<ET*>(arrAlloc(sizeof(ET)*((int64_t)this->header.numEdges)));
  if constexpr (isWeighted) this->weights = static_cast<WT*>(arrAlloc(sizeof(WT)*((int64_t)this->header.numEdges)));
  fileIn.read(reinterpret_cast<char *>(this->offsets),
              sizeof(VT) * (static_cast<int64_t>(this->header.numVerts) + 1));
  fileIn.read(reinterpret_cast<char *>(this->indices),
              sizeof(ET) * static_cast<int64_t>(this->header.numEdges));
  if (this->header.flags.isWeighted)
    fileIn.read(reinterpret_cast<char *>(this->weights),
                sizeof(WT) * static_cast<int64_t>(this->header.numEdges));
  fileIn.close();
  arraysAreLoaded = true;
}
// This method borrows the offset/indices arrays for space efficiency
// FIXME, make the arrays safepointers
template <typename ET, typename VT, typename WT, bool isWeighted>
CSR_base *CSR_arrays<ET, VT, WT, isWeighted>::cloneForOutput(char *outFile) {
  CSR_arrays<ET, VT, WT, isWeighted> *ret = new CSR_arrays<ET, VT, WT, isWeighted>(*this);
  if (!this->header.flags.isWeighted) {
    ret->weights = static_cast<WT*>(arrAlloc(sizeof(WT)*((int64_t)this->header.numEdges)));

//    ret->weights = new WT[this->header.numEdges];
    ret->header.flags.isWeighted = true;
  }
  ret->pathToFile = std::filesystem::path(outFile);
  return reinterpret_cast<CSR_base *>(ret);
}

template <typename ET, typename VT, typename WT, bool isWeighted>
CSR_part<ET, VT, WT, isWeighted>::CSR_part(CSR_base base, int64_t numParts, int64_t partID)
    : CSR_arrays<ET, VT, WT, isWeighted>(base) {
  this->numParts = numParts;
  this->partID = partID;
  this->computeEqualVertexPartition(numParts, partID, this->partStart, this->partEnd);
  // Don't allocate arrays, let FromFile or copyForOutput
}
template <typename ET, typename VT, typename WT, bool isWeighted>
void CSR_part<ET, VT, WT, isWeighted>::ToFile() {
  // Must be in and out to avoid overwriting the header
  std::ofstream fileOut = std::ofstream(this->pathToFile, std::ios_base::in | std::ios_base::out |
                                                              std::ios_base::binary);
  // Do not write the header, it should already be in place from a CSR_base write and can cause a
  // parallel write conflict
  // seek to the start of our offsets
  struct timeval oseek_time, owrite_time, iseek_time, iwrite_time, wseek_time, wwrite_time;
  double oseek_start = gettimer(&oseek_time);
  fileOut.seekp(sizeof(CSRFileHeader) + sizeof(VT) * static_cast<int64_t>(this->partStart));
  double oseek_stop = gettimer(&oseek_time);
  #pragma omp critical(cout)
  mpiout << "Offsets_WSeek Elapsed (s): " << oseek_stop - oseek_start << std::endl;
  // Size of offset partition (without overlap, only the NP-1th element writes the extra sentinel
  // value)
  int64_t offsets_sz = (static_cast<int64_t>(this->partEnd) - this->partStart +
                        (this->partID == (this->numParts - 1) ? 1 : 0));
  double owrite_start = gettimer(&owrite_time);
  fileOut.write(reinterpret_cast<char *>(this->offsets), sizeof(VT) * offsets_sz);
  double owrite_stop = gettimer(&owrite_time);
  #pragma omp critical(cout)
  mpiout << "Offsets_Write Elapsed (s): " << owrite_stop - owrite_start << std::endl;
  // Seek to the start of the indices partition
  double iseek_start = gettimer(&iseek_time);
  fileOut.seekp(sizeof(CSRFileHeader) +
                sizeof(VT) * (static_cast<int64_t>(this->header.numVerts) + 1) +
                sizeof(ET) * static_cast<int64_t>(this->partStartIndices));
  double iseek_stop = gettimer(&iseek_time);
  #pragma omp critical(cout)
  mpiout << "Indices_WSeek Elapsed (s): " << iseek_stop - iseek_start << std::endl;
  int64_t indices_sz = (static_cast<int64_t>(this->partEndIndices) - this->partStartIndices);
  double iwrite_start = gettimer(&iwrite_time);
  fileOut.write(reinterpret_cast<char *>(this->indices), sizeof(ET) * indices_sz);
  double iwrite_stop = gettimer(&iwrite_time);
  #pragma omp critical(cout)
  mpiout << "Indices_Write Elapsed (s): " << iwrite_stop - iwrite_start << std::endl;
  if (this->header.flags.isWeighted) {
    // Seek to the start of the indices partition
    double wseek_start = gettimer(&wseek_time);
    fileOut.seekp(sizeof(CSRFileHeader) +
                  sizeof(VT) * (static_cast<int64_t>(this->header.numVerts) + 1) +
                  sizeof(ET) * static_cast<int64_t>(this->header.numEdges) +
                  sizeof(WT) * static_cast<int64_t>(this->partStartIndices));
    double wseek_stop = gettimer(&wseek_time);
    #pragma omp critical(cout)
    mpiout << "Weights_WSeek Elapsed (s): " << wseek_stop - wseek_start << std::endl;
    double wwrite_start = gettimer(&wwrite_time);
    fileOut.write(reinterpret_cast<char *>(this->weights), sizeof(WT) * indices_sz);
    double wwrite_stop = gettimer(&wwrite_time);
    #pragma omp critical(cout)
    mpiout << "Weights_Write Elapsed (s): " << wwrite_stop - wwrite_start << std::endl;
  }
  fileOut.close();
}
template <typename ET, typename VT, typename WT, bool isWeighted>
void CSR_part<ET, VT, WT, isWeighted>::FromFile(char *inFile) {
  this->pathToFile = std::filesystem::path(inFile);
  std::ifstream fileIn = std::ifstream(this->pathToFile, std::ios_base::in | std::ios_base::binary);
  CSRFileHeader check;
  fileIn.read(reinterpret_cast<char *>(&check), sizeof(CSRFileHeader));
  struct timeval oseek_time, oread_time, iseek_time, iread_time, wseek_time, wread_time;
  assert((check == this->header, "inFile doesn't match allocated CSR_arrays"));
  this->offsets = static_cast<VT*>(arrAlloc(sizeof(VT)*((int64_t)(this->partEnd - this->partStart)+1)));
//  this->offsets = new VT[(this->partEnd - this->partStart) + 1];
  double oseek_start = gettimer(&oseek_time);
  fileIn.seekg(sizeof(CSRFileHeader) + sizeof(VT) * static_cast<int64_t>(this->partStart));
  double oseek_stop = gettimer(&oseek_time);
  #pragma omp critical(cout)
  mpiout << "Offsets_RSeek Elapsed (s): " << oseek_stop - oseek_start << std::endl;
  double oread_start = gettimer(&oread_time);
  fileIn.read(reinterpret_cast<char *>(this->offsets),
              sizeof(VT) * ((static_cast<int64_t>(this->partEnd) - this->partStart) + 1));
  double oread_stop = gettimer(&oread_time);
  #pragma omp critical(cout)
  mpiout << "Offsets_Read Elapsed (s): " << oread_stop - oread_start << std::endl;
  this->partStartIndices = this->offsets[0];
  this->partEndIndices = this->offsets[(this->partEnd - this->partStart)];
  double iseek_start = gettimer(&iseek_time);
  fileIn.seekg(sizeof(CSRFileHeader) +
               sizeof(VT) * (static_cast<int64_t>(this->header.numVerts) + 1) +
               sizeof(ET) * static_cast<int64_t>(this->partStartIndices));
  double iseek_stop = gettimer(&iseek_time);
  #pragma omp critical(cout)
  mpiout << "Indices_RSeek Elapsed (s): " << iseek_stop - iseek_start << std::endl;
  this->indices = static_cast<ET*>(arrAlloc(sizeof(ET)*((int64_t)(this->partEndIndices - this->partStartIndices))));
  double iread_start = gettimer(&iread_time);
  fileIn.read(reinterpret_cast<char *>(this->indices),
              sizeof(ET) * (static_cast<int64_t>(this->partEndIndices) - this->partStartIndices));
  double iread_stop = gettimer(&iread_time);
  #pragma omp critical(cout)
  mpiout << "Indices_Read Elapsed (s): " << iread_stop - iread_start << std::endl;
  if constexpr (isWeighted) {
    this->weights = static_cast<WT*>(arrAlloc(sizeof(WT)*((int64_t)(this->partEndIndices - this->partStartIndices))));
    double wseek_start = gettimer(&wseek_time);
    fileIn.seekg(sizeof(CSRFileHeader) +
                 sizeof(VT) * (static_cast<int64_t>(this->header.numVerts) + 1) +
                 sizeof(ET) * static_cast<int64_t>(this->header.numEdges) +
                 sizeof(WT) * static_cast<int64_t>(this->partStartIndices));
    double wseek_stop = gettimer(&wseek_time);
    #pragma omp critical(cout)
    mpiout << "Weights_RSeek Elapsed (s): " << wseek_stop - wseek_start << std::endl;
    double wread_start = gettimer(&wread_time);
    fileIn.read(reinterpret_cast<char *>(this->weights),
                sizeof(WT) * (static_cast<int64_t>(this->partEndIndices) - this->partStartIndices));
    double wread_stop = gettimer(&wread_time);
    #pragma omp critical(cout)
    mpiout << "Weights_Read Elapsed (s): " << wread_stop - wread_start << std::endl;
  }
  fileIn.close();
  this->arraysAreLoaded = true;
}
template <typename ET, typename VT, typename WT, bool isWeighted>
CSR_base *CSR_part<ET, VT, WT, isWeighted>::cloneForOutput(char *outFile) {
  CSR_part<ET, VT, WT, isWeighted> *ret = new CSR_part<ET, VT, WT, isWeighted>(*this);
  if (!this->header.flags.isWeighted) {
    ret->weights = static_cast<WT*>(arrAlloc(sizeof(WT)*((int64_t)(this->partEndIndices - this->partStartIndices))));
//    ret->weights = new WT[(this->partEndIndices - this->partStartIndices)];
    ret->header.flags.isWeighted = true;
  }
  ret->pathToFile = std::filesystem::path(outFile);
  return reinterpret_cast<CSR_base *>(ret);
}
// TODO Elaborate the different preprocessor options like in jaccard.cu
template void CSR_arrays<int32_t, int32_t, float, true>::ToFile();
template void CSR_arrays<int32_t, int32_t, float, true>::FromFile(char *);
template CSR_base *CSR_arrays<int32_t, int32_t, float, true>::cloneForOutput(char *);
template void CSR_arrays<int32_t, int32_t, float, false>::ToFile();
template void CSR_arrays<int32_t, int32_t, float, false>::FromFile(char *);
template CSR_base *CSR_arrays<int32_t, int32_t, float, false>::cloneForOutput(char *);
template void CSR_part<int32_t, int32_t, float, true>::ToFile();
template void CSR_part<int32_t, int32_t, float, true>::FromFile(char *);
template CSR_base *CSR_part<int32_t, int32_t, float, true>::cloneForOutput(char *);
template void CSR_part<int32_t, int32_t, float, false>::ToFile();
template void CSR_part<int32_t, int32_t, float, false>::FromFile(char *);
template CSR_base *CSR_part<int32_t, int32_t, float, false>::cloneForOutput(char *);
template CSR_part<int32_t, int32_t, float, false>::CSR_part(CSR_base base, int64_t numParts,
                                                            int64_t partID);
