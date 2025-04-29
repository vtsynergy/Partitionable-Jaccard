This work contains portions of code that are (C) Nvidia and licensed under Apache 2.0 and function as a "derivative work" for license purposes.
They have been modified to function outside their origin or have been repurposed and remixed to serve as part of a standalone pipeline for studying the Jaccard similarity kernel.
This file shall serve as documentation of where those portions originated and where they ended up *when first introduced to this repository*.
Any subsequent modification is self-documented by way of the repository history to show how those derivative portions evolved and may or may not still exist in the up-to-date CUDA, MPI+OpenMP+CUDA, and/or Chapel versions, albeit in a new language.


To the best of our knowledge the segments detailed below are a complete list of all derivative elements, which should retain (C) Nvidia.
If we've missed anything, please file a bug report and we will happily correct the omission, in the spirit of giving open-source credit where it is appropriately due.
All other new elements, including edge-centric components and utility files, should be considered (C) Virginia Tech licensable under the same Apache 2.0 terms.


From RAFT (https://github.com/rapidsai/raft) revision 048063dc0 (Feb. 17, 2021)
* From `cpp/include/raft/util/cudart_utils.hpp`
  * Function definitions for `warp_size` and `warp_full_mask` are used unchanged in `CUDA-Baseline/jaccard.cu` 

From cuGraph (https://github.com/rapidsai/cugraph) revision 3f13ffcdf (Feb. 17, 2021)
* From `cpp/include/graph.hpp`
  * The `GraphViewBase : GraphCompressedSparseBaseView : GraphCSRView` lineage has been flattened and simplified into the single `GraphCSRView` class of `CUDA-Baseline/standalone_csr.hpp`
* From `cpp/include/algorithms.hpp`
  * The `cugraph` namespace has been reused in multiple places in `CUDA-Baseline`
  * Template function declarations for `jaccard` and `jaccard_list` and associated Doxygen are used unchanged in `CUDA-Baseline/standalone_algorithms.hpp`. In `MPI+OpenMP+CUDA/jaccard.cuh`: the `@throws` annotation is removed, the `results` array is replaced by a member of the `[in,out]` params `inOutRows` and `graph` respectively, the `inCols` parameter added to `jaccard`, and all parameters of type `GraphCSRView` replaced with the novel `CSR_part` class.
* From `cpp/src/utilities/graph_utils.cuh`
  * Preprocessor defines for `CUDA_MAX_BLOCKS` and `CUDA_MAX_KERNEL_THREADS` are used unchanged in `CUDA-Baseline/standalone_csr.hpp` and `MPI+OpenMP+CUDA/CSR.hpp`.
  * Template function definition for `parallel_prefix_sum` is used unchanged in `CUDA-Baseline/jaccard.cu`
  * The original `fill` wrapper function definition was reimplemented from scratch with the same prototype in `jaccard.cu` in both `CUDA-Baseline` and `MPI+OpenMP+CUDA`
    * Removed dependency on Thrust (kernel and pointer types)
    * Removed dependency on RMM (execution policy)
    * Removed CUDA Stream functionality
* From `cpp/src/link_predicition/jaccard.cu`
  * Largely unchanged other than the additions mentioned above
  * Double-precision atomicAdd for compute capability < is implemented with atomicCAS according to the older versions of the CUDA C Programming Guide
  * In the `jaccard` and `jaccard_list` wrappers, the RMM templated device vectors and their allocations are replaced with raw pointers and standard `cudaMalloc` calls.
    * An additional parameter for the columnar input data is provided to the kernels in `MPI+OpenMP+CUDA`. Kernels are adapted to select `cur`/`ref` from either the row or column data.
    * The intersection kernel is adapted to include a linear/two-pointer intersection search, which, if enable selects the asymptotically cheaper of it or the existing binary search, in both `CUDA-Baseline` and `MPI+OpenMP+CUDA`
    * CUGRAPH_EXPECTS input checks are removed
  * In `MPI+OpenMP+CUDA`, use of the `fill` wrapper is moved to the TileRow scope to initialize a row of contiguous tile output data
  * A bespoke edge-centric intersection pipeline is added to both `CUDA-Baseline` and `MPI+OpenMP+CUDA`, (C) Virginia Tech.
