Partitionable implementations of Edge-connected Jaccard Similarity

Languages covered:
* MPI+OpenMP+CUDA: MPI for distribution (one rank per *node*), OpenMP for intra-node parallelism (heirarchically-parallel, one thread per tile/row of tiles), CUDA for GPU components (rows of tiles distributed cyclically per node).
* Chapel: One task per tile/row of tiles, distributed to nodes, threads, GPUs according to the same cyclic distribution as MPI+OpenMP+CUDA.
* CUDA-Baseline: *Unpartitionable*, used for validation and scaling experiments.

In addition to a bespoke edge-centric kernel, this work leverages a hand-translated version of the vertex-centric kernel pipeline from cuGraph (https://github.com/rapidsai/cugraph) licensed under Apache 2.0. Please see NOTICE for a description of which elements were reused and where.

Please Cite:
**Chapel for Parallel AND Distributed GPU Computing: A Case Study with Jaccard Similarity**, Paul Sathre, Wu-chun Feng, In *Proceedings of the 55th International Conference on Parallel Processing (ICPP'26)*, Singapore, Singapore, October 2026. https://doi.org/10.1145/3832810.3832909
  * Introduces the partitioning approach, the Chapel, and MPI+OpenMP+CUDA implementations

Leverages a tiled decomposition similar to a sparse-matrix multiply to distribute to workload to multiple GPUS, and/or oversubscription. The dataset must be stored in bidirectional-CSR, compatible with our prior works. A preprocessor from MatrixMarket (.mtx) is provided in `CUDA-Baseline/fileConvert`.
* Single-GPU-ammenable input data can be found here: [ICPP'26 Input BiCSR32 Data](https://chrec.cs.vt.edu/Jaccard/bicsr32-data/index.html)
The monolithic output file *must* be stored on a parallel filesystem visible by all participating nodes with at least close-to-open file consistency.
