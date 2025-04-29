module VertexCentric {
  use CSR;
  use GPU;
  use Time;
  use CTypes;
  use GPUCommon;
  use BitOps;

  config var isectFile = "" : string;
  proc Jaccard(type idxType, ref rowOffsets : [], in row_bounds : 2*idxType, ref rowIndices : [], in remapRowIndicesAmount : idxType, ref colOffsets : [], in col_bounds : 2*idxType, ref colIndices : [], in remapColIndicesAmount : idxType, type weightType, ref rowWeights : [] weightType, ref colWeights : [] weightType, ref outWeights : [] weightType, param isWeighted : bool, const host : locale) {
    //Do stuff
    var rowOffSize = rowOffsets.size-1;
    var colOffSize = colOffsets.size-1;

    var rowsum_time : stopwatch;
    var fill_time : stopwatch;
    var intersect_time : stopwatch;
    var weights_time : stopwatch;
    var tile_time : stopwatch;
    var writeWork : int(64);
    var writeBlock : 3*int(64);
    var writeGrid : 3*int(64);
      //RowSum
      var partialRowSum: [rowOffsets.domain.lowBound..<rowOffsets.domain.highBound] rowWeights.eltType = noinit;
      var partialColSum: [colOffsets.domain.lowBound..<colOffsets.domain.highBound] colWeights.eltType = noinit;
      tile_time.clear();
      tile_time.start();
      rowsum_time.clear();
      rowsum_time.start();
      //Hopefully running two loops doesn't cause too much degradation
      if (isWeighted) {
        assert(false, "Weighted RowSum not yet implemented");
      } else {
        //blocksize (32x,4y,1z)
        @assertOnGpu
        @gpu.blockSize(128)
        foreach x in partialRowSum.domain {
          var start = (rowOffsets[x]- remapRowIndicesAmount) : rowOffsets.eltType;
          var end = (rowOffsets[x+1]- remapRowIndicesAmount) : rowOffsets.eltType;
          partialRowSum[x] = end-start;
        }
        @assertOnGpu
        @gpu.blockSize(128)
        foreach x in partialColSum.domain {
          var start = (colOffsets[x]- remapRowIndicesAmount) : colOffsets.eltType;
          var end = (colOffsets[x+1]- remapRowIndicesAmount) : colOffsets.eltType;
          partialColSum[x] = end-start;
        }
      }
      rowsum_time.stop();
    writeln("VC_RowSum Elapsed (s): ", rowsum_time.elapsed());
      //Fill is trivial
      //FIXME: Will need to think about how to share the intersection array between a single output tileRow
      var intersectWeight: [outWeights.domain] outWeights.eltType = noinit;
      var neighborSum: [outWeights.domain] outWeights.eltType = noinit;
      fill_time.clear();
      fill_time.start();
      //@assertOnGpu
      //@gpu.blockSize(256)
      intersectWeight = 0.0 : outWeights.eltType;
      fill_time.stop();
    writeln("VC_Fill Elapsed (s): ", fill_time.elapsed());
      //Intersection
      //blocksize below
      param isYBlock = 4;
      param isXBlock = 32 / isYBlock;
      param isZBlock = 8;
      var isXGrid = 1;
      var isYGrid = 1;
      var isZGrid = min((max(rowOffSize, colOffSize) + isZBlock -1)/isZBlock, MAX_GPU_BLOCKS);


      //As of 1.30, only 1D foralls are supported, need to convert 3D->linear->3D threads
      var workSize : int(64) = ((isXBlock*isXGrid)*(isYBlock*isYGrid)*(isZBlock*isZGrid));
      writeWork = workSize;
      writeGrid = (isXGrid, isYGrid, isZGrid);
      writeBlock =(isXBlock, isYBlock, isZBlock);  
      intersect_time.clear();
      intersect_time.start();
      if (isWeighted) {
        assert(false, "Weighted VC Intersection not yet implemented");
      }
      //
      @assertOnGpu
      @gpu.blockSize(256)
      foreach linear_id in 0..<workSize {
      var tid = get_ND_ID((isXGrid, isYGrid, isZGrid), (isXBlock, isYBlock, isZBlock), linear_id);
      //Since by clauses are breaking GPU-ization in 1.30, replace with whiles
      var row = (tid.global_id(2) + row_bounds(0)) : idxType; //since this always starts at zero, we actually have to adjust the *other* way
      while (row >= row_bounds(0) && row < row_bounds(1)) { //Row will always be within the local partition, but only evaluate the desired output tile
        //Adjust row to its actual position
        //Can't replace the row since it's used as the loop variable
        var remappedRow = row-row_bounds(0);
        var jRange : 2*rowOffsets.eltType;
        jRange(0) = (rowOffsets[remappedRow]-remapRowIndicesAmount) : rowOffsets.eltType;
        jRange(1) = (rowOffsets[remappedRow+1]-remapRowIndicesAmount) : rowOffsets.eltType;
        var j = jRange(0)+tid.global_id(1);
        while (j < jRange(1)) {
          var col : idxType = rowIndices[j]; //Col may point to a non-local partition
          // restrict partition to output tile to reduce redundant computation
          if (col >= col_bounds(0) && col < col_bounds(1)) { // So we can check for locality by only checking col
            //Adjust col to its actual position
            col -= col_bounds(0);
            // find which row has least elements (and call it reference row)
            var rowRange : 2*rowOffsets.eltType;
            var colRange : 2*colOffsets.eltType;
            rowRange(0) = (rowOffsets[remappedRow]-remapRowIndicesAmount) : rowOffsets.eltType;
            rowRange(1) = (rowOffsets[remappedRow+1]-remapRowIndicesAmount) : rowOffsets.eltType;
            colRange(0) = (colOffsets[col]-remapColIndicesAmount) : colOffsets.eltType;
            colRange(1) = (colOffsets[col+1]-remapColIndicesAmount) : colOffsets.eltType;
            var Ni  = rowRange(1)-rowRange(0);
            var Nj  = colRange(1)-colRange(0);
            var refer = if (Ni < Nj) then remappedRow else col;
            var refRange = if (Ni < Nj) then rowRange else colRange;
            ref refIndices = if (Ni < Nj) then rowIndices else colIndices; //Alias the arrays for convenience
            var cur = if (Ni < Nj) then col else remappedRow;
            var curRange = if (Ni < Nj) then colRange else rowRange;
            ref curIndices = if (Ni < Nj) then colIndices else rowIndices; //Alias the arrays for convenience

            var curDepth : idxType;
            var refLen : idxType;
            var curLen : idxType;
            var useLinearSearch : bool = false;
            var cur_idx : idxType;
            var cur_end : idxType;
            if (GPUCommon.useHybridSearch) {
              refLen = if (Ni < Nj) then Ni else Nj;
              curLen = if (Ni < Nj) then Nj else Ni;
              curDepth = numBits(idxType) - clz(curLen); //Fast Int Log2
              useLinearSearch = ((curLen + (refLen / tid.global_dim(0))) < ((refLen / tid.global_dim(0)) * curDepth));
              cur_idx = curRange(0);
              cur_end = curRange(1)-1;
            }

            // compute new sum weights
            neighborSum[j] = partialRowSum[remappedRow] + partialColSum[col];
          
            //compute new intersection weights
            // search for the element with the same column index in the reference row
            //forall x in 0..<isXGrid*isXBlock {
            var i = refRange(0)+tid.global_id(0);
            while (i < refRange(1)) {
            //for i in (offsets[refer]+tid.global_id(0))..<offsets[refer+1] by tid.global_dim(0) { // offsets[ref..ref+1] / Z
              var match = -1 : idxType;
              var ref_col = refIndices[i];
              var ref_val : outWeights.eltType;
              //if (isWeighted) {
              //  assert(false, "Weighted VC Intersection not yet implemented");
              //  //TODO ref_val = partInRows.weights[ref_col];
              //} else {
                ref_val = 1.0;
              //}

              var cur_col :idxType;
              if (!GPUCommon.useHybridSearch || !useLinearSearch) {
                //binary search (column indices are sorted within each row)
                var left = curRange(0);
                var right = curRange(1)-1;
                while (left <= right) {
                  var middle = (left + right) >> 1;
                  cur_col = curIndices[middle];
                  if (cur_col > ref_col) {
                    right = middle-1;
                  } else if (cur_col < ref_col) {
                    left = middle+1;
                  } else {
                    match = middle;
                    break;
                  }
                }
              } else if (GPUCommon.useHybridSearch && useLinearSearch) {
                while (cur_idx <= cur_end) {
                  cur_col = curIndices[cur_idx];
                  if (ref_col == cur_col) {
                    match = cur_idx;
                    cur_idx += 1; //advance; this thread's next value must necessarily be > ref_col
                    break;
                  } else if (cur_col > ref_col) {
                    break; //do not advance; this thread's next value may be < cur_col
                  } else {
                    cur_idx += 1;
                  }
                }
              }

              //If the element with the same column index in the reference row has been found
              if (match != -1) {
                gpuAtomicAdd(intersectWeight[j], ref_val);
              }
            i += tid.global_dim(0);
            } //close 'z' forall and 'i' for loops
          } //close partition check
        j += tid.global_dim(1);
        } //close 'y' forall and 'j' for loops
      row += tid.global_dim(2) : rowOffsets.eltType;
      } }  //close 'z' forall and 'row' for loops
      intersect_time.stop();
    writeln("VC_Intersect Elapsed (s): ", intersect_time.elapsed());
      
      //JaccardWeights
      weights_time.clear();
      weights_time.start();
      //@assertOnGpu
      @gpu.blockSize(256)
      foreach i in outWeights.domain {
        var col : idxType = rowIndices[i]; //Only need to check col_bounds, tileRows don't share an outWeights
        if (col >= col_bounds(0) && col < col_bounds(1)) {
          outWeights[i] = intersectWeight[i] / (neighborSum[i] - intersectWeight[i]);
        }
      }
      weights_time.stop();
      tile_time.stop();
      //Copy arrays out
      //FIXME, once we can coerce on the host, no need to write offsets/indices here
    writeln("VC_Weights Elapsed (s): ", weights_time.elapsed());
    writeln("Tile Elapsed (s): ", tile_time.elapsed());
  }
}
