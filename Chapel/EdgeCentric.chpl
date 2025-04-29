module EdgeCentric {
  use CSR;
  use GPU;
  use Time;
  use GPUCommon;
  use BitOps;
  config param useInsituECWeights : bool = true;

  proc Jaccard(type idxType, ref rowOffsets : [], in row_bounds : 2*idxType, ref rowIndices : [], in remapRowIndicesAmount : idxType, ref colOffsets : [], in col_bounds : 2*idxType, ref colIndices : [], in remapColIndicesAmount : idxType, type weightType, ref rowWeights : [] weightType, ref colWeights : [] weightType, ref outWeights : [] weightType, param isWeighted : bool, const host : locale) {
//  proc Jaccard(type csr_type : unmanaged CSR_array_partition, in inRows : CSR_base, in inCols : CSR_base, inout outRows : CSR_base, param isWeighted : bool) {
    var rowOffSize = rowOffsets.size-1;
    var colOffSize = colOffsets.size-1;
    
    var tile_time : stopwatch;
    var scan_time : stopwatch;
    var intersect_time : stopwatch;
    var weights_time : stopwatch;
      //EC-specific buffers
      var rowDests: [rowIndices.domain] rowIndices.eltType = noinit;
      var colDests: [colIndices.domain] colIndices.eltType = noinit;
      //writeln("row_bounds: ", row_bounds, ", col_bounds: ", col_bounds);
      //Do the kernel computation
      tile_time.clear();
      tile_time.start();
      scan_time.clear();
      scan_time.start();
      //Scan
      @assertOnGpu
      @gpu.blockSize(512)
      foreach i in rowOffsets.domain {
        //Compute offset remap
        var offsetRemap : i.type;
        offsetRemap = row_bounds(0);
        if (i>=0) && (i<rowOffSize) {
          //Compute dests remap
          var jRange : 2*rowOffsets.eltType;
          jRange(0) = (rowOffsets[i]-remapRowIndicesAmount) : rowOffsets.eltType;
          jRange(1) = (rowOffsets[i+1]-remapRowIndicesAmount) : rowOffsets.eltType;
          for j in jRange(0)..<jRange(1) {
            rowDests[j] = (i + offsetRemap) : rowIndices.eltType;
          }
        }
      }
      @assertOnGpu
      @gpu.blockSize(512)
      foreach i in colOffsets.domain {
        //Compute offset remap
        var offsetRemap : i.type;
        offsetRemap = col_bounds(0);
        if (i>=0) && (i<colOffSize){
          //Compute dests remap
          var jRange : 2*colOffsets.eltType;
          jRange(0) = (colOffsets[i]-remapColIndicesAmount) : colOffsets.eltType;
          jRange(1) = (colOffsets[i+1]-remapColIndicesAmount) : colOffsets.eltType;
          for j in jRange(0)..<jRange(1) {
            colDests[j] = (i + offsetRemap) : colIndices.eltType;
          }
        }
      }
      scan_time.stop();
      writeln("EC_Scan Elapsed (s): ", scan_time.elapsed());

      //perform JS computations
      //Intersection
      intersect_time.clear();
      intersect_time.start();
      @assertOnGpu
      @gpu.blockSize(512)
      foreach i in outWeights.domain {
        var Ni : idxType;
        var Nj : idxType;

        var col : idxType = rowIndices[i];
        var row : idxType = rowDests[i];
        var refs : idxType;
        var cur : idxType;
	var ref_col : idxType;
	var cur_col : idxType;
        //Only compute on pairs that are both local
        if (row >= row_bounds(0) && row < row_bounds(1) && col >= col_bounds(0) && col < col_bounds(1)) {
          //Adjust row and col to their actual positions in their respective partitions
          row -= row_bounds(0);
          col -= col_bounds(0);
          //Compute sizes from adjusted row and col
          var rowRange : 2*rowOffsets.eltType;
          var colRange : 2*colOffsets.eltType;
          var refRange : 2*colOffsets.eltType;
          var curRange : 2*rowOffsets.eltType;
          rowRange(0) = (rowOffsets[row]-remapRowIndicesAmount) : rowOffsets.eltType;
          rowRange(1) = (rowOffsets[row+1]-remapRowIndicesAmount) : rowOffsets.eltType;
          Ni  = rowRange(1)-rowRange(0);
          colRange(0) = (colOffsets[col]-remapColIndicesAmount) : colOffsets.eltType;
          colRange(1) = (colOffsets[col+1]-remapColIndicesAmount) : colOffsets.eltType;
          Nj  = colRange(1)-colRange(0);
          refs = col ;
          refRange = colRange;
          ref refIndices = if (Ni < Nj) then rowIndices else colIndices; //Alias the arrays for convenience
          if (Ni <Nj) {
            refs = row ;
            refRange = rowRange;
          }
          cur = row;
          curRange = rowRange;
          ref curIndices = if (Ni < Nj) then colIndices else rowIndices; //Alias the arrays for convenience
          if (Ni <Nj) {
            cur = col ;
            curRange = colRange;
          }
          //Hope these just optimize out if unused since an if(param) is not quite the same as an #ifdef
          var curDepth : idxType;
          var refLen : idxType;
          var curLen : idxType;
          var useLinearSearch : bool = false;
          if (GPUCommon.useHybridSearch) {
            refLen = if (Ni < Nj) then Ni else Nj;
            curLen = if (Ni < Nj) then Nj else Ni;
            curDepth = numBits(idxType) - clz(curLen); //Fast Int Log2
            useLinearSearch = ((curLen + refLen) < (refLen * curDepth));
          }
          // compute new intersection weights
          // search for the element with the same column index in the reference row
          if (!GPUCommon.useHybridSearch || !useLinearSearch) {
            var j = refRange(0);
            while (j < refRange(1)) {
              //FIXME: This forall used to work before we switched to 2-in-parts
              //for j in refRange(0)..<refRange(1){
              ref_col = refIndices[j];
              // binary search (column indices are sorted within each row)
              var left  = curRange(0);
              var right = curRange(1) - 1;
              while (left <= right) {
                var middle = (left + right) >> 1;
                cur_col = curIndices[middle];
                if (cur_col > ref_col) {
                  right = middle - 1;
                } else if (cur_col < ref_col) {
                  left = middle + 1;
                } else {
                  outWeights[i] = outWeights[i]+1;
                  break;
                }
              }
            j += 1;
            }
          } else if (GPUCommon.useHybridSearch && useLinearSearch) {
            var ref_idx : idxType = refRange(0);
            var ref_end : idxType = refRange(1)-1;
            var cur_idx : idxType = curRange(0);
            var cur_end : idxType = curRange(1)-1;
            while (ref_idx <= ref_end && cur_idx <= cur_end) {
              cur_col = curIndices[cur_idx];
              ref_col = refIndices[ref_idx];
              if (ref_col == cur_col) {
                outWeights[i] += 1;
                cur_idx += 1;
                ref_idx += 1;
              } else if (cur_col > ref_col) {
                ref_idx += 1;
              } else {
                cur_idx += 1;
              }
            }
          }
          //Weight goes here
          if (useInsituECWeights) {
            outWeights[i]= outWeights[i]/(Ni + Nj - outWeights[i]);
          }
        }  //End partition check
      }
      intersect_time.stop();
      writeln("EC_Intersect Elapsed (s): ", intersect_time.elapsed());
      //Weights
      if (!useInsituECWeights) {
        weights_time.clear();
        weights_time.start();
        @assertOnGpu
        @gpu.blockSize(512)
        foreach i in outWeights.domain {
          var Ni : idxType;
          var Nj : idxType;

          //These two should both draw from the row partition since our index space is aligned to the out tile-row (which matches in row partition)
          var col : idxType = rowIndices[i];
          var row : idxType = rowDests[i];
          //Only compute on pairs that are both local and in the output tile
          if (row >= row_bounds(0) && row < row_bounds(1) && col >= col_bounds(0) && col < col_bounds(1)) {
            //Adjust row and col to their actual positions in their respective partitions
            row -= row_bounds(0);
            col -= col_bounds(0);
            var rowRange : 2*rowOffsets.eltType;
            var colRange : 2*colOffsets.eltType;
            rowRange(0) = (rowOffsets[row]-remapRowIndicesAmount) : rowOffsets.eltType;
            rowRange(1) = (rowOffsets[row+1]-remapRowIndicesAmount) : rowOffsets.eltType;
            Ni  = rowRange(1)-rowRange(0);
            colRange(0) = (colOffsets[col]-remapColIndicesAmount) : colOffsets.eltType;
            colRange(1) = (colOffsets[col+1]-remapColIndicesAmount) : colOffsets.eltType;
            Nj  = colRange(1)-colRange(0);
            outWeights[i]= outWeights[i]/(Ni + Nj - outWeights[i]);
            //forall i in (offsets.size - 1) {
          }  //End partition check
        }
        weights_time.stop();
        writeln("EC_Weights Elapsed (s): ", weights_time.elapsed());
      }
      tile_time.stop();
    writeln("Tile Elapsed (s): ", tile_time.elapsed());
  }
}
