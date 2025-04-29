prototype module GPUCommon {
  //Everything in this module needs to be callable from the GPU
  use CTypes; 
  use CSR;
  use EdgeCentric;
  use VertexCentric;
  use Time;
  use IO;
  use BlockDist;
  config param useHybridSearch : bool = true;
  config var printNNZs = false;
//  param MAX_GPU_BLOCKS=33554432;
  param MAX_GPU_BLOCKS=65535;
  enum implOptions {
    EC,
    VC,
    CoarseHybrid, //Decide per problem
    TileRowHybridGPU, //Decide per tile-row (per-GPU)
    TileHybridGPU //Decide per tile (in-GPU)
  }
  config var kernImpl = implOptions.EC; //Which kernel route to use
  //Fixme, once we add the merge-path option in the IS kernels, tune this down to 6.0
  config var hybridECThreshold : real(32) = 32.0; //Maximum density to use EC, VC above
  config var numParts : int = here.gpus.size;
  config var maxGPUs : int = Locales.size*here.gpus.size;

  config var safeWriteSleepSec = 0.000001;
  //Will only allow even or odd locales to co-open the file
  //Even/odd tasks can steal the lock from another even/odd, but not from the opposite
  proc safeWrite(ref lock : atomic int, ref data : CSR_array_partition) {
    var myID = here.id;
    const refID = myID;
    myID = if (myID == 0) then Locales.size else myID; //Replace locale 0's reserved value
    myID = if ((myID & 1) != 0) then -myID else myID; //Replace odd locales' values
    var cur = lock.read();
    while (true) {
      if (cur == 0 || sgn(cur) == sgn(myID)) { //Should try to acquire
        //Use a sum so co-occupiers can acquire/release in any order
        var newVal = cur+myID;
        if(lock.compareExchange(cur, newVal)) { //Success, cur was still valid
          cur = newVal;
          //Do write
          var part_write_time : stopwatch;
          part_write_time.clear();
          part_write_time.start();
          var myoutFile = IO.open(data.pathToFile, ioMode.rw);
          var myWriter = myoutFile.writer(serializer = new binarySerializer(endian = ioendian.little, _structured = false), locking = false, hints = IO.ioHintSet.sequential);
          myWriter.write(data);
          myWriter.flush();
          myWriter.close();
          var write_sync_time : stopwatch;
          write_sync_time.clear();
          write_sync_time.start();
          myoutFile.fsync();
          write_sync_time.stop();
          writeln("Partition_WriteSync Elapsed (s): ", write_sync_time.elapsed());
          myoutFile.close();
          part_write_time.stop();
          writeln("Partition_WriteIO Elapsed (s): ", part_write_time.elapsed());
          //Release
          while (true) { //Other co-occupiers may modify cur, so keep trying
            newVal = cur-myID;
            if (lock.compareExchange(cur, newVal)) {
              return; //Success
            }
          }
        }
      }
      //Occupied by possibly-adjacent task(s) or failed to acquire
      Time.sleep(safeWriteSleepSec);
      cur = lock.read();
    }
  }

  //Memory-related vars
  config var fixedVRAMOverhead : int(64) = 500*1024*1024;
  //config var maxVRAM : int(64) = 24*1024*1024*1024;
  config var maxVRAM : int(64) = 80*1024*1024*1024;
  config var allowedVRAMRatio = 0.9;
  config var VRAMLockSleepSec = 0.000001; //The base amount of time to wait
  config var VRAMLockSleepIncr = 2.0; //The multiplier to scale up wait time when the device is full
  var maxVRAMAlloc : int(64) = ((maxVRAM*allowedVRAMRatio)-fixedVRAMOverhead) : int(64);
  proc reserveVRAM(ref lock : atomic int(64), in resvBytes : int(64)) {
    var cur = lock.read();
    var old = cur;
    var wait = VRAMLockSleepSec;
    while (true) {
      if (cur+resvBytes < maxVRAMAlloc) { //Can fit
        if (lock.compareExchange(cur, cur+resvBytes)) { //Success
          return;
        }
        old = cur; //Cur mismatched, now updated, but no need to increase sleep time
      } else { // Too big
        cur = lock.read(); // keep checking for a decrease
        if (cur == old) { // no change, wait longer
          wait *= VRAMLockSleepIncr;
          //If it is already empty, then re-enter the loop, it'll either come back here, or else the cur has changed
//          writeln("Wait interval increased to ", wait, "(s)");
        } else {
          old = cur; //Changed, update and reset wait
          wait = VRAMLockSleepSec;
        }
      }
      Time.sleep(wait);
    }
  }
  proc releaseVRAM(ref lock : atomic int(64), in resvBytes : int(64)) {
    var cur = lock.read();
    while(!(lock.compareExchange(cur, cur-resvBytes))) {
      Time.sleep(VRAMLockSleepSec); //No need to increase wait, releasing VRAM is a good thing
    }
  }
  //Mix some CUDA and SYCL abstractions
  //For tuples, X=0, Y=1, Z=2
  record nd_item {
    var global_id : 3*int(64);
    var block_id : 3*int(64);
    var thread_id : 3*int(64);
    var global_dim : 3*int(64);
    var grid_dim : 3*int(64);
    var block_dim : 3*int(64);
  }

  //Just a shorthand to de-linearize the ID
  //For tuples, X=0, Y=1, Z=2
  proc get_ND_ID(in gridDim : 3*int(64), in blockDim : 3*int(64), in linearID : int(64)) : nd_item {
    var ret : nd_item;
    ret.block_dim = blockDim;
    ret.grid_dim = gridDim;
    ret.global_dim = ((blockDim(0)*gridDim(0)), (blockDim(1)*gridDim(1)), (blockDim(2)*gridDim(2)));
    var inBlockLinear = linearID % (blockDim(0)*blockDim(1)*blockDim(2));
    var blockLinear = linearID / (blockDim(0)*blockDim(1)*blockDim(2)) : int(64);
    ret.thread_id(0) = inBlockLinear % blockDim(0);
    ret.thread_id(1) = (inBlockLinear / blockDim(0)) : int(64) % (blockDim(1));
    ret.thread_id(2) = (inBlockLinear / (blockDim(0) * blockDim(1))) : int(64);
    ret.block_id(0) = blockLinear % gridDim(0);
    ret.block_id(1) = (blockLinear / gridDim(0)) : int(64) % (gridDim(1));
    ret.block_id(2) = (blockLinear / (gridDim(0) * gridDim(1))) : int(64);
    ret.global_id(0) = ret.thread_id(0) + ret.block_id(0)*blockDim(0);
    ret.global_id(1) = ret.thread_id(1) + ret.block_id(1)*blockDim(1);
    ret.global_id(2) = ret.thread_id(2) + ret.block_id(2)*blockDim(2);
    return ret;
  }

  //This function is responsible for tile/task generation, IO, and GPU dispatch
  private proc jaccard(in inBase : unmanaged CSR_base, in outBase : unmanaged CSR_base, param iWidth : int, param oWidth : int, param wWidth : int, param isWeighted : bool) {
//    startVerboseGpu();
//Begin lowered preamble
    assert(!isWeighted, "Weighted input support not yet implemented");
    type arrType = unmanaged CSR_array_partition(iWidth, oWidth, wWidth);
    type idxType = int (if (iWidth == 64 || oWidth == 64) then 64 else 32);
    type weightType = real(wWidth);
    const OnePerLoc = blockDist.createDomain(Locales.domain);
    var gpuLock : [OnePerLoc][0..<here.gpus.size] atomic int(64);
    var numGPUs = Locales.size*here.gpus.size;
    numGPUs = if (numGPUs < maxGPUs) then numGPUs else maxGPUs;
    numGPUs = if (numParts < numGPUs) then numParts else numGPUs;
    //need this for safeWrite
    var usedNodes = (numGPUs/here.gpus.size) + (if (numGPUs % here.gpus.size != 0) then 1 else 0);
    assert((usedNodes == 1 || (usedNodes & 1) == 0), "actually-used Locales must be 1 or even to ensure parallel write consistency");
    assert((numParts == 1 || (numParts & 1) == 0), "numParts must be 1 or even to ensure parallel write consistency");
    var writeLock : atomic int = 0; //0 empty, negative is (co-)occupying odd locale(s), positive is (co-)occupying even locale(s)
    //Figure out graph density
    var density = (inBase.numEdges : real)/(inBase.numVerts : real);
    kernImpl = if (kernImpl == implOptions.CoarseHybrid) then (if (density < hybridECThreshold) then implOptions.EC else implOptions.VC) else kernImpl;
    //distribute the locales array, per Brad's suggestion
    var inParts: [OnePerLoc][0..<numParts] arrType?;
    var partsReady: [OnePerLoc][0..<numParts] sync bool;
    var tile_row_task : stopwatch;
    tile_row_task.clear();
    tile_row_task.start();
    //distribute tileRows to physical GPUs
    coforall tileRow in {0..<numParts} with (ref gpuLock, ref writeLock, in density, in kernImpl, ref inParts, ref partsReady) {
      on Locales[(tileRow % numGPUs) / here.gpus.size] {
        const host = here;
	const hostID = here.id;
        var partInRows = inBase.getEqualPartition(numParts, tileRow, arrType);
        var row_region_time : stopwatch;
        //TO to IO for the entire tileRow
        row_region_time.clear();
        row_region_time.start();
        var part_read_time : stopwatch;
        part_read_time.clear();
        part_read_time.start();
        //Remove Trys and itemize stopwatch further
        //try! {
          var read_open_time, read_newDeser_time, read_newChannel_time, read_channelRead_time, read_close_time : stopwatch;
          read_open_time.clear();
          read_open_time.start();
          var readFile = IO.open(inBase.pathToFile, IO.ioMode.r);
          read_open_time.stop();
          writeln("ReadIO_Open Elapsed (s): ", read_open_time.elapsed());
          read_newDeser_time.clear();
          read_newDeser_time.start();
          var inDeser = new binaryDeserializer(endian = ioendian.native, _structured=false);
          read_newDeser_time.stop();
          writeln("ReadIO_NewDeserializer Elapsed (s): ", read_newDeser_time.elapsed());
          read_newChannel_time.clear();
          read_newChannel_time.start();
          var inChannel = readFile.reader(deserializer=inDeser, locking = false, hints = IO.ioHintSet.sequential);
          read_newChannel_time.stop();
          writeln("ReadIO_NewChannel Elapsed (s): ", read_newChannel_time.elapsed());
          read_channelRead_time.clear();
          read_channelRead_time.start();
          inChannel.read(partInRows);
          read_channelRead_time.stop();
          writeln("ReadIO_ChannelRead Elapsed (s): ", read_channelRead_time.elapsed());
          read_close_time.clear();
          read_close_time.start();
          inChannel.close();
          read_close_time.stop();
          writeln("ReadIO_Close Elapsed (s): ", read_close_time.elapsed());
        //}
        part_read_time.stop();
        writeln("Partition_ReadIO Elapsed (s): ", part_read_time.elapsed());
        inParts[hostID][tileRow] = partInRows;
        partsReady[hostID][tileRow].writeEF(true);
        const gpuID = (partInRows.partID % numGPUs) % here.gpus.size;
        const gpu = here.gpus[gpuID];
        var partOutRows = partInRows.cloneForOutput(arrType);
        partOutRows.pathToFile = outBase.pathToFile;
        //Figure out row density
        density = (partInRows.idxDom.size : real)/(partInRows.offDom.size : real);
        kernImpl = if (kernImpl == implOptions.TileRowHybridGPU) then (if (density < hybridECThreshold) then implOptions.EC else implOptions.VC) else kernImpl;
        //End lowered preamble
        //Begin lifted code

        //Need to copy scalars from unmanaged pointers so that they can be copied to GPU correctly
        var row_bounds : 2*idxType = (partInRows.partStart : idxType, partInRows.partEnd : idxType);
        var remapRowIndicesAmount : int(partInRows.iWidth) = partInRows.partStartIndices;
//            writeln("Partion host inIndices: ", c_ptrTo(partInRows.indices[0]));

        //Declare device arrays, using element-types and sizes from the CSR objects for convenience
        var resvTRBytes : int(64) = (partInRows.offsets.size*numBytes(partInRows.offsets.eltType)
                                   +(partInRows.indices.size*numBytes(partInRows.indices.eltType)
                                   +(partInRows.weights.size*numBytes(partInRows.weights.eltType))))
                                   +(partOutRows.weights.size*numBytes(partOutRows.weights.eltType));
        var tileRow_vramAcq : stopwatch;
        tileRow_vramAcq.clear();
        tileRow_vramAcq.start();
        reserveVRAM(gpuLock[hostID][gpuID], resvTRBytes);
        tileRow_vramAcq.stop();
        writeln("TileRow_VRAMAcquire Elapsed (s): ", tileRow_vramAcq.elapsed());
        { //Ensure memory scope is fully-contained
          //Need an outer-scoped variable to store a value from the out array to force a flush
//          var foo : partInRows.weights.eltType;
          on gpu {
            var row_h2d_time : stopwatch;
            row_h2d_time.clear();
            row_h2d_time.start();
            var rowOffsets: [partInRows.offDom] partInRows.offsets.eltType = partInRows.offsets;
            var rowIndices: [partInRows.idxDom] partInRows.indices.eltType = partInRows.indices;
            var rowWeights: [partInRows.weightDom] partInRows.weights.eltType = noinit;
            if (isWeighted) {
              rowWeights = partInRows.weights;
            }
            var row_fill_time : stopwatch;
            row_fill_time.clear();
            row_fill_time.start();
            var outWeights: [partOutRows.weightDom] partOutRows.weights.eltType = (0.0 : partOutRows.weights.eltType); //EC uses += in the intersection, so must be initialized
            row_fill_time.stop();
            writeln("Row_Fill Elapsed (s): ", row_fill_time.elapsed());
            row_h2d_time.stop();
            writeln("TileRow_Init_and_H2D Elapsed (s): ", row_h2d_time.elapsed());
            //End lifted code
              var tile_col_task : stopwatch;
              tile_col_task.clear();
              tile_col_task.start();
            coforall tileID in {tileRow..#numParts} with (ref partInRows, ref partOutRows, ref rowOffsets, ref rowIndices, ref rowWeights, ref outWeights, in density, in kernImpl, ref inParts, ref partsReady) {
              var tileCol = tileID % numParts;
              //If the column data is remote, only one GPU on this locale should copy it
              var rowAligns : bool = (tileRow % host.gpus.size == tileCol % host.gpus.size);
              var isSameNode : bool = ((tileRow/host.gpus.size) % Locales.size == (tileCol / host.gpus.size) % Locales.size);
              //The lap should wrap around in the forward direction
              var isSameLap : bool = (tileID > tileRow && tileID < tileRow+numGPUs);
              var tile_col_region : stopwatch;
              tile_col_region.clear();
              tile_col_region.start();
              on host do if (rowAligns && !isSameNode && isSameLap) { //This must be explicitly on the host
                partsReady[(tileCol % numGPUs) / host.gpus.size][tileCol].readFF();
                //postfix to remove nilable and actually make a copy
                var part_remote_time : stopwatch;
                part_remote_time.clear();
                part_remote_time.start();
                inParts[hostID][tileCol] = inParts[(tileCol % numGPUs) / host.gpus.size][tileCol]!.cloneForOutput() : arrType;
                part_remote_time.stop();
                writeln("Partition_ReadRemote Elapsed (s): ", part_remote_time.elapsed());
                partsReady[hostID][tileCol].writeEF(true);
              }
              //But everyone has to wait for it to be ready
              partsReady[hostID][tileCol].readFF();

              var partInCols = inParts[hostID][tileCol]!;
              //Figure out tile density
              density = ((partInRows.idxDom.size + partInCols.idxDom.size) : real)/((partInRows.offDom.size + partInCols.offDom.size) : real);
              kernImpl = if (kernImpl == implOptions.TileHybridGPU) then (if (density < hybridECThreshold) then implOptions.EC else implOptions.VC) else kernImpl;
              var col_bounds : 2*idxType = (partInCols.partStart : idxType, partInCols.partEnd : idxType);
              var remapColIndicesAmount : int(partInCols.iWidth) = partInCols.partStartIndices;
              var resvTCBytes : int(64) = (partInCols.offsets.size*numBytes(partInCols.offsets.eltType))
                                         +(partInCols.indices.size*numBytes(partInCols.indices.eltType))
                                         +(partInCols.weights.size*numBytes(partInCols.weights.eltType));
              if (kernImpl == implOptions.VC) {
                resvTCBytes += numBytes(partOutRows.weights.eltType)
                              *((partInRows.offsets.size+partInCols.offsets.size) //partial sums
                               +(2*partOutRows.weights.size)); //intersections and neighbor sums
              } else if (kernImpl == implOptions.EC) {
                resvTCBytes += (partInRows.indices.size*numBytes(partInRows.indices.eltType)) //dest
                              +(partInCols.indices.size*numBytes(partInCols.indices.eltType)); //dest
              } else {
                assert(false, "Should've picked one of the two kernel paths by now");
              }
              var tileCol_vramAcq : stopwatch;
              tileCol_vramAcq.clear();
              tileCol_vramAcq.start();
              reserveVRAM(gpuLock[hostID][gpuID], resvTCBytes);
              tileCol_vramAcq.stop();
              writeln("TileCol_VRAMAcquire Elapsed (s): ", tileCol_vramAcq.elapsed());
              { //Ensure memory scope is fully-contained
                //Begin TileCol GPU memory region
                var col_h2d_time : stopwatch;
                col_h2d_time.clear();
                col_h2d_time.start();
                var colOffsets: [partInCols.offDom] partInCols.offsets.eltType = partInCols.offsets;
                var colIndices: [partInCols.idxDom] partInCols.indices.eltType = partInCols.indices;
                var colWeights: [partInCols.weightDom] partInCols.weights.eltType = noinit;
                if (isWeighted) {
                  colWeights = partInCols.weights;
                }
                col_h2d_time.stop();
                writeln("TileCol_Init_and_H2D Elapsed (s): ", col_h2d_time.elapsed());
                //These whole functions move into the GPU region
                if (kernImpl == implOptions.VC) {
                  VertexCentric.Jaccard(idxType, rowOffsets, row_bounds, rowIndices, remapRowIndicesAmount, colOffsets, col_bounds, colIndices, remapColIndicesAmount, weightType, rowWeights, colWeights, outWeights, isWeighted, host);
                } else if (kernImpl == implOptions.EC) {
                  EdgeCentric.Jaccard(idxType, rowOffsets, row_bounds, rowIndices, remapRowIndicesAmount, colOffsets, col_bounds, colIndices, remapColIndicesAmount, weightType, rowWeights, colWeights, outWeights, isWeighted, host);
                } else {
                  assert(false, "Other kernel options not yet implemented!");
                }
                //End GPU pipeline functions
                //Begin lifted code
                if (printNNZs == true) {
                  var hostOutWeights = outWeights;
                  var count : rowIndices.eltType;
                  forall k in hostOutWeights with (+ reduce count) {
                    if ( k > (0 : hostOutWeights.eltType)){
                      count += 1;
                    }
                  }
                  writeln(" Pairs with non zero intersection : ", count);
                }
              }
              var tileCol_vramRel : stopwatch;
              tileCol_vramRel.clear();
              tileCol_vramRel.start();
              releaseVRAM(gpuLock[hostID][gpuID], resvTCBytes); //Ensure memory scope is fully-contained
              tileCol_vramRel.stop();
              writeln("TileCol_VRAMRelease Elapsed (s): ", tileCol_vramRel.elapsed());
              tile_col_region.stop();
              writeln("TileCol_Region Elapsed (s): ", tile_col_region.elapsed());
//              writeln("Tile ", (partInRows.partID, tileCol), " finished");
            } //coforall cols
            tile_col_task.stop();
            writeln("TileColTask_Region Elapsed (s): ", tile_col_task.elapsed());
            var row_d2h_time : stopwatch;
            row_d2h_time.clear();
            row_d2h_time.start();
//            writeln("Partion host outWeights: ", c_ptrTo(partOutRows.weights[0]));
            partOutRows.weights = outWeights;
            //use one of the values of outWeights so it is forced to copy before scope end
//            foo = partOutRows.weights[0];
            row_d2h_time.stop();
            writeln("TileRow_D2H Elapsed (s): ", row_d2h_time.elapsed());
          } //on gpu
        }
        var tileRow_vramRel : stopwatch;
        tileRow_vramRel.clear();
        tileRow_vramRel.start();
        releaseVRAM(gpuLock[hostID][gpuID], resvTRBytes); //Ensure memory scope is fully-contained
        tileRow_vramRel.stop();
        writeln("TileRow_VRAMRelease Elapsed (s): ", tileRow_vramRel.elapsed());
//        writeln("Row ", (partInRows.partID), " finished");

        //End lifted code
        //Begin lowered cleanup
//        writeln("TileRow: ", tileRow, " output: ", partOutRows);
        var safe_write_time : stopwatch;
        safe_write_time.clear();
        safe_write_time.start();
        safeWrite(writeLock, partOutRows);
        safe_write_time.stop();
        writeln("Partition_SafeWrite Elapsed (s): ", safe_write_time.elapsed());
        row_region_time.stop();
        writeln("TileRow_Region Elapsed (s): ", row_region_time.elapsed());
      } //on node-gpu
    } //coforall rows
    tile_row_task.stop();
    writeln("TileRowTask_Region Elapsed (s): ", tile_row_task.elapsed());

//End lowered cleanup
//  stopVerboseGpu();
  }
  private proc jaccard(in inBase : unmanaged CSR_base, in outBase : unmanaged CSR_base, param iWidth : int, param oWidth : int, param wWidth : int) {
    if (inBase.isWeighted) {
      jaccard(inBase, outBase, iWidth, oWidth, wWidth, true);
    } else {
      jaccard(inBase, outBase, iWidth, oWidth, wWidth, false);
    }
  }
  private proc jaccard(in inBase : unmanaged CSR_base, in outBase : unmanaged CSR_base, param iWidth : int, param oWidth : int) {
    if (inBase.isWeightT64) {
      jaccard(inBase, outBase, iWidth, oWidth, 64);
    } else {
      jaccard(inBase, outBase, iWidth, oWidth, 32);
    }
  }
  private proc jaccard(in inBase : unmanaged CSR_base, in outBase : unmanaged CSR_base, param iWidth : int) {
    if (inBase.isEdgeT64) {
      jaccard(inBase, outBase, iWidth, 64);
    } else {
      jaccard(inBase, outBase, iWidth, 32);
    }
  }
  //This is the entrypoint, the user shouldn't need to interact with the intermediate steps of the ladder
  proc jaccard(in inBase : unmanaged CSR_base, in outBase : unmanaged CSR_base) {
    if (inBase.isVertexT64) {
      jaccard(inBase, outBase, 64);
    } else {
      jaccard(inBase, outBase, 32);
    }
  }
}
