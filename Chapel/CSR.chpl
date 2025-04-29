//Has to be prototype because the IO calls throw. Apparently
prototype module CSR {
  use IO; //Need for file ops
  use IO.FormattedIO; //has the new replacement for stringify
  use CTypes; //Need for handle's void pointer
  use Time;
  //Datatypes to support file read
  enum CSR_header_flags {
  // C++ on linux seems to initialize the bits from LSB to MSB
    isWeighted = 1 << 0,
    isZeroIndexed = 1 << 1,
    isDirected = 1 << 2,
    hasReverseEdges = 1 << 3,
    isVertexT64 = 1 << 4,
    isEdgeT64 = 1 << 5,
    isWeightT64 = 1 << 6,
  };

  private param CSR_BINARY_FORMAT_VERSION : int(64) = 2;
  record CSR_file_header {
    var binaryFormatVersion : int(64) = CSR_BINARY_FORMAT_VERSION;
    var numVerts : int(64) = 0;
    var numEdges : int(64) = 0;
    //Because of how Chapel casts to enums we can't store "all false (0)" or ORed values in an enum, so the flags field has to be treated as int(64)
    var flags : int(64) = 0;
    proc init() { }
    proc init=(rhs : CSR_base) {
      this.numVerts = rhs.numVerts;
      this.numEdges = rhs.numEdges;
      //flags
      this.flags = 0; //Have to start with a non-compound initialization
      if (rhs.isWeighted) { this.flags |= (CSR_header_flags.isWeighted : int(64)); }
      if (rhs.isZeroIndexed) { this.flags |= (CSR_header_flags.isZeroIndexed : int(64)); }
      if (rhs.isDirected) { this.flags |= (CSR_header_flags.isDirected : int(64)); }
      if (rhs.hasReverseEdges) { this.flags |= (CSR_header_flags.hasReverseEdges : int(64)); }
      if (rhs.isVertexT64) { this.flags |= (CSR_header_flags.isVertexT64 : int(64)); }
      if (rhs.isEdgeT64) { this.flags |= (CSR_header_flags.isEdgeT64 : int(64)); }
      if (rhs.isWeightT64) { this.flags |= (CSR_header_flags.isWeightT64 : int(64)); }
    }
    operator =(ref lhs: CSR_file_header, rhs : CSR_base) {
      lhs.numVerts = rhs.numVerts;
      lhs.numEdges = rhs.numEdges;
      //flags
      lhs.flags = 0; //Have to start with a non-compound initialization
      if (rhs.isWeighted) { lhs.flags |= (CSR_header_flags.isWeighted : int(64)); }
      if (rhs.isZeroIndexed) { lhs.flags |= (CSR_header_flags.isZeroIndexed : int(64)); }
      if (rhs.isDirected) { lhs.flags |= (CSR_header_flags.isDirected : int(64)); }
      if (rhs.hasReverseEdges) { lhs.flags |= (CSR_header_flags.hasReverseEdges : int(64)); }
      if (rhs.isVertexT64) { lhs.flags |= (CSR_header_flags.isVertexT64 : int(64)); }
      if (rhs.isEdgeT64) { lhs.flags |= (CSR_header_flags.isEdgeT64 : int(64)); }
      if (rhs.isWeightT64) { lhs.flags |= (CSR_header_flags.isWeightT64 : int(64)); }
    }
    operator :(from : CSR_base, type to : this.type) {
      var tmp : to = from;
      return tmp;
    }
  }

  // New hierarchical concrete base that only holds descriptor vars
  class CSR_base : readDeserializable, writeSerializable {
    var numEdges : int(64) = 0;
    var numVerts : int(64) = 0;
    var isWeighted : bool = false;
    var isZeroIndexed : bool = false;
    var isDirected : bool = false;
    var hasReverseEdges : bool = false;
    var isVertexT64 : bool = false;
    var isEdgeT64 : bool = false;
    var isWeightT64 : bool = false;
    var pathToFile = "";

    operator :(from : CSR_file_header, type to : this.type) {
      assert(from.binaryFormatVersion == CSR_BINARY_FORMAT_VERSION, "Assigning incompatible binary version ", from.binaryFormatVersion, " but expected ", CSR_BINARY_FORMAT_VERSION);
      var tmp = new to(
        numEdges = from.numEdges,
        numVerts = from.numVerts,
        isWeighted = if ((from.flags & (CSR_header_flags.isWeighted : int(64))) != 0) then true else false,
        isZeroIndexed = if ((from.flags & (CSR_header_flags.isZeroIndexed : int(64))) != 0) then true else false,
        isDirected = if ((from.flags & (CSR_header_flags.isDirected : int(64))) != 0) then true else false,
        hasReverseEdges = if ((from.flags & (CSR_header_flags.hasReverseEdges : int(64))) != 0) then true else false,
        isVertexT64 = if ((from.flags & (CSR_header_flags.isVertexT64 : int(64))) != 0) then true else false,
        isEdgeT64 = if ((from.flags & (CSR_header_flags.isEdgeT64 : int(64))) != 0) then true else false,
        isWeightT64 = if ((from.flags & (CSR_header_flags.isWeightT64 : int(64))) != 0) then true else false
       );
      return tmp;
    }
    override proc serialize(writer: fileWriter(?), ref serializer: ?st) throws {
      if (st == binarySerializer) {
        //Construct a header from my descriptor and write it
        writer.write(this : CSR_file_header);
      } else {
        var ret = "" : string;
        //concrete type and pointer and opening brace
        ret += "%?, %?".format(this.type:string, c_ptrToConst(this) : c_ptrConst(void)) + ": {";
        //Sizes
        ret +=  "numEdges = %?, numVerts = %?".format(numEdges, numVerts);
        //Flags
        ret +=  "isWeighted = %?, isVertexT64 = %?, isEdgeT64 = %?, isWeightT64 = %?, isZeroIndexed = %?, isDirected = %?, hasReverseEdges = %?, pathToFile = %?".format(isWeighted, isVertexT64, isEdgeT64, isWeightT64, isZeroIndexed, isDirected, hasReverseEdges, pathToFile);
        ret += "}";
        writer.write(ret);
      }
    }
    //We can't mutate the actual type of the this instance to a CSR_arrays, so this will only ever assign header values. The client will have to use a bare base with MakeCSR/ReadCSRArrays itself
    override proc deserialize(reader: fileReader(?), ref deserializer: ?dt) throws {
      if (dt == binaryDeserializer) {
        //Read the fixed-size header
        var header : CSR_file_header;
        reader.read(header);
        //Convert the header to a CSR_base using overloaded cast
        var from = header : CSR_base;
        //Elementwise assign since we aren't allowed to overload class assignment, nor directly write to this
        this.numEdges = from.numEdges;
        this.numVerts = from.numVerts;
        this.isWeighted = from.isWeighted;
        this.isZeroIndexed = from.isZeroIndexed;
        this.isDirected = from.isDirected;
        this.hasReverseEdges = from.hasReverseEdges;
        this.isVertexT64 = from.isVertexT64;
        this.isEdgeT64 = from.isEdgeT64;
        this.isWeightT64 = from.isWeightT64;
       
      } else {
        assert(false, "CSR_base text read not supported!");
      }
    }

    //TODO: We need this to work on the array sizes, not the numVerts/numEdges, so that you can partition a partition
    proc computeEqualVertexPartition(in numParts : int(64), in partID : int(64), param boundWidth : int, out partStart : int(boundWidth), out partEnd : int(boundWidth)) {
      //Distribute the remainder to the first remainder partitions
      var rem = numVerts % numParts;
      var size = numVerts / numParts;
      partStart = (partID*size + (if (partID < rem) then partID else rem)) : partStart.type;
      partEnd = ((partID+1)*size + (if (partID < rem) then (partID+1) else rem)) : partEnd.type;
    }
    proc getEqualPartition(in numParts : int(64), in partID : int(64)) : unmanaged CSR_base {
      return if (isVertexT64) then this.getEqualPartition(numParts, partID, true) else this.getEqualPartition(numParts, partID, false);
    }
    proc getEqualPartition(in numParts : int(64), in partID : int(64), param isVertexT64 : bool) : unmanaged CSR_base {
      return if (isEdgeT64) then this.getEqualPartition(numParts, partID, isVertexT64, true) else this.getEqualPartition(numParts, partID, isVertexT64, false);
    }
    proc getEqualPartition(in numParts : int(64), in partID : int(64), param isVertexT64 : bool, param isEdgeT64 : bool) : unmanaged CSR_base {
      return if (isWeightT64) then this.getEqualPartition(numParts, partID, isVertexT64, isEdgeT64, true) else this.getEqualPartition(numParts, partID, isVertexT64, isEdgeT64, false);
    }
    proc getEqualPartition(in numParts : int(64), in partID : int(64), param isVertexT64 : bool, param isEdgeT64 : bool, param isWeightT64 : bool) : unmanaged CSR_base {
      return getEqualPartition(numParts, partID, unmanaged CSR_array_partition(iWidth = if (isVertexT64) then 64 else 32, oWidth = if (isEdgeT64) then 64 else 32, wWidth = if (isWeightT64) then 64 else 32));
    }
    //Introduce a function that returns a fully-typed partition to ease type resolution in GPUCommon
    proc getEqualPartition(in numParts : int(64), in partID : int(64), type partType : unmanaged CSR_array_partition(?)) : partType {
      var partStart : int(partType.oWidth);
      var partEnd : int(partType.oWidth);
      computeEqualVertexPartition(numParts, partID, partType.oWidth, partStart, partEnd);
      return new partType(
        numEdges = this.numEdges,
        numVerts = this.numVerts,
        isWeighted = this.isWeighted,
        isZeroIndexed = this.isZeroIndexed,
        isDirected = this.isDirected,
        hasReverseEdges = this.hasReverseEdges,
        isVertexT64 = this.isVertexT64,
        isEdgeT64 = this.isEdgeT64,
        isWeightT64 = this.isWeightT64,
        pathToFile = this.pathToFile,
        numParts = numParts,
        partID = partID,
        partStart = partStart,
        partEnd = partEnd
      );
    }

    proc cloneForOutput() : CSR_base {
      return new unmanaged CSR_base(
        numEdges = this.numEdges,
        numVerts = this.numVerts,
        isWeighted = true,
        isZeroIndexed = this.isZeroIndexed,
        isDirected = this.isDirected,
        hasReverseEdges = this.hasReverseEdges,
        isVertexT64 = this.isVertexT64,
        isEdgeT64 = this.isEdgeT64,
        isWeightT64 = this.isWeightT64,
        pathToFile = this.pathToFile
      );
    }
  }

  // New parameterized generic subclass that only holds graph arrays
  class CSR_arrays : CSR_base, readDeserializable, writeSerializable {
    //All arrays start with degenerate domains, and are modified at initialization
    param iWidth = 32; //either 32 or 64
    var idxDom : domain(1) = {0..0};
    var indices : [idxDom] int(iWidth);
    param oWidth = 32; //either 32 or 64
    var offDom : domain(1) = {0..0};
    var offsets : [offDom] int(oWidth);
    param wWidth = 32; //either 32 or 64
    var weightDom : domain(1) = {0..0};
    var weights : [weightDom] real(wWidth);
    var arraysAreLoaded = false;

    override proc serialize(writer: fileWriter(?), ref serializer: ?st) throws {
      if (st == binarySerializer) {
	//Don't write header, it should already be done and can cause a parallel write conflict
        //Print offsets, then indices, then weights
        writer.write(offsets);
        writer.write(indices);
        if (isWeighted) { writer.write(weights); }
      } else {
        var ret = "" : string;
        super.serialize(writer, serializer);
        ret += " -> ";
        ret += "%?, %?".format(this.type:string, c_ptrToConst(this) : c_ptrConst(void)) + ": {";
        //Emulate the default class writeThis, but with truncated array prints, and a pointer
        //Domains
        ret += "arraysAreLoaded = %?, idxDom = %?, offDom = %?, weightDom = %?".format(arraysAreLoaded, idxDom, offDom, weightDom);
        //Truncated arrays
        ret += "indices = [%? ...], offsets = [%? ...], weights = [%? ...]".format(indices[0..10], offsets[0..10], weights[0..10]);
        //Closing brace
        ret += "}";
        writer.write(ret);
      }
    }
    override proc deserialize(reader: fileReader(?), ref deserializer: ?dt) throws {
      if (dt == binaryDeserializer) {
        //Assume we are at zero offset to re-read the header
        //Read the header and convert it to descriptor
        var header : CSR_file_header;
        reader.read(header);
        //Convert the header to a base using operator overload
        var base = header : CSR_base;
        //Assert that all the fields match
	assert((this.isWeighted == base.isWeighted &&
                this.isZeroIndexed == base.isZeroIndexed &&
                this.isDirected == base.isDirected &&
                this.hasReverseEdges == base.hasReverseEdges &&
                this.isVertexT64 == base.isVertexT64 &&
                this.isEdgeT64 == base.isEdgeT64 &&
                this.isWeightT64 == base.isWeightT64 &&
                this.numEdges == base.numEdges &&
                this.numVerts == base.numVerts),
                "Error reading ", this.type : string, " from incompatible binary representation ", "%?".format(base));
        //Read arrays in order
        reader.read(this.offsets);
        reader.read(this.indices);
        if (isWeighted) { reader.read(this.weights); }
        arraysAreLoaded = true;
      } else {
        assert(false, "CSR text read not supported!");
      }
    }

    override proc getEqualPartition(in numParts : int(64), in partID : int(64)) : unmanaged CSR_base {
      var retBase = super.getEqualPartition(numParts, partID);
      if (!this.arraysAreLoaded) { return retBase; };
      var retPart = retBase : unmanaged CSR_array_partition(iWidth = this.iWidth, oWidth = this.oWidth, wWidth = this.wWidth);
      var size : int(64) = retPart.partEnd-retPart.partStart;
      retPart.offDom={0..size};
      //Just place, don't remap. GPU can compute remaps from partition start values
      retPart.offsets = this.offsets[retPart.partStart..retPart.partEnd];
      retPart.partStartIndices = retPart.offsets[0] : int(iWidth);
      retPart.partEndIndices = retPart.offsets[size] : int(iWidth);
      retPart.idxDom={0..<(retPart.partEndIndices-retPart.partStartIndices):int(64)};
      retPart.indices = this.indices[retPart.partStartIndices..<retPart.partEndIndices];
      //weights needs to be read in the same chunk as indices
      if (this.isWeighted) {
        retPart.weightDom={0..<(retPart.offsets[size]-retPart.offsets[0]):int(64)};
        retPart.weights=this.weights[retPart.partStartIndices..<retPart.partEndIndices];
      }
      return retPart;
    }

    override proc cloneForOutput() : CSR_base {
      return new unmanaged CSR_arrays (
        numEdges = this.numEdges,
        numVerts = this.numVerts,
        isWeighted = true,
        isZeroIndexed = this.isZeroIndexed,
        isDirected = this.isDirected,
        hasReverseEdges = this.hasReverseEdges,
        isVertexT64 = this.isVertexT64,
        isEdgeT64 = this.isEdgeT64,
        isWeightT64 = this.isWeightT64,
        pathToFile = this.pathToFile,
        iWidth = this.iWidth,
        oWidth = this.oWidth,
        wWidth = this.wWidth,
        arraysAreLoaded = this.arraysAreLoaded,
        offDom = {this.offDom.lowBound..this.offDom.highBound},
        idxDom = {this.idxDom.lowBound..this.idxDom.highBound},
        weightDom = {this.idxDom.lowBound..this.idxDom.highBound}
      );
    }
  }

  class CSR_array_partition : CSR_arrays, readDeserializable, writeSerializable {
    var numParts : int(64) = 1;
    var partID : int(64) = 0;
    var partStart : int(oWidth) = 0; //inclusive start
    var partEnd : int(oWidth) = numVerts; //exclusive end
    var partStartIndices : int(iWidth) = 0 : int(iWidth); //inclusive start
    var partEndIndices : int(iWidth) = numEdges : int(iWidth); //exclusive end

    override proc cloneForOutput() : CSR_base {
      //`this` is technically borrowed, so we have to write out the desired unmanaged type
      return this.cloneForOutput(unmanaged CSR_array_partition(iWidth = this.iWidth, oWidth = this.oWidth, wWidth = this.wWidth));
    }
    //let GPUCommon, which has full type info, skip the CSR_base wrapping
    proc cloneForOutput(type partType : unmanaged CSR_array_partition(?)) : partType {
      return new partType (
        numEdges = this.numEdges,
        numVerts = this.numVerts,
        isWeighted = true,
        isZeroIndexed = this.isZeroIndexed,
        isDirected = this.isDirected,
        hasReverseEdges = this.hasReverseEdges,
        isVertexT64 = this.isVertexT64,
        isEdgeT64 = this.isEdgeT64,
        isWeightT64 = this.isWeightT64,
        pathToFile = this.pathToFile,
        arraysAreLoaded = this.arraysAreLoaded,
        numParts = this.numParts,
        partID = this.partID,
        partStart = this.partStart,
        partEnd = this.partEnd,
        partStartIndices = this.partStartIndices,
        partEndIndices = this.partEndIndices,
        offDom = {this.offDom.lowBound..this.offDom.highBound},
        offsets = this.offsets,
        idxDom = {this.idxDom.lowBound..this.idxDom.highBound},
        indices = this.indices,
        weightDom = {this.idxDom.lowBound..this.idxDom.highBound}
      );
    }
    override proc serialize(writer: fileWriter(?), ref serializer: ?st) throws {
      if (st == binarySerializer) {
	//Don't write header, it should already be done and can cause a parallel write conflict
        //the current size of the CSR_base is 32-bytes
        var oseek_time, owrite_time, iseek_time, iwrite_time, wseek_time, wwrite_time : stopwatch;
        var sizeOfBase = 32;
        var startOfOffsets = sizeOfBase;
        var startOfIndices = startOfOffsets + (numVerts+1)*(numBytes(offsets.eltType));
        var startOfWeights = startOfIndices + (numEdges)*(numBytes(indices.eltType));
        //With the pending rework to tile-row distribution, a partition write will always be expected to contribute it's portion of the offset and indices arrays
        var oSize : int(64) = partEnd-partStart+(if (partID == numParts-1) then 1 else 0); //Don't overlap, last partition writes the extra elemen
        var iwSize : int(64) = partEndIndices-partStartIndices;
        //try! {
          oseek_time.clear();
          oseek_time.start();
          writer.seek((startOfOffsets+(partStart*numBytes(offsets.eltType)))..#(oSize*numBytes(offsets.eltType)));
          oseek_time.stop();
          writeln("Offsets_WSeek Elapsed (s): ", oseek_time.elapsed());
          owrite_time.clear();
          owrite_time.start();
          writer.write(offsets[0..#oSize]);
          owrite_time.stop();
          writeln("Offsets_Write Elapsed (s): ", owrite_time.elapsed());
          iseek_time.clear();
          iseek_time.start();
          writer.seek((startOfIndices+(partStartIndices*numBytes(indices.eltType)))..#(iwSize*numBytes(indices.eltType)));
          iseek_time.stop();
          writeln("Indices_WSeek Elapsed (s): ", iseek_time.elapsed());
          iwrite_time.clear();
          iwrite_time.start();
          writer.write(indices);
          iwrite_time.stop();
          writeln("Indices_Write Elapsed (s): ", iwrite_time.elapsed());
          if (isWeighted) {
            wseek_time.clear();
            wseek_time.start();
            writer.seek((startOfWeights+(partStartIndices*numBytes(weights.eltType)))..#(iwSize*numBytes(weights.eltType)));
            wseek_time.stop();
            writeln("Weights_WSeek Elapsed (s): ", wseek_time.elapsed());
            wwrite_time.clear();
            wwrite_time.start();
            writer.write(weights);
            wwrite_time.stop();
            writeln("Weights_Write Elapsed (s): ", wwrite_time.elapsed());
          }
        //}
      } else {
        var ret = "" : string;
        super.serialize(writer, serializer);
        ret += " -> ";
        ret += "%?, %?".format(this.type:string, c_ptrToConst(this) : c_ptrConst(void)) + ": {";
        //Emulate the default class writeThis, but with truncated array prints, and a pointer
        //Domains
        ret += "numParts = %?, partID = %?, partStart = %?, partEnd = %?, partStartIndices = %?, partEndIndices = %?".format(numParts, partID, partStart, partEnd, partStartIndices, partEndIndices);
        //Closing brace
        ret += "}";
        writer.write(ret);
      }
    }
    override proc deserialize(reader: fileReader(?), ref deserializer: ?dt) throws {
      if (dt == binaryDeserializer) {
        //Assume we are at zero offset to re-read the header
        //Read the header and convert it to descriptor
        var header : CSR_file_header;
        reader.read(header);
        var oseek_time, oread_time, iseek_time, iread_time, wseek_time, wread_time : stopwatch;
        //Convert the header to a base using operator overload
        var base = header : CSR_base;
        //Assert that all the fields match
	assert((this.isWeighted == base.isWeighted &&
                this.isZeroIndexed == base.isZeroIndexed &&
                this.isDirected == base.isDirected &&
                this.hasReverseEdges == base.hasReverseEdges &&
                this.isVertexT64 == base.isVertexT64 &&
                this.isEdgeT64 == base.isEdgeT64 &&
                this.isWeightT64 == base.isWeightT64 &&
                this.numEdges == base.numEdges &&
                this.numVerts == base.numVerts),
                "Error reading ", this.type : string, " from incompatible binary representation ", "%?".format(base));
        //the current size of the CSR_base is 32-bytes
        var sizeOfBase = 32;
        var startOfOffsets = sizeOfBase;
        var startOfIndices = startOfOffsets + (numVerts+1)*(numBytes(offsets.eltType));
        var startOfWeights = startOfIndices + (numEdges)*(numBytes(indices.eltType));
        //initialize size of offsets
        offDom = {0..((partEnd-partStart): int(64))};
        oseek_time.clear();
        oseek_time.start();
        reader.seek((startOfOffsets+(numBytes(offsets.eltType)*partStart))..#((partEnd-partStart+1)*numBytes(offsets.eltType)));
        oseek_time.stop();
        writeln("Offsets_RSeek Elapsed (s): ", oseek_time.elapsed());
        oread_time.clear();
        oread_time.start();
        reader.read(offsets[0..#(partEnd-partStart+1)]);
        oread_time.stop();
        writeln("Offsets_Read Elapsed (s): ", oread_time.elapsed());
        partStartIndices = offsets[0] : int(iWidth);
        partEndIndices = offsets[(partEnd-partStart)] : int(iWidth);
        var idxSize = partEndIndices-partStartIndices;
        //initialize size of indices
        idxDom={0..<(idxSize : int(64))};
        iseek_time.clear();
        iseek_time.start();
        reader.seek((startOfIndices+(numBytes(indices.eltType)*partStartIndices))..#(idxSize*numBytes(indices.eltType)));
        iseek_time.stop();
        writeln("Indices_RSeek Elapsed (s): ", iseek_time.elapsed());
        iread_time.clear();
        iread_time.start();
        reader.read(indices);
        iread_time.stop();
        writeln("Indices_Read Elapsed (s): ", iread_time.elapsed());
        if (isWeighted) {
          weightDom={0..<(idxSize : int(64))};
          wseek_time.clear();
          wseek_time.start();
          reader.seek((startOfWeights+(numBytes(weights.eltType)*partStartIndices))..#(idxSize*numBytes(weights.eltType)));
          wseek_time.stop();
          writeln("Weights_RSeek Elapsed (s): ", wseek_time.elapsed());
          wread_time.clear();
          wread_time.start();
          reader.read(weights);
          wread_time.stop();
          writeln("Weights_Read Elapsed (s): ", wread_time.elapsed());
        }
        arraysAreLoaded = true;
      } else {
        assert(false, "CSR text read not supported!");
      }
    }
  }


proc NewCSRArrays(type CSR_type : CSR_arrays(?), in base : CSR_base): CSR_base {
  assert(( CSR_type.iWidth == (if base.isVertexT64 then 64 else 32) &&
           CSR_type.oWidth == (if base.isEdgeT64 then 64 else 32) &&
           CSR_type.wWidth == (if base.isWeightT64 then 64 else 32)
         ),
        "Cannot create new CSR_arrays, type mismatched with CSR_base!\nType: ", CSR_type : string, "\nCSR_base: ", "%?".format(base));
  var retCSR = new unmanaged CSR_type(
    numEdges = base.numEdges,
    numVerts = base.numVerts,
    isWeighted = base.isWeighted,
    isZeroIndexed = base.isZeroIndexed,
    isDirected = base.isDirected,
    hasReverseEdges = base.hasReverseEdges,
    isVertexT64 = base.isVertexT64,
    isEdgeT64 = base.isEdgeT64,
    isWeightT64 = base.isWeightT64,
    pathToFile = base.pathToFile,
    idxDom = {0..<base.numEdges},
    offDom = {0..base.numVerts},
    weightDom = {0..<(if base.isWeighted then base.numEdges else 0)}
  );
  return retCSR;
}

//This is what I'd like to be able to say
/*proc MakeCSR(in base : CSR_base) : CSR_base {
  return NewCSRArrays(CSR_arrays(iWidth=(if base.isVertexT64 then 64 else 32), oWidth=(if base.isEdgeT64 then 64 else 32), wWidth=(if base.isWeightT64 then 64 else 32)), base);
}*/
//This is how I currently have to say it
//This ladder lets us take the runtime booleans and translate them into a call
// to the right compile-time instantiation of the CSR type
private proc MakeCSR(in base : CSR_base, param iWidth : int, param oWidth : int) : CSR_base {
  return (if base.isWeightT64 then NewCSRArrays(CSR_arrays(iWidth, oWidth, 64), base) else NewCSRArrays(CSR_arrays(iWidth, oWidth, 32), base));
}
private proc MakeCSR(in base : CSR_base, param iWidth : int) : CSR_base {
  return (if base.isEdgeT64 then MakeCSR(base, iWidth, 64) else MakeCSR(base, iWidth, 32));
}
proc MakeCSR(in base : CSR_base) : CSR_base {
  return (if base.isVertexT64 then MakeCSR(base, 64) else MakeCSR(base, 32));
}

private proc ReadCSRArrays(in base : CSR_base, in channel, param isVertexT64 : bool, param isEdgeT64 : bool, param isWeightT64 : bool) {
  var retArrays = (base : CSR_arrays(if isVertexT64 then 64 else 32, if isEdgeT64 then 64 else 32, if isWeightT64 then 64 else 32));
  channel.read(retArrays);
}
private proc ReadCSRArrays(in base : CSR_base, in channel, param isVertexT64 : bool, param isEdgeT64 : bool) {
  if (base.isWeightT64) {
    ReadCSRArrays(base, channel, isVertexT64, isEdgeT64, true);
  } else {
    ReadCSRArrays(base, channel, isVertexT64, isEdgeT64, false);
  }
}
private proc ReadCSRArrays(in base : CSR_base, in channel, param isVertexT64 : bool) {
  if (base.isEdgeT64) {
    ReadCSRArrays(base, channel, isVertexT64, true);
  } else {
    ReadCSRArrays(base, channel, isVertexT64, false);
  }
}
proc ReadCSRArrays(in base : CSR_base, in channel) {
  if (base.isVertexT64) {
    ReadCSRArrays(base, channel, true);
  } else {
    ReadCSRArrays(base, channel, false);
  }
}

proc readCSRFileToBase(in inFile : string) : CSR_base {
    ///File operations (which they are reworking as of 1.29.0)
    //FIXME: Add error handling
    //Open
    var readFile = IO.open(inFile, IO.ioMode.r);
    //Create a read channel
    var readChannel = readFile.reader(deserializer=new binaryDeserializer(endian = ioendian.native, _structured=false), locking = false, hints = IO.ioHintSet.sequential);
    //Read the descriptor CSR_base
    var desc = new unmanaged CSR_base();
    readChannel.read(desc);
    desc.pathToFile=inFile;
    return desc;
}
proc readCSRFileToArrays(in inFile : string) : CSR_base {
    ///File operations (which they are reworking as of 1.29.0)
    //FIXME: Add error handling
    //Open
    var readFile = IO.open(inFile, IO.ioMode.r);
    //Create a read channel
    var readChannel = readFile.reader(deserializer=new binaryDeserializer(endian = ioendian.native, _structured=false), locking = false, hints = IO.ioHintSet.sequential);
    //Read the descriptor CSR_base
    var desc = new unmanaged CSR_base();
    readChannel.read(desc);
    desc.pathToFile=inFile;
    //Make the actual CSR_arrays based on the descriptor base
    var retArrays = MakeCSR(desc);
    //Rewind the file cursor to zero offset, with unbounded range
    readChannel.seek(0..);
    //Invoke the param-spec ladder to read the actual CSR member
    ReadCSRArrays(retArrays, readChannel);
    return retArrays;
}

proc writeCSRFile(in outFile : string, in base : CSR_base) {
  //Open the file
  var writeFile = IO.open(outFile, IO.ioMode.cw);
  //Create a write channel
  var writeChannel = writeFile.writer(serializer=new binarySerializer(endian = ioendian.native, _structured=false), locking = false, hints = IO.ioHintSet.sequential);
  //Write the data arrays
  writeChannel.write(base);
  //TODO anything to gracefully close the channel/file?
}
}
