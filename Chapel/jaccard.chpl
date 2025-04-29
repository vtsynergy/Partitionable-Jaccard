prototype module Jaccard {
  use IO;
  use CSR;
  use GPUCommon;
  use Time;

  //TODO Map the "ENABLE" and "DISABLE" preprocessor behavior from C++ to `config param`

  //Need to expose device selection to the command line

  //Need to write a separate bridge module to the SYCL implementations (far later)

  config var inFile = "" : string;
  config var outFile  = "" : string;
  config const devNum = 0 : int;
  config const useWeighted = false : bool;

  proc main() {
    var user_main_time : stopwatch;
    user_main_time.clear();
    user_main_time.start();
    //Make sure we have some data to process and somewhere to put it
    assert(inFile != "", "Must provide input file with '--inFile=<pathToFile>'");
    assert(outFile != "", "Must provide output file with '--outFile=<pathToFile>'");

    //Read the input file's header, but don't read or initialize space for the arrays
    var inBase = readCSRFileToBase(inFile);
    //Create an empty output CSR_arrays of the same type as the input, the kernel pipelines will populate it, but always need weights on outputs, that's where we store JS values
    //var outBase = MakeCSR(inBase.cloneForOutput());
    var outBase = ((inBase : CSR_file_header) : CSR_base).cloneForOutput();
    outBase.pathToFile = outFile;
    var writeFile = IO.open(outBase.pathToFile, IO.ioMode.cw);
    //Create a write channel
    var writeChannel = writeFile.writer(serializer=new binarySerializer(endian = ioendian.native, _structured=false), locking = false, hints = IO.ioHintSet.sequential);
    writeChannel.write(outBase); // Write the header information, the rest will be populated by tile-row tasks
    writeChannel.flush();
    writeChannel.close();
    writeFile.fsync();
    writeFile.close();
    //Hand the basic array information over to the GPU tile/task generator and dispatcher
            //GPUCommon.jaccard(rowInCSR, colInCSR, rowOutCSR);
    GPUCommon.jaccard(inBase, outBase);
    user_main_time.stop();
    writeln("User_Main Elapsed (s): ", user_main_time.elapsed());
  }
}
