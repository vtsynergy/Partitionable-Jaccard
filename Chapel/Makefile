HOSTNAME=tinker
CFLAGS:=$(CFLAGS)
LDFLAGS:=$(LDFLAGS)
CC=clang
CXX=clang++

CHPL_CUDA_PATH=/apps/easybuild/software/tinkercliffs-rome_dgx-a100/CUDA/12.1.1/
ifeq ($(strip $(CHPL_BIN_PATH)),)
CHPL_BIN_PATH=../../tool-installs/chapel-latest-$(HOSTNAME)/bin
endif
CHPL:= CHPL_CUDA_PATH=$(CHPL_CUDA_PATH) $(CHPL_BIN_PATH)/chpl
CHPL_FLAGS := $(CHPL_FLAGS) $(CHPL_GPUAPI_MODULES) 

CHPL_FLAGS := $(CHPL_FLAGS) --gpu-arch=sm_80 --fast --report-gpu --gpu-ptxas-enforce-optimization
CHPL_FLAGS := $(CHPL_FLAGS) -swarnBinaryStructured=false #2.2 silence warnings
CHPL_FLAGS := $(CHPL_FLAGS) --savec codeGen
#CHPL_FLAGS := $(CHPL_FLAGS) --ccflags "-mtune=znver2 -march=znver2 -mavx2"

.PHONY: all
all: jaccard

jaccard: jaccard.chpl CSR.m EdgeCentric.m VertexCentric.m GPUCommon.m
	$(CHPL) jaccard.chpl -o jaccard $(CHPL_FLAGS)

CSR.m: CSR.chpl
	$(CHPL) CSR.chpl -o CSR.m $(CHPL_FLAGS)

EdgeCentric.m: EdgeCentric.chpl GPUCommon.m
	$(CHPL) EdgeCentric.chpl -o EdgeCentric.m $(CHPL_FLAGS)

VertexCentric.m: VertexCentric.chpl GPUCommon.m
	$(CHPL) VertexCentric.chpl -o VertexCentric.m $(CHPL_FLAGS)

GPUCommon.m: GPUCommon.chpl
	$(CHPL) GPUCommon.chpl -o GPUCommon.m $(CHPL_FLAGS)

.PHONY: clean
clean:
	rm *.m jaccard *_real
