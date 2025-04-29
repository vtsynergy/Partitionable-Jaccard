# /*
# * Copyright (c) 2021-2026, Virginia Tech.
# *
# * Licensed under the Apache License, Version 2.0 (the "License");
# * you may not use this file except in compliance with the License.
# * You may obtain a copy of the License at
# *
# *     http://www.apache.org/licenses/LICENSE-2.0
# *
# * Unless required by applicable law or agreed to in writing, software
# * distributed under the License is distributed on an "AS IS" BASIS,
# * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# * See the License for the specific language governing permissions and
# * limitations under the License.
# *

HOSTNAME=tinker-a100
ifeq ($(DEBUG), 1)
  OPTS=-g -DDEBUG -O0
  CUDA_C_FLAGS=-G
else ifeq ($(DEBUG), 2)
  OPTS=-g -DDEBUG -O0 -DDEBUG_2
  CUDA_C_FLAGS=-G
else ifeq ($(DEBUG), PROF)
  OPTS=-g -pg -O3
  CUDA_C_FLAGS=-G -Xcompiler -pg
  CUDA_LD_FLAGS=-G -Xcompiler -pg
else
  OPTS=-O3
endif
GCCVERSION := $(shell clang++ -dumpversion  | sed 's/\..*$$//g')
ifeq ($(shell test $(GCCVERSION) -gt 9; echo $$?),0)
STD_CFLAGS := --std=c++20
STD_LDFLAGS := --std=c++20 -lstdc++fs
else
STD_CFLAGS := --std=c++2a
STD_LDFLAGS := --std=c++2a -lstdc++fs
endif
#Override standard until CUDA supports it
CFLAGS := $(CFLAGS) --std=c++17 -DNO_CXX20
LDFLAGS := $(LDFLAGS) --std=c++17

CXX=mpicxx
CFLAGS := $(CFLAGS) -DDISABLE_DP_WEIGHT -DDISABLE_LIST -DDISABLE_DP_INDEX -DLINEAR_SEARCH
LDFLAGS := $(LDFLAGS) -lstdc++fs
#Set --default-stream per-thread ??
CUDA_C_FLAGS := $(CUDA_C_FLAGS) $(CFLAGS) -ccbin=$(CXX) -Xcompiler -fopenmp
CUDA_C_FLAGS := $(CUDA_C_FLAGS) --default-stream per-thread
CUDA_LD_FLAGS := $(CUDA_LD_FLAGS) $(LDFLAGS) -ccbin=$(CXX) -Xcompiler -fopenmp
#NVCC needs the -Xcompiler prepend, so set fopenmp for everything else here
A100_CFLAGS := -mtune=znver2 -march=znver2 -mavx2
CUDA_A100_CFLAGS := -Xcompiler -mtune=znver2 -Xcompiler -march=znver2 -Xcompiler -mavx2
CFLAGS := $(CFLAGS) $(A100_CFLAGS)
CUDA_C_FLAGS := $(CUDA_C_FLAGS) $(CUDA_A100_CFLAGS)
CFLAGS := $(CFLAGS) -fopenmp
LDFLAGS := $(LDFLAGS) -fopenmp
NVCC=nvcc

.PHONY: all
all: jaccardCUDA

jaccardCUDA: jaccardCUDA.o CSR.o main.o filetypes.o
	$(NVCC) -o jaccardCUDA jaccardCUDA.o CSR.o main.o filetypes.o $(CUDA_LD_FLAGS)

CSR.o: CSR.cpp CSR.hpp
	$(CXX) -o CSR.o -c CSR.cpp $(CFLAGS) $(OPTS)

filetypes.o: filetypes.cpp
	$(CXX) -o filetypes.o -c filetypes.cpp $(CFLAGS) $(OPTS)

jaccardCUDA.o: jaccard.cu
	$(NVCC) jaccard.cu -o jaccardCUDA.o --system-include ./ -c $(CUDA_C_FLAGS) $(OPTS)

main.o: main.cu CSR.hpp
	$(NVCC) -o main.o -c main.cu $(CUDA_C_FLAGS) $(OPTS)

.PHONY: clean
clean:
	rm jaccardCUDA *.o
