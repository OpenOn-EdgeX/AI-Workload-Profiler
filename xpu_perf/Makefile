CUDA ?= /usr/local/cuda
CXX  ?= g++

all: lib/libgpuperf.so test/vecadd test/pipeline test/pipeline_coz

lib/libgpuperf.so: src/gpuperf_preload.cpp src/gpuperf_coz.cpp
	@mkdir -p lib
	$(CXX) -O2 -g -fPIC -shared -std=c++17 -Wall -I$(CUDA)/include $^ -o $@ \
	    -L$(CUDA)/lib64 -L$(CUDA)/lib64/stubs -lcupti -lcuda -ldl -lpthread \
	    -Wl,-rpath,$(CUDA)/lib64

# host code at -O0 so the CPU callchain stays intact in the demo
test/vecadd: test/vecadd.cu
	$(CUDA)/bin/nvcc -O2 -g -lineinfo -Xcompiler -O0,-g,-fno-optimize-sibling-calls $< -o $@

test/pipeline: test/pipeline.cu
	$(CUDA)/bin/nvcc -O2 -g -lineinfo -Xcompiler -O0,-g,-fno-optimize-sibling-calls $< -o $@

test/pipeline_coz: test/pipeline_coz.cu include/gpuperf.h
	$(CUDA)/bin/nvcc -O2 -g -lineinfo -Xcompiler -O0,-g,-fno-optimize-sibling-calls $< -o $@

clean:
	rm -rf lib test/vecadd test/pipeline test/pipeline_coz

.PHONY: all clean
