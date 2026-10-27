CUDA ?= /usr/local/cuda
CXX  ?= g++

DEMOS := test/vecadd test/pipeline test/pipeline_coz \
         test/fa_transformer test/pm_workload test/pc_workload

all: bin/xpuperf lib/libxpuperf.so $(DEMOS)

# The analyzer. One executable, no interpreter on the analysis path; the only
# runtime dependencies are ncursesw (for `tui`) and, when present, addr2line /
# perf / py-spy, each of which only disables the feature that needs it.
ANALYZER_SRC := src/xpuperf_analyze.cpp
ANALYZER_DEPS := src/json.hpp src/xpuperf_cmds.inc src/xpuperf_more.inc \
                 src/xpuperf_record.inc src/xpuperf_npu.inc src/xpuperf_grid.inc src/xpuperf_export.inc \
                 src/xpuperf_view.inc src/xpuperf_tui.inc src/view_html.inc

bin/xpuperf: $(ANALYZER_SRC) $(ANALYZER_DEPS)
	@mkdir -p bin
	$(CXX) -O2 -g -std=c++17 -Wall -Isrc $(ANALYZER_SRC) -o $@ -lncursesw -lpthread

lib/libxpuperf.so: src/xpuperf_preload.cpp src/xpuperf_coz.cpp
	@mkdir -p lib
	$(CXX) -O2 -g -fPIC -shared -std=c++17 -Wall -I$(CUDA)/include $^ -o $@ \
	    -L$(CUDA)/lib64 -L$(CUDA)/lib64/stubs -lcupti -lcuda -ldl -lpthread \
	    -Wl,-rpath,$(CUDA)/lib64

# host code at -O0 so the CPU callchain stays intact in the demo
test/vecadd: test/vecadd.cu
	$(CUDA)/bin/nvcc -O2 -g -lineinfo -Xcompiler -O0,-g,-fno-optimize-sibling-calls $< -o $@

test/pipeline: test/pipeline.cu
	$(CUDA)/bin/nvcc -O2 -g -lineinfo -Xcompiler -O0,-g,-fno-optimize-sibling-calls $< -o $@

test/pipeline_coz: test/pipeline_coz.cu include/xpuperf.h
	$(CUDA)/bin/nvcc -O2 -g -lineinfo -Xcompiler -O0,-g,-fno-optimize-sibling-calls $< -o $@

# The three sampling demos: no -O on the nvcc line. nvcc's -O is a *host* flag
# appended after -Xcompiler, so "nvcc -O2 ... -Xcompiler -O0" builds the host at
# -O2, inlines the launch path and drops frame pointers — the callchain then
# shows __libc_start_call_main calling the kernel stub directly. -arch matches
# the card so PC samples resolve against the embedded cubin instead of a JIT one.
ARCH ?= sm_120
HOSTFLAGS := -O0,-g,-fno-omit-frame-pointer,-fno-optimize-sibling-calls

test/fa_transformer: test/fa_transformer.cu include/xpuperf.h
	$(CUDA)/bin/nvcc -arch=$(ARCH) -g -lineinfo -Xcompiler $(HOSTFLAGS) $< -o $@

test/pm_workload test/pc_workload: test/%: test/%.cu include/xpuperf.h
	$(CUDA)/bin/nvcc -arch=$(ARCH) -g -lineinfo -Xcompiler $(HOSTFLAGS) \
	    -I$(CUDA)/include $< -o $@ \
	    -L$(CUDA)/lib64 -L$(CUDA)/lib64/stubs -lcupti -lcuda \
	    -Xlinker -rpath -Xlinker $(CUDA)/lib64

clean:
	rm -rf lib bin/xpuperf $(DEMOS)

.PHONY: all clean
