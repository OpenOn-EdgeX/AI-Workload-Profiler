// Multi-event COZ test: a producer->consumer pipeline chained by CUDA events
// across two streams.
//   s_prod: produce_kernel(i) ; cudaEventRecord(ev[i])
//   s_cons: cudaStreamWaitEvent(ev[i]) ; consume_kernel(i)
// Both stages are pipelined: steady-state period = max(produce, consume), so
//   speed up produce  -> big program speedup (produce is the longer stage)
//   speed up consume  -> ~0 (hidden by the pipeline)
// Usage: eventpipe_coz [iters] [produce_loop] [consume_loop]
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#include "../include/gpuperf.h"

#define DIM (1 << 21)
#define EVPOOL 16

__global__ void produce_kernel(const float* q, const float* k, float* out, int n,
                               int loops) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float acc = 0.f;
    for (int j = 0; j < loops; j++) acc += q[i] * k[(i + j) % n];
    out[i] = acc;
  }
}

__global__ void consume_kernel(const float* in, float* out, int n, int loops) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float acc = in[i];
    for (int j = 0; j < loops; j++) acc = acc * 1.000001f + in[(i + j) % n];
    out[i] = acc;
  }
}

int main(int argc, char** argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 60000;
  int ploop = argc > 2 ? atoi(argv[2]) : 96;
  int cloop = argc > 3 ? atoi(argv[3]) : 48;
  cudaStream_t s_prod, s_cons;
  cudaStreamCreate(&s_prod);
  cudaStreamCreate(&s_cons);
  cudaEvent_t ev[EVPOOL];
  for (int i = 0; i < EVPOOL; i++)
    cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming);
  float *q, *k, *mid, *out;
  cudaMalloc(&q, DIM * sizeof(float));
  cudaMalloc(&k, DIM * sizeof(float));
  cudaMalloc(&mid, DIM * sizeof(float));
  cudaMalloc(&out, DIM * sizeof(float));
  cudaMemset(q, 1, DIM * sizeof(float));
  cudaMemset(k, 2, DIM * sizeof(float));

  for (int it = 0; it < iters; it++) {
    cudaEvent_t e = ev[it % EVPOOL];
    produce_kernel<<<(DIM + 255) / 256, 256, 0, s_prod>>>(q, k, mid, DIM, ploop);
    cudaEventRecord(e, s_prod);
    cudaStreamWaitEvent(s_cons, e, 0);
    consume_kernel<<<(DIM + 255) / 256, 256, 0, s_cons>>>(mid, out, DIM, cloop);
    if (it % 8 == 7) cudaStreamSynchronize(s_cons);
    GPUPERF_PROGRESS("iter");
  }
  cudaDeviceSynchronize();
  printf("eventpipe_coz done: %d iters (ploop %d cloop %d)\n", iters, ploop, cloop);
  return 0;
}
