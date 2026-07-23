// Long-running variant of the 2-stream pipeline with a COZ progress point.
// Usage: pipeline_coz [iters]   (default 100000, ~10s on an L40S)
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#include "../include/gpuperf.h"

#define DIM (1 << 21)

__global__ void attention_kernel(const float* q, const float* k, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float acc = 0.f;
    for (int j = 0; j < 96; j++) acc += q[i] * k[(i + j) % n];
    out[i] = acc;
  }
}

__global__ void layernorm_kernel(float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = (x[i] - 0.5f) * 1.7f;
}

__global__ void aux_logger_kernel(const float* x, float* stats, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 256) stats[i] = x[i * (n / 256)];
}

static cudaStream_t s_main, s_aux;

__attribute__((noinline)) static void run_layer(const float* q, const float* k,
                                                float* out, float* dstats,
                                                float* hstats, int it) {
  attention_kernel<<<(DIM + 255) / 256, 256, 0, s_main>>>(q, k, out, DIM);
  layernorm_kernel<<<(DIM + 255) / 256, 256, 0, s_main>>>(out, DIM);
  if (it % 10 == 0) {
    aux_logger_kernel<<<1, 256, 0, s_aux>>>(out, dstats, DIM);
    cudaMemcpyAsync(hstats, dstats, 256 * sizeof(float), cudaMemcpyDeviceToHost,
                    s_aux);
  }
  // bounded queue depth so progress tracks real completion, like a train loop
  if (it % 8 == 7) cudaStreamSynchronize(s_main);
  GPUPERF_PROGRESS("iter");
}

int main(int argc, char** argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 100000;
  float *q, *k, *out, *dstats, *hstats;
  cudaStreamCreate(&s_main);
  cudaStreamCreate(&s_aux);
  cudaMalloc(&q, DIM * sizeof(float));
  cudaMalloc(&k, DIM * sizeof(float));
  cudaMalloc(&out, DIM * sizeof(float));
  cudaMalloc(&dstats, 256 * sizeof(float));
  cudaMallocHost(&hstats, 256 * sizeof(float));
  cudaMemset(q, 1, DIM * sizeof(float));
  cudaMemset(k, 2, DIM * sizeof(float));

  for (int it = 0; it < iters; it++)
    run_layer(q, k, out, dstats, hstats, it);
  cudaDeviceSynchronize();
  printf("pipeline_coz done: %d iters, stats[0]=%f\n", iters, hstats[0]);
  return 0;
}
