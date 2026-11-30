// True-concurrency COZ test: two kernels genuinely overlapping on one GPU.
//   stream A: kernel_a — full-grid (occupies all SMs), ~106us
//   stream B: kernel_b — 4 blocks only (few SMs), duration tuned via arg2
// Every iteration launches both; they run CONCURRENTLY; CPU syncs both every 8.
// Iteration time ~ max(A, B): speeding the longer one up helps until the other
// becomes the floor; speeding the shorter one must yield ~0.
// Usage: parallel_coz [iters] [b_loop]
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#include "../include/xpuperf.h"

#define DIM (1 << 21)

__global__ void kernel_a(const float* q, const float* k, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float acc = 0.f;
    for (int j = 0; j < 96; j++) acc += q[i] * k[(i + j) % n];
    out[i] = acc;
  }
}

__global__ void kernel_b(float* buf, int loops) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float acc = buf[i];
  for (int j = 0; j < loops; j++) acc = acc * 1.000001f + 0.5f;
  buf[i] = acc;
}

int main(int argc, char** argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 60000;
  int b_loop = argc > 2 ? atoi(argv[2]) : 40000;
  cudaStream_t sa, sb;
  cudaStreamCreate(&sa);
  cudaStreamCreate(&sb);
  float *q, *k, *out, *bbuf;
  cudaMalloc(&q, DIM * sizeof(float));
  cudaMalloc(&k, DIM * sizeof(float));
  cudaMalloc(&out, DIM * sizeof(float));
  cudaMalloc(&bbuf, 4 * 256 * sizeof(float));
  cudaMemset(q, 1, DIM * sizeof(float));
  cudaMemset(k, 2, DIM * sizeof(float));
  cudaMemset(bbuf, 0, 4 * 256 * sizeof(float));

  for (int it = 0; it < iters; it++) {
    kernel_a<<<(DIM + 255) / 256, 256, 0, sa>>>(q, k, out, DIM);
    kernel_b<<<4, 256, 0, sb>>>(bbuf, b_loop);
    if (it % 8 == 7) {
      cudaStreamSynchronize(sa);
      cudaStreamSynchronize(sb);
    }
    XPUPERF_PROGRESS("iter");
  }
  cudaDeviceSynchronize();
  printf("parallel_coz done: %d iters (b_loop %d)\n", iters, b_loop);
  return 0;
}
