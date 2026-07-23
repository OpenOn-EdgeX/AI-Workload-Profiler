// Multi-GPU COZ test: each iteration runs a heavy kernel on GPU0 and a light
// kernel on GPU1 concurrently; CPU syncs both every 8 iters. Iteration time is
// max(gpu0, gpu1) ~ gpu0, and there is no SM contention across devices, so:
//   speed up heavy_kernel  -> large program speedup (until GPU1 floor)
//   speed up light_kernel  -> ~0
// Usage: multigpu_coz [iters] [light_loop]   (heavy loop fixed at 96)
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#include "../include/gpuperf.h"

#define DIM (1 << 21)

__global__ void heavy_kernel(const float* q, const float* k, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float acc = 0.f;
    for (int j = 0; j < 96; j++) acc += q[i] * k[(i + j) % n];
    out[i] = acc;
  }
}

__global__ void light_kernel(const float* q, const float* k, float* out, int n,
                             int loops) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float acc = 0.f;
    for (int j = 0; j < loops; j++) acc += q[i] * k[(i + j) % n];
    out[i] = acc;
  }
}

int main(int argc, char** argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 60000;
  int light_loop = argc > 2 ? atoi(argv[2]) : 48;
  cudaStream_t s0, s1;
  float *q0, *k0, *o0, *q1, *k1, *o1;

  cudaSetDevice(0);
  cudaStreamCreate(&s0);
  cudaMalloc(&q0, DIM * sizeof(float));
  cudaMalloc(&k0, DIM * sizeof(float));
  cudaMalloc(&o0, DIM * sizeof(float));
  cudaMemset(q0, 1, DIM * sizeof(float));
  cudaMemset(k0, 2, DIM * sizeof(float));

  cudaSetDevice(1);
  cudaStreamCreate(&s1);
  cudaMalloc(&q1, DIM * sizeof(float));
  cudaMalloc(&k1, DIM * sizeof(float));
  cudaMalloc(&o1, DIM * sizeof(float));
  cudaMemset(q1, 1, DIM * sizeof(float));
  cudaMemset(k1, 2, DIM * sizeof(float));

  for (int it = 0; it < iters; it++) {
    cudaSetDevice(0);
    heavy_kernel<<<(DIM + 255) / 256, 256, 0, s0>>>(q0, k0, o0, DIM);
    cudaSetDevice(1);
    light_kernel<<<(DIM + 255) / 256, 256, 0, s1>>>(q1, k1, o1, DIM, light_loop);
    if (it % 8 == 7) {
      cudaSetDevice(0);
      cudaStreamSynchronize(s0);
      cudaSetDevice(1);
      cudaStreamSynchronize(s1);
    }
    GPUPERF_PROGRESS("iter");
  }
  cudaSetDevice(0);
  cudaDeviceSynchronize();
  cudaSetDevice(1);
  cudaDeviceSynchronize();
  printf("multigpu_coz done: %d iters (light_loop %d)\n", iters, light_loop);
  return 0;
}
