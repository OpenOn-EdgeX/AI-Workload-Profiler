// Demo workload for xpuperf: distinct CPU call paths launching distinct kernels.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define N (1 << 22)
#define ITERS 200

__global__ void vec_add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float acc = 0.f;
    for (int k = 0; k < 32; k++) acc += a[i] * b[i] + k;
    c[i] = acc;
  }
}

__global__ void vec_scale(float* c, float s, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] *= s;
}

__attribute__((noinline)) static void launch_add(const float* a, const float* b,
                                                 float* c) {
  vec_add<<<(N + 255) / 256, 256>>>(a, b, c, N);
}

__attribute__((noinline)) static void launch_scale(float* c, float s) {
  vec_scale<<<(N + 255) / 256, 256>>>(c, s, N);
}

__attribute__((noinline)) static void forward_pass(const float* a, const float* b,
                                                   float* c) {
  launch_add(a, b, c);
  launch_scale(c, 0.5f);
}

__attribute__((noinline)) static void backward_pass(const float* a, const float* b,
                                                    float* c) {
  launch_add(a, b, c);
  launch_add(a, b, c);
}

int main() {
  float *ha, *da, *db, *dc;
  ha = (float*)malloc(N * sizeof(float));
  for (int i = 0; i < N; i++) ha[i] = (float)i;
  cudaMalloc(&da, N * sizeof(float));
  cudaMalloc(&db, N * sizeof(float));
  cudaMalloc(&dc, N * sizeof(float));
  cudaMemcpy(da, ha, N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(db, ha, N * sizeof(float), cudaMemcpyHostToDevice);

  for (int it = 0; it < ITERS; it++) {
    forward_pass(da, db, dc);
    backward_pass(da, db, dc);
  }
  cudaDeviceSynchronize();

  cudaMemcpy(ha, dc, N * sizeof(float), cudaMemcpyDeviceToHost);
  printf("done: c[123]=%f\n", ha[123]);
  free(ha);
  cudaFree(da); cudaFree(db); cudaFree(dc);
  return 0;
}
