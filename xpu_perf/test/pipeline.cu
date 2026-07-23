// Demo for gpuperf visualization: a fake 2-stream inference pipeline.
//
//   stream[0] (main):  attention_kernel (heavy) -> layernorm_kernel (light), x ITERS
//   stream[1] (aux):   aux_logger_kernel (tiny, sparse) + async D2H copy
//
// The aux stream is far off the critical path, so `gpuperf whatif` should show
// near-zero causal impact for it while attention dominates.
#include <cuda_runtime.h>
#include <cstdio>

#define DIM (1 << 21)
#define ITERS 300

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

__attribute__((noinline)) static void attention_stage(const float* q, const float* k,
                                                      float* out) {
  attention_kernel<<<(DIM + 255) / 256, 256, 0, s_main>>>(q, k, out, DIM);
}

__attribute__((noinline)) static void norm_stage(float* x) {
  layernorm_kernel<<<(DIM + 255) / 256, 256, 0, s_main>>>(x, DIM);
}

__attribute__((noinline)) static void log_stats(const float* x, float* dstats,
                                                float* hstats) {
  aux_logger_kernel<<<1, 256, 0, s_aux>>>(x, dstats, DIM);
  cudaMemcpyAsync(hstats, dstats, 256 * sizeof(float), cudaMemcpyDeviceToHost, s_aux);
}

__attribute__((noinline)) static void run_layer(const float* q, const float* k,
                                                float* out, float* dstats,
                                                float* hstats, int it) {
  attention_stage(q, k, out);
  norm_stage(out);
  if (it % 10 == 0) log_stats(out, dstats, hstats);
}

int main() {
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

  for (int it = 0; it < ITERS; it++)
    run_layer(q, k, out, dstats, hstats, it);
  cudaDeviceSynchronize();

  printf("pipeline done, stats[0]=%f\n", hstats[0]);
  return 0;
}
