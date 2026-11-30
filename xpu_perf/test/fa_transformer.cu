// fa_transformer.cu — a hand-written transformer block (LayerNorm + flash
// attention) run for N iterations, each wrapped in a xpuperf request mark, so
// the profile can be checked iteration by iteration: every GPU kernel should
// carry the CPU callchain that launched it, down to this file's line numbers.
//
//   nvcc -g -lineinfo -Xcompiler -O0,-g,-fno-omit-frame-pointer,-fno-optimize-sibling-calls \
//        test/fa_transformer.cu -o test/fa_transformer
//   xpuperf record -- test/fa_transformer 10
//
// No -O on the nvcc line: nvcc's -O is a *host* flag and it is appended after
// -Xcompiler, so "nvcc -O2 ... -Xcompiler -O0" compiles the host at -O2. That
// inlined every static function here into main and dropped frame pointers,
// and the profile then showed __libc_start_call_main calling the kernel stub
// directly — the profiler was right, the frames did not exist. The noinline
// attributes below are belt-and-braces for anyone who builds it with -O2.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../include/xpuperf.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

constexpr int N = 1024;  // sequence length
constexpr int D = 64;    // head dim
constexpr int H = 8;     // heads

// One thread per row: normalise D values in place-ish (x -> y).
__global__ void layernorm_kernel(const float* __restrict__ x, float* __restrict__ y, int rows, int d) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float* xr = x + (size_t)r * d;
  float* yr = y + (size_t)r * d;
  float mean = 0.f;
  for (int i = 0; i < d; ++i) mean += xr[i];
  mean /= d;
  float var = 0.f;
  for (int i = 0; i < d; ++i) { float t = xr[i] - mean; var += t * t; }
  var /= d;
  float inv = rsqrtf(var + 1e-5f);
  for (int i = 0; i < d; ++i) yr[i] = (xr[i] - mean) * inv;
}

// Flash-attention structure: one thread per query row streams over every key,
// keeping a running max m and running denominator l (online softmax), and
// rescales the accumulator when the max moves. The N×N score matrix never
// exists in memory. Q, K, V are the same normalised tensor (self-attention).
__global__ void flash_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                  const float* __restrict__ V, float* __restrict__ O,
                                  int n, int d, float scale) {
  int h = blockIdx.y;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float* q = Q + ((size_t)h * n + i) * d;
  float qr[D], o[D];
  for (int t = 0; t < d; ++t) { qr[t] = q[t] * scale; o[t] = 0.f; }
  float m = -1e30f, l = 0.f;
  for (int j = 0; j < n; ++j) {
    const float* k = K + ((size_t)h * n + j) * d;
    const float* v = V + ((size_t)h * n + j) * d;
    float s = 0.f;
    for (int t = 0; t < d; ++t) s += qr[t] * k[t];
    float m2 = fmaxf(m, s);
    float corr = __expf(m - m2), p = __expf(s - m2);
    l = l * corr + p;
    for (int t = 0; t < d; ++t) o[t] = o[t] * corr + p * v[t];
    m = m2;
  }
  float* out = O + ((size_t)h * n + i) * d;
  for (int t = 0; t < d; ++t) out[t] = o[t] / l;
}

struct Bufs { float *x, *xn, *o; };

// Each stage is its own function so the callchain says which stage launched
// which kernel; host code is built at -O0 so these frames survive.
__attribute__((noinline)) static void layernorm_step(const Bufs& b) {
  int rows = H * N, th = 256, bl = (rows + th - 1) / th;
  layernorm_kernel<<<bl, th>>>(b.x, b.xn, rows, D);
  CK(cudaGetLastError());
}

__attribute__((noinline)) static void attention_step(const Bufs& b) {
  dim3 th(128), bl((N + 127) / 128, H);
  flash_attn_kernel<<<bl, th>>>(b.xn, b.xn, b.xn, b.o, N, D, 1.0f / sqrtf((float)D));
  CK(cudaGetLastError());
}

__attribute__((noinline)) static void transformer_block(const Bufs& b, int iter) {
  char tag[48];
  snprintf(tag, sizeof tag, "req:%d:B:fa-block", iter);
  XPUPERF_MARK(tag);
  layernorm_step(b);
  attention_step(b);
  CK(cudaDeviceSynchronize());  // close this iteration's GPU work inside its mark
  snprintf(tag, sizeof tag, "req:%d:E", iter);
  XPUPERF_MARK(tag);
}

__attribute__((noinline)) static void run_transformer(const Bufs& b, int iters) {
  for (int i = 0; i < iters; ++i) transformer_block(b, i);
}

// CPU reference for head 0, query row 0 — proves the kernel computes attention.
__attribute__((noinline)) static void verify(const Bufs& b) {
  std::vector<float> xn((size_t)H * N * D), o((size_t)H * N * D);
  CK(cudaMemcpy(xn.data(), b.xn, xn.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(o.data(), b.o, o.size() * 4, cudaMemcpyDeviceToHost));
  const float scale = 1.0f / sqrtf((float)D);
  std::vector<double> s(N), ref(D, 0.0);
  double mx = -1e30;
  for (int j = 0; j < N; ++j) {
    double acc = 0;
    for (int t = 0; t < D; ++t) acc += (double)xn[t] * scale * xn[(size_t)j * D + t];
    s[j] = acc; if (acc > mx) mx = acc;
  }
  double l = 0;
  for (int j = 0; j < N; ++j) { double p = exp(s[j] - mx); l += p;
    for (int t = 0; t < D; ++t) ref[t] += p * xn[(size_t)j * D + t]; }
  double err = 0;
  for (int t = 0; t < D; ++t) err = fmax(err, fabs(ref[t] / l - o[t]));
  printf("verify: head0 row0 max|GPU-CPU| = %.2e  (%s)\n", err, err < 1e-3 ? "OK" : "MISMATCH");
}

int main(int argc, char** argv) {
  int iters = argc > 1 ? atoi(argv[1]) : 10;
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  printf("device: %s\n", p.name);
  size_t n = (size_t)H * N * D;
  std::vector<float> hx(n);
  srand(1); for (auto& v : hx) v = (rand() / (float)RAND_MAX) * 2.f - 1.f;
  Bufs b;
  CK(cudaMalloc(&b.x, n * 4)); CK(cudaMalloc(&b.xn, n * 4)); CK(cudaMalloc(&b.o, n * 4));
  CK(cudaMemcpy(b.x, hx.data(), n * 4, cudaMemcpyHostToDevice));
  run_transformer(b, iters);
  verify(b);
  printf("fa_transformer done: %d iters, H=%d N=%d D=%d\n", iters, H, N, D);
  return 0;
}
