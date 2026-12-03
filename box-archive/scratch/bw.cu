// Memory bandwidth on the GPU: y = a*x + y (2 reads + 1 write per element) over
// buffers of several sizes, timed with CUDA events. Bytes moved = 3 * 4 * n.
#include <cstdio>
#include <cuda_runtime.h>
__global__ void axpy(float a, const float* __restrict__ x, float* __restrict__ y, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) y[i] = a * x[i] + y[i];
}
int main() {
  cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
  printf("GPU %s: %d SMs, L2 %d MB, cc %d.%d\n", p.name, p.multiProcessorCount, p.l2CacheSize >> 20, p.major, p.minor);
  for (size_t mb : {2, 8, 16, 48, 147, 512}) {
    size_t n = mb * (1 << 20) / 4 / 2;  // two buffers totalling `mb` MB
    float *x, *y; cudaMalloc(&x, n * 4); cudaMalloc(&y, n * 4);
    cudaMemset(x, 0, n * 4); cudaMemset(y, 0, n * 4);
    int blocks = p.multiProcessorCount * 8;
    for (int w = 0; w < 3; w++) axpy<<<blocks, 256>>>(1.0001f, x, y, n);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    int reps = mb < 64 ? 2000 : 100;
    cudaEventRecord(a);
    for (int r = 0; r < reps; r++) axpy<<<blocks, 256>>>(1.0001f, x, y, n);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    printf("  working set %4zu MB: %7.1f GB/s  (%.1f us per pass)\n", mb, 3.0 * 4 * n * reps / (ms / 1e3) / 1e9, ms * 1e3 / reps);
    cudaFree(x); cudaFree(y);
  }
  // Kernel launch overhead: empty-ish launches back to back.
  float *z; cudaMalloc(&z, 1024 * 4);
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a);
  for (int r = 0; r < 20000; r++) axpy<<<1, 256>>>(1.0f, z, z, 256);
  cudaEventRecord(b); cudaEventSynchronize(b);
  float ms; cudaEventElapsedTime(&ms, a, b);
  printf("  tiny kernel launch: %.2f us each\n", ms * 1e3 / 20000);
  return 0;
}
