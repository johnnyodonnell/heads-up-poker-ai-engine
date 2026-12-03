// Memory bandwidth on the CPU (all threads): y = a*x + y, same sizes.
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
int main() {
  size_t sizes[] = {2, 8, 16, 48, 147, 512};
  printf("CPU: %d threads\n", omp_get_max_threads());
  for (int k = 0; k < 6; k++) {
    size_t mb = sizes[k], n = mb * (1 << 20) / 4 / 2;
    float *x = aligned_alloc(64, n * 4), *y = aligned_alloc(64, n * 4);
    #pragma omp parallel for
    for (size_t i = 0; i < n; i++) { x[i] = 1; y[i] = 0; }
    int reps = mb < 64 ? 400 : 40;
    double t0 = omp_get_wtime();
    for (int r = 0; r < reps; r++) {
      #pragma omp parallel for
      for (size_t i = 0; i < n; i++) y[i] = 1.0001f * x[i] + y[i];
    }
    double t = omp_get_wtime() - t0;
    printf("  working set %4zu MB: %7.1f GB/s\n", mb, 3.0 * 4 * n * reps / t / 1e9);
    free(x); free(y);
  }
  return 0;
}
