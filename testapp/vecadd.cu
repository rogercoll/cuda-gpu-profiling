#include <cstdio>
#include <cstdlib>
#include <unistd.h>

__global__ void vec_add(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main(int argc, char **argv) {
    // Optional iteration count; forever if omitted
    int iters = argc > 1 ? atoi(argv[1]) : -1;

    const int n = 1 << 20;
    float *a, *b, *c;
    cudaMalloc(&a, n * sizeof(float));
    cudaMalloc(&b, n * sizeof(float));
    cudaMalloc(&c, n * sizeof(float));

    // Looping forever lets tools attach to a running process later.
    for (int iter = 0; iters < 0 || iter < iters; iter++) {
        vec_add<<<(n + 255) / 256, 256>>>(a, b, c, n);
        cudaDeviceSynchronize();
        printf("iter %d\n", iter);
        fflush(stdout);
        sleep(1);
    }
}
