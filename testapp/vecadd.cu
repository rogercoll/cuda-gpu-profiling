#include <cstdio>
#include <unistd.h>

__global__ void vec_add(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    const int n = 1 << 20;
    float *a, *b, *c;
    cudaMalloc(&a, n * sizeof(float));
    cudaMalloc(&b, n * sizeof(float));
    cudaMalloc(&c, n * sizeof(float));

    // Loop forever so tools can be attached to a running process later.
    for (int iter = 0;; iter++) {
        vec_add<<<(n + 255) / 256, 256>>>(a, b, c, n);
        cudaDeviceSynchronize();
        printf("iter %d\n", iter);
        fflush(stdout);
        sleep(1);
    }
}
