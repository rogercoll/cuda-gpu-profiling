// Training-step-like workload: GPU hotspots of different kinds, each launched
// from its own host function so CPU stacks tell them apart.
#include <cstdio>
#include <cstdlib>

// Keep host functions as separate stack frames
#define NOINLINE __attribute__((noinline))

constexpr int N    = 1024; // matrices are N x N
constexpr int TILE = 16;   // N must be a multiple of TILE

// Memory-bound and cheap: x = (x - mean) * scale
__global__ void normalize(float *x, int n, float mean, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (x[i] - mean) * scale;
}

// Compute hotspot: each thread reads a full row of A and column of B from
// global memory
__global__ void matmul_naive(const float *a, const float *b, float *c, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float sum = 0;
        for (int k = 0; k < n; k++) sum += a[row * n + k] * b[k * n + col];
        c[row * n + col] = sum;
    }
}

// Same result with shared-memory tiles: far fewer global memory loads
__global__ void matmul_tiled(const float *a, const float *b, float *c, int n) {
    __shared__ float ta[TILE][TILE], tb[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0;
    for (int t = 0; t < n / TILE; t++) {
        ta[threadIdx.y][threadIdx.x] = a[row * n + t * TILE + threadIdx.x];
        tb[threadIdx.y][threadIdx.x] = b[(t * TILE + threadIdx.y) * n + col];
        __syncthreads();
        for (int k = 0; k < TILE; k++) sum += ta[threadIdx.y][k] * tb[k][threadIdx.x];
        __syncthreads();
    }
    c[row * n + col] = sum;
}

__global__ void relu(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = fmaxf(x[i], 0.0f);
}

// Contention bottleneck: every thread adds into the same address
__global__ void sum_atomic(const float *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}

struct Buffers {
    float *input, *weights, *hidden, *loss;
};

constexpr int ELEMS   = N * N;
constexpr int THREADS = 256;
constexpr int BLOCKS  = (ELEMS + THREADS - 1) / THREADS;

NOINLINE void load_batch(Buffers &b) {
    normalize<<<BLOCKS, THREADS>>>(b.input, ELEMS, 0.5f, 2.0f);
}

NOINLINE void forward_naive(Buffers &b) {
    dim3 threads(TILE, TILE), grid(N / TILE, N / TILE);
    matmul_naive<<<grid, threads>>>(b.input, b.weights, b.hidden, N);
    relu<<<BLOCKS, THREADS>>>(b.hidden, ELEMS);
}

NOINLINE void forward_tiled(Buffers &b) {
    dim3 threads(TILE, TILE), grid(N / TILE, N / TILE);
    matmul_tiled<<<grid, threads>>>(b.input, b.weights, b.hidden, N);
    relu<<<BLOCKS, THREADS>>>(b.hidden, ELEMS);
}

NOINLINE void compute_loss(Buffers &b) {
    cudaMemsetAsync(b.loss, 0, sizeof(float));
    sum_atomic<<<BLOCKS, THREADS>>>(b.hidden, b.loss, ELEMS);
}

NOINLINE void train_step(Buffers &b) {
    load_batch(b);
    forward_naive(b);
    forward_tiled(b);
    compute_loss(b);
    // One sync per step, like a training loop reading back its loss
    cudaDeviceSynchronize();
}

int main(int argc, char **argv) {
    // Optional step count; forever if omitted
    int steps = argc > 1 ? atoi(argv[1]) : -1;

    Buffers b;
    cudaMalloc(&b.input, ELEMS * sizeof(float));
    cudaMalloc(&b.weights, ELEMS * sizeof(float));
    cudaMalloc(&b.hidden, ELEMS * sizeof(float));
    cudaMalloc(&b.loss, sizeof(float));
    cudaMemset(b.input, 0, ELEMS * sizeof(float));
    cudaMemset(b.weights, 0, ELEMS * sizeof(float));

    for (int step = 0; steps < 0 || step < steps; step++) {
        train_step(b);
        if (step % 10 == 0) {
            printf("step %d\n", step);
            fflush(stdout);
        }
    }
}
