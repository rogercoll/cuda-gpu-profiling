// Inference-server-like workload: requests arrive over time and the same
// tiny model runs batched and unbatched, so the profile can compare them.
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

// Keep host functions as separate stack frames
#define NOINLINE __attribute__((noinline))

constexpr int VOCAB    = 100000; // embedding table rows
constexpr int DIM      = 128;    // embedding width
constexpr int SEQ      = 128;    // tokens per request
constexpr int REQUESTS = 8;      // requests per round

// Memory-bound gather: one thread per output element, rows picked by token id
__global__ void gather_embeddings(const float *table, const int *ids, float *out, int tokens) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tokens * DIM) {
        int token = i / DIM, d = i % DIM;
        out[i] = table[ids[token] * DIM + d];
    }
}

// scores[b][i][j] = dot(x[b][i], x[b][j]) / sqrt(DIM); one thread per score
__global__ void attention_scores(const float *x, float *scores) {
    int b = blockIdx.z, i = blockIdx.y, j = threadIdx.x;
    const float *xi = x + (b * SEQ + i) * DIM;
    const float *xj = x + (b * SEQ + j) * DIM;
    float dot = 0;
    for (int d = 0; d < DIM; d++) dot += xi[d] * xj[d];
    scores[(b * SEQ + i) * SEQ + j] = dot * rsqrtf((float)DIM);
}

// One thread per row: little parallelism, each thread walks its row 3 times
__global__ void softmax_rows(float *scores, int rows) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        float *row = scores + r * SEQ;
        float max = row[0];
        for (int j = 1; j < SEQ; j++) max = fmaxf(max, row[j]);
        float sum = 0;
        for (int j = 0; j < SEQ; j++) {
            row[j] = expf(row[j] - max);
            sum += row[j];
        }
        for (int j = 0; j < SEQ; j++) row[j] /= sum;
    }
}

struct Model {
    float *table, *x, *scores;
    int *ids;
};

// One forward pass over `batch` requests, starting at request `first`
NOINLINE void run_model(Model &m, int first, int batch) {
    int tokens = batch * SEQ;
    const int *ids = m.ids + first * SEQ;
    float *x = m.x + first * SEQ * DIM;
    float *scores = m.scores + first * SEQ * SEQ;
    gather_embeddings<<<(tokens * DIM + 255) / 256, 256>>>(m.table, ids, x, tokens);
    attention_scores<<<dim3(1, SEQ, batch), SEQ>>>(x, scores);
    softmax_rows<<<(tokens + 127) / 128, 128>>>(scores, tokens);
}

// All requests in one pass: few launches, full grids
NOINLINE void serve_batched(Model &m) {
    run_model(m, 0, REQUESTS);
}

// One pass per request: the same work in many small launches
NOINLINE void serve_unbatched(Model &m) {
    for (int r = 0; r < REQUESTS; r++) run_model(m, r, 1);
}

int main(int argc, char **argv) {
    // Optional round count; forever if omitted or negative
    int rounds = argc > 1 ? atoi(argv[1]) : -1;

    Model m;
    cudaMalloc(&m.table, (size_t)VOCAB * DIM * sizeof(float));
    cudaMalloc(&m.x, REQUESTS * SEQ * DIM * sizeof(float));
    cudaMalloc(&m.scores, REQUESTS * SEQ * SEQ * sizeof(float));
    cudaMalloc(&m.ids, REQUESTS * SEQ * sizeof(int));
    cudaMemset(m.table, 0, (size_t)VOCAB * DIM * sizeof(float));

    // Random token ids, so the gather reads scattered table rows
    int ids[REQUESTS * SEQ];
    for (int &id : ids) id = rand() % VOCAB;
    cudaMemcpy(m.ids, ids, sizeof(ids), cudaMemcpyHostToDevice);

    for (int round = 0; rounds < 0 || round < rounds; round++) {
        serve_batched(m);
        serve_unbatched(m);
        cudaDeviceSynchronize();
        if (round % 20 == 0) {
            printf("round %d\n", round);
            fflush(stdout);
        }
        // Wait for the next requests to arrive
        usleep(50 * 1000);
    }
}
