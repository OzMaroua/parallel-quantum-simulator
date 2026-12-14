
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include <pthread.h>
#include <time.h>
#include <errno.h>

typedef double complex cplx;

/* =========================================================
   CONFIGURATION
   ========================================================= */

#ifndef MAX_FUSE_QUBITS
#define MAX_FUSE_QUBITS 6
#endif

#ifndef TILE_SIZE
#define TILE_SIZE 16
#endif

#define PI 3.14159265358979323846
#define MAX_LOCAL_DIM (1 << MAX_FUSE_QUBITS)

#if MAX_FUSE_QUBITS < 1 || MAX_FUSE_QUBITS > 10
#error "MAX_FUSE_QUBITS must be between 1 and 10"
#endif

#if TILE_SIZE < 1
#error "TILE_SIZE must be positive"
#endif

/* =========================================================
   DATA STRUCTURES
   ========================================================= */

typedef enum {
    G_H,
    G_RX,
    G_RZ,
    G_CNOT
} GateType;

typedef struct {
    GateType type;
    int q0;
    int q1;
    double theta;
} Gate;

typedef struct {
    Gate *g;
    int m;
    int capacity;
} Circuit;

typedef struct {
    int start;
    int count;
    int nq;
    int qubits[MAX_FUSE_QUBITS];
    int dim;
    cplx *U;
} FusedOp;

typedef struct {
    FusedOp *ops;
    int count;
    int capacity;
} FusedCircuit;

/* =========================================================
   THREAD POOL
   ========================================================= */

typedef enum {
    JOB_MULTIPLICATION,
    JOB_FUSION
} JobType;

typedef struct ThreadPool ThreadPool;

typedef struct {
    ThreadPool *pool;
    int id;
} WorkerContext;

struct ThreadPool {

    pthread_t *threads;
    WorkerContext *contexts;

    int thread_count;

    pthread_mutex_t mutex;
    pthread_cond_t work_available;
    pthread_cond_t work_completed;

    uint64_t generation;
    int remaining;
    int stop;

    JobType job_type;

    /* Multiplication job */
    cplx *state;
    uint64_t N;
    int n;

    /* Shared fused operation */
    const FusedOp *op;

    /* Fusion job */
    const Circuit *circuit;
};

/* =========================================================
   RANDOM NUMBER GENERATOR
   ========================================================= */

static uint64_t rng_state =
    UINT64_C(88172645463325252);

static uint64_t rng_next(void)
{
    rng_state ^= rng_state << 7;
    rng_state ^= rng_state >> 9;

    return rng_state;
}

static double rng_uniform(void)
{
    return (double)(rng_next() >> 11) *
           (1.0 / 9007199254740992.0);
}

/* =========================================================
   CIRCUIT CONSTRUCTION
   ========================================================= */

static void circuit_init(Circuit *C)
{
    C->g = NULL;
    C->m = 0;
    C->capacity = 0;
}

static void circuit_add(Circuit *C,
                        GateType type,
                        int q0,
                        int q1,
                        double theta)
{
    if (C->m == C->capacity) {

        C->capacity = C->capacity ?
                      2 * C->capacity : 128;

        Gate *tmp = realloc(
            C->g,
            (size_t)C->capacity * sizeof(Gate)
        );

        if (!tmp) {
            fprintf(stderr,
                    "Circuit allocation failed.\n");
            exit(EXIT_FAILURE);
        }

        C->g = tmp;
    }

    C->g[C->m++] = (Gate){
        type, q0, q1, theta
    };
}

static void build_random(Circuit *C,
                         int n,
                         int layers)
{
    circuit_init(C);

    for (int layer = 0; layer < layers; ++layer) {

        /* Random single-qubit gates. */
        for (int q = 0; q < n; ++q) {

            int choice = (int)(rng_next() % 3);

            if (choice == 0) {

                circuit_add(
                    C, G_H, q, -1, 0.0
                );
            }
            else if (choice == 1) {

                double theta =
                    2.0 * PI * rng_uniform();

                circuit_add(
                    C, G_RX, q, -1, theta
                );
            }
            else {

                double theta =
                    2.0 * PI * rng_uniform();

                circuit_add(
                    C, G_RZ, q, -1, theta
                );
            }
        }

        /* Entangling gates. */
        for (int q = 0; q + 1 < n; q += 2) {

            circuit_add(
                C, G_CNOT, q, q + 1, 0.0
            );
        }
    }
}

/* =========================================================
   LOCAL GATE APPLICATION
   ========================================================= */

static int find_local_qubit(const FusedOp *op, int q)
{
    for (int i = 0; i < op->nq; ++i) {

        if (op->qubits[i] == q)
            return i;
    }

    return -1;
}

static void apply_local_gate(cplx *v,
                             const Gate *g,
                             const FusedOp *op)
{
    int a = find_local_qubit(op, g->q0);

    if (a < 0) {
        fprintf(stderr,
                "Fusion error: missing qubit %d.\n",
                g->q0);
        exit(EXIT_FAILURE);
    }

    int mask_a = 1 << a;

    if (g->type == G_H) {

        const double s = 1.0 / sqrt(2.0);

        for (int i = 0; i < op->dim; ++i) {

            if (!(i & mask_a)) {

                int j = i | mask_a;

                cplx x = v[i];
                cplx y = v[j];

                v[i] = (x + y) * s;
                v[j] = (x - y) * s;
            }
        }
    }

    else if (g->type == G_RX) {

        double c = cos(g->theta / 2.0);
        double s = sin(g->theta / 2.0);

        for (int i = 0; i < op->dim; ++i) {

            if (!(i & mask_a)) {

                int j = i | mask_a;

                cplx x = v[i];
                cplx y = v[j];

                v[i] = c * x - I * s * y;
                v[j] = -I * s * x + c * y;
            }
        }
    }

    else if (g->type == G_RZ) {

        cplx e0 = cexp(-I * g->theta / 2.0);
        cplx e1 = cexp(I * g->theta / 2.0);

        for (int i = 0; i < op->dim; ++i) {

            v[i] *= (i & mask_a) ? e1 : e0;
        }
    }

    else if (g->type == G_CNOT) {

        int b = find_local_qubit(op, g->q1);

        if (b < 0) {
            fprintf(stderr,
                    "Fusion error: missing CNOT target %d.\n",
                    g->q1);
            exit(EXIT_FAILURE);
        }

        int mask_b = 1 << b;

        for (int i = 0; i < op->dim; ++i) {

            if ((i & mask_a) && !(i & mask_b)) {

                int j = i | mask_b;

                cplx tmp = v[i];
                v[i] = v[j];
                v[j] = tmp;
            }
        }
    }
}

/* =========================================================
   FUSION DATA STRUCTURES
   ========================================================= */

static int gate_qubits(const Gate *g, int *q)
{
    q[0] = g->q0;

    if (g->type == G_CNOT) {

        q[1] = g->q1;
        return 2;
    }

    return 1;
}

static void fused_init(FusedCircuit *F)
{
    F->ops = NULL;
    F->count = 0;
    F->capacity = 0;
}

static void fused_add(FusedCircuit *F, FusedOp op)
{
    if (F->count == F->capacity) {

        F->capacity = F->capacity ?
                      2 * F->capacity : 64;

        FusedOp *tmp = realloc(
            F->ops,
            (size_t)F->capacity * sizeof(FusedOp)
        );

        if (!tmp) {
            fprintf(stderr,
                    "Fused circuit allocation failed.\n");
            exit(EXIT_FAILURE);
        }

        F->ops = tmp;
    }

    F->ops[F->count++] = op;
}

/* =========================================================
   GREEDY GATE FUSION
   ========================================================= */

/*
   This stage only determines the groups of gates.

   Actual fused matrix construction is performed later
   by the persistent thread pool.
*/

static FusedCircuit fuse_circuit(const Circuit *C)
{
    FusedCircuit F;
    fused_init(&F);

    int start = 0;

    while (start < C->m) {

        int qubits[MAX_FUSE_QUBITS];
        int nq = 0;
        int end = start;

        while (end < C->m) {

            const Gate *g = &C->g[end];

            int required[2];
            int nr = gate_qubits(g, required);

            int candidate[MAX_FUSE_QUBITS];
            int candidate_nq = nq;

            for (int i = 0; i < nq; ++i)
                candidate[i] = qubits[i];

            int fits = 1;

            for (int i = 0; i < nr; ++i) {

                int found = 0;

                for (int j = 0;
                     j < candidate_nq;
                     ++j) {

                    if (candidate[j] == required[i]) {
                        found = 1;
                        break;
                    }
                }

                if (!found) {

                    if (candidate_nq >=
                        MAX_FUSE_QUBITS) {

                        fits = 0;
                        break;
                    }

                    candidate[candidate_nq++] =
                        required[i];
                }
            }

            if (!fits)
                break;

            /* Sort fused qubit indices. */
            for (int i = 0; i < candidate_nq; ++i) {

                for (int j = i + 1;
                     j < candidate_nq;
                     ++j) {

                    if (candidate[j] < candidate[i]) {

                        int tmp = candidate[i];
                        candidate[i] = candidate[j];
                        candidate[j] = tmp;
                    }
                }
            }

            nq = candidate_nq;

            for (int i = 0; i < nq; ++i)
                qubits[i] = candidate[i];

            ++end;
        }

        if (end <= start) {

            fprintf(stderr,
                    "Fusion grouping failed at gate %d.\n",
                    start);

            exit(EXIT_FAILURE);
        }

        FusedOp op;
        memset(&op, 0, sizeof(op));

        op.start = start;
        op.count = end - start;
        op.nq = nq;
        op.dim = 1 << nq;
        op.U = NULL;

        for (int i = 0; i < nq; ++i)
            op.qubits[i] = qubits[i];

        fused_add(&F, op);

        start = end;
    }

    return F;
}

/* =========================================================
   PARALLEL FUSED MATRIX CONSTRUCTION
   ========================================================= */

/*
   Construct one column of U.

   U[:, col] = G_m ... G_2 G_1 e_col

   Each column is independent and can be constructed
   by a different worker.
*/

static void build_matrix_column(const FusedOp *op,
                                const Circuit *C,
                                int col,
                                cplx *v)
{
    int D = op->dim;

    memset(v, 0, (size_t)D * sizeof(cplx));

    /* Computational basis vector e_col. */
    v[col] = 1.0;

    /* Apply original gates in their original order. */
    for (int j = 0; j < op->count; ++j) {

        apply_local_gate(
            v,
            &C->g[op->start + j],
            op
        );
    }

    /* Write this column into U. */
    for (int row = 0; row < D; ++row) {

        op->U[(size_t)row * D + col] = v[row];
    }
}

/* =========================================================
   STATEVECTOR INDEX MAPPING
   ========================================================= */

static uint64_t embed_index(uint64_t local,
                            const FusedOp *op)
{
    uint64_t result = 0;

    for (int i = 0; i < op->nq; ++i) {

        if (local & (UINT64_C(1) << i)) {

            result |=
                UINT64_C(1) << op->qubits[i];
        }
    }

    return result;
}

static uint64_t make_base_index(uint64_t block,
                               int n,
                               const FusedOp *op)
{
    uint64_t base = 0;
    int bit = 0;

    for (int q = 0; q < n; ++q) {

        int is_fused = 0;

        for (int j = 0; j < op->nq; ++j) {

            if (op->qubits[j] == q) {
                is_fused = 1;
                break;
            }
        }

        if (!is_fused) {

            if (block & (UINT64_C(1) << bit))
                base |= UINT64_C(1) << q;

            ++bit;
        }
    }

    return base;
}

/* =========================================================
   TILED MATRIX-VECTOR MULTIPLICATION
   ========================================================= */

/*
   Computes:

       y = U * x

   U is a D x D complex matrix.

   Both matrix dimensions are traversed in tiles.
*/

static void tiled_matvec(const cplx *U,
                         const cplx *x,
                         cplx *y,
                         int D)
{
    cplx accum[MAX_LOCAL_DIM];

    for (int r = 0; r < D; ++r)
        accum[r] = 0.0;

    for (int r0 = 0;
         r0 < D;
         r0 += TILE_SIZE) {

        int r_end = r0 + TILE_SIZE;

        if (r_end > D)
            r_end = D;

        for (int c0 = 0;
             c0 < D;
             c0 += TILE_SIZE) {

            int c_end = c0 + TILE_SIZE;

            if (c_end > D)
                c_end = D;

            for (int r = r0; r < r_end; ++r) {

                cplx sum = accum[r];

                const cplx *row =
                    &U[(size_t)r * D];

                for (int c = c0;
                     c < c_end;
                     ++c) {

                    sum += row[c] * x[c];
                }

                accum[r] = sum;
            }
        }
    }

    for (int r = 0; r < D; ++r)
        y[r] = accum[r];
}

/* =========================================================
   PROCESS A RANGE OF STATEVECTOR BLOCKS
   ========================================================= */

static void process_blocks(cplx *state,
                           int n,
                           const FusedOp *op,
                           uint64_t begin,
                           uint64_t end)
{
    int D = op->dim;

    cplx x[MAX_LOCAL_DIM];
    cplx y[MAX_LOCAL_DIM];

    for (uint64_t block = begin;
         block < end;
         ++block) {

        uint64_t base =
            make_base_index(block, n, op);

        /* Gather amplitudes. */
        for (int c = 0; c < D; ++c) {

            uint64_t idx =
                base | embed_index(c, op);

            x[c] = state[idx];
        }

        /* Tiled fused matrix-vector product. */
        tiled_matvec(op->U, x, y, D);

        /* Scatter amplitudes. */
        for (int r = 0; r < D; ++r) {

            uint64_t idx =
                base | embed_index(r, op);

            state[idx] = y[r];
        }
    }
}

/* =========================================================
   PERSISTENT WORKER
   ========================================================= */

static void *pool_worker(void *arg)
{
    WorkerContext *ctx = (WorkerContext *)arg;
    ThreadPool *pool = ctx->pool;

    uint64_t seen_generation = 0;

    for (;;) {

        pthread_mutex_lock(&pool->mutex);

        /* Wait for a new job. */
        while (!pool->stop &&
               pool->generation == seen_generation) {

            pthread_cond_wait(
                &pool->work_available,
                &pool->mutex
            );
        }

        if (pool->stop) {

            pthread_mutex_unlock(&pool->mutex);
            break;
        }

        seen_generation = pool->generation;

        /* Copy job parameters under the mutex. */
        JobType job_type = pool->job_type;

        const FusedOp *op = pool->op;
        const Circuit *C = pool->circuit;

        cplx *state = pool->state;
        uint64_t N = pool->N;
        int n = pool->n;

        int id = ctx->id;
        int T = pool->thread_count;

        pthread_mutex_unlock(&pool->mutex);

        /* =================================================
           JOB 1: PARALLEL FUSION CONSTRUCTION
           ================================================= */

        if (job_type == JOB_FUSION) {

            int D = op->dim;

            int begin = D * id / T;
            int end = D * (id + 1) / T;

            /*
               Each worker has its own temporary vector.

               MAX_LOCAL_DIM is bounded by the configuration,
               so no dynamic allocation is required here.
            */

            cplx v[MAX_LOCAL_DIM];

            for (int col = begin; col < end; ++col) {

                build_matrix_column(
                    op,
                    C,
                    col,
                    v
                );
            }
        }

        /* =================================================
           JOB 2: PARALLEL STATEVECTOR MULTIPLICATION
           ================================================= */

        else if (job_type == JOB_MULTIPLICATION) {

            uint64_t blocks =
                N / (uint64_t)op->dim;

            uint64_t begin =
                blocks * (uint64_t)id / (uint64_t)T;

            uint64_t end =
                blocks * (uint64_t)(id + 1) /
                (uint64_t)T;

            process_blocks(
                state,
                n,
                op,
                begin,
                end
            );
        }

        /* =================================================
           SIGNAL JOB COMPLETION
           ================================================= */

        pthread_mutex_lock(&pool->mutex);

        pool->remaining--;

        if (pool->remaining == 0) {

            pthread_cond_signal(
                &pool->work_completed
            );
        }

        pthread_mutex_unlock(&pool->mutex);
    }

    return NULL;
}

/* =========================================================
   THREAD POOL INITIALIZATION
   ========================================================= */

static int thread_pool_init(ThreadPool *pool,
                            int threads)
{
    memset(pool, 0, sizeof(*pool));

    pool->thread_count = threads;

    pool->threads = malloc(
        (size_t)threads * sizeof(pthread_t)
    );

    pool->contexts = malloc(
        (size_t)threads * sizeof(WorkerContext)
    );

    if (!pool->threads || !pool->contexts) {

        fprintf(stderr,
                "Thread pool allocation failed.\n");

        free(pool->threads);
        free(pool->contexts);

        return -1;
    }

    if (pthread_mutex_init(
            &pool->mutex, NULL) != 0) {

        fprintf(stderr,
                "Mutex initialization failed.\n");

        free(pool->threads);
        free(pool->contexts);

        return -1;
    }

    if (pthread_cond_init(
            &pool->work_available, NULL) != 0) {

        fprintf(stderr,
                "Condition variable initialization failed.\n");

        pthread_mutex_destroy(&pool->mutex);

        free(pool->threads);
        free(pool->contexts);

        return -1;
    }

    if (pthread_cond_init(
            &pool->work_completed, NULL) != 0) {

        fprintf(stderr,
                "Condition variable initialization failed.\n");

        pthread_cond_destroy(
            &pool->work_available
        );

        pthread_mutex_destroy(&pool->mutex);

        free(pool->threads);
        free(pool->contexts);

        return -1;
    }

    pool->generation = 0;
    pool->remaining = 0;
    pool->stop = 0;

    int created = 0;

    for (int t = 0; t < threads; ++t) {

        pool->contexts[t].pool = pool;
        pool->contexts[t].id = t;

        int rc = pthread_create(
            &pool->threads[t],
            NULL,
            pool_worker,
            &pool->contexts[t]
        );

        if (rc != 0) {

            fprintf(stderr,
                    "pthread_create failed: %s\n",
                    strerror(rc));

            pthread_mutex_lock(&pool->mutex);

            pool->stop = 1;

            pthread_cond_broadcast(
                &pool->work_available
            );

            pthread_mutex_unlock(&pool->mutex);

            for (int j = 0; j < created; ++j)
                pthread_join(pool->threads[j], NULL);

            pthread_cond_destroy(
                &pool->work_completed
            );

            pthread_cond_destroy(
                &pool->work_available
            );

            pthread_mutex_destroy(&pool->mutex);

            free(pool->threads);
            free(pool->contexts);

            return -1;
        }

        created++;
    }

    return 0;
}

/* =========================================================
   COMMON JOB COMPLETION WAIT
   ========================================================= */

static void thread_pool_wait(ThreadPool *pool)
{
    while (pool->remaining > 0) {

        pthread_cond_wait(
            &pool->work_completed,
            &pool->mutex
        );
    }
}

/* =========================================================
   DISPATCH FUSION JOB
   ========================================================= */

static void thread_pool_dispatch_fusion(
    ThreadPool *pool,
    const Circuit *C,
    const FusedOp *op)
{
    pthread_mutex_lock(&pool->mutex);

    pool->job_type = JOB_FUSION;

    pool->circuit = C;
    pool->op = op;

    pool->state = NULL;
    pool->N = 0;
    pool->n = 0;

    pool->remaining = pool->thread_count;

    pool->generation++;

    pthread_cond_broadcast(
        &pool->work_available
    );

    thread_pool_wait(pool);

    pthread_mutex_unlock(&pool->mutex);
}

/* =========================================================
   DISPATCH MULTIPLICATION JOB
   ========================================================= */

static void thread_pool_dispatch(ThreadPool *pool,
                                 cplx *state,
                                 uint64_t N,
                                 int n,
                                 const FusedOp *op)
{
    pthread_mutex_lock(&pool->mutex);

    pool->job_type = JOB_MULTIPLICATION;

    pool->state = state;
    pool->N = N;
    pool->n = n;
    pool->op = op;

    pool->circuit = NULL;

    pool->remaining = pool->thread_count;

    pool->generation++;

    pthread_cond_broadcast(
        &pool->work_available
    );

    thread_pool_wait(pool);

    pthread_mutex_unlock(&pool->mutex);
}

/* =========================================================
   BUILD ALL FUSED MATRICES IN PARALLEL
   ========================================================= */

static void build_fused_matrices_parallel(
    FusedCircuit *F,
    const Circuit *C,
    ThreadPool *pool)
{
    for (int i = 0; i < F->count; ++i) {

        FusedOp *op = &F->ops[i];

        int D = op->dim;

        /* Allocate fused matrix. */
        op->U = calloc(
            (size_t)D * D,
            sizeof(cplx)
        );

        if (!op->U) {

            fprintf(stderr,
                    "Fused matrix allocation failed.\n");

            exit(EXIT_FAILURE);
        }

        /*
           Distribute independent columns among workers.
        */

        thread_pool_dispatch_fusion(
            pool,
            C,
            op
        );
    }
}

/* =========================================================
   RUN FUSED SIMULATION
   ========================================================= */

static void run_fused(cplx *state,
                      uint64_t N,
                      int n,
                      const FusedCircuit *F,
                      ThreadPool *pool)
{
    for (int i = 0; i < F->count; ++i) {

        thread_pool_dispatch(
            pool,
            state,
            N,
            n,
            &F->ops[i]
        );
    }
}

/* =========================================================
   REFERENCE GATE-BY-GATE SIMULATOR
   ========================================================= */

static void apply_plain_gate(cplx *state,
                             uint64_t N,
                             const Gate *g)
{
    uint64_t mask_a =
        UINT64_C(1) << g->q0;

    if (g->type == G_H) {

        double s = 1.0 / sqrt(2.0);

        for (uint64_t i = 0; i < N; ++i) {

            if (!(i & mask_a)) {

                uint64_t j = i | mask_a;

                cplx x = state[i];
                cplx y = state[j];

                state[i] = (x + y) * s;
                state[j] = (x - y) * s;
            }
        }
    }

    else if (g->type == G_RX) {

        double c = cos(g->theta / 2.0);
        double s = sin(g->theta / 2.0);

        for (uint64_t i = 0; i < N; ++i) {

            if (!(i & mask_a)) {

                uint64_t j = i | mask_a;

                cplx x = state[i];
                cplx y = state[j];

                state[i] = c * x - I * s * y;
                state[j] = -I * s * x + c * y;
            }
        }
    }

    else if (g->type == G_RZ) {

        cplx e0 =
            cexp(-I * g->theta / 2.0);

        cplx e1 =
            cexp(I * g->theta / 2.0);

        for (uint64_t i = 0; i < N; ++i) {

            state[i] *=
                (i & mask_a) ? e1 : e0;
        }
    }

    else if (g->type == G_CNOT) {

        uint64_t mask_b =
            UINT64_C(1) << g->q1;

        for (uint64_t i = 0; i < N; ++i) {

            if ((i & mask_a) && !(i & mask_b)) {

                uint64_t j = i | mask_b;

                cplx tmp = state[i];

                state[i] = state[j];
                state[j] = tmp;
            }
        }
    }
}

static void run_plain(cplx *state,
                      uint64_t N,
                      const Circuit *C)
{
    for (int i = 0; i < C->m; ++i) {

        apply_plain_gate(
            state, N, &C->g[i]
        );
    }
}

/* =========================================================
   METRICS
   ========================================================= */

static void calculate_metrics(const cplx *state,
                              uint64_t N,
                              double *norm,
                              double *z0)
{
    *norm = 0.0;
    *z0 = 0.0;

    for (uint64_t i = 0; i < N; ++i) {

        double p =
            creal(state[i] * conj(state[i]));

        *norm += p;

        if (i & 1)
            *z0 -= p;
        else
            *z0 += p;
    }
}

static double state_difference(const cplx *a,
                               const cplx *b,
                               uint64_t N)
{
    double max_error = 0.0;

    for (uint64_t i = 0; i < N; ++i) {

        double e = cabs(a[i] - b[i]);

        if (e > max_error)
            max_error = e;
    }

    return max_error;
}

/* =========================================================
   TIMING
   ========================================================= */

static double now_seconds(void)
{
    struct timespec ts;

    if (clock_gettime(
            CLOCK_MONOTONIC, &ts) != 0) {

        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }

    return (double)ts.tv_sec +
           (double)ts.tv_nsec * 1e-9;
}

/* =========================================================
   THREAD POOL DESTRUCTION
   ========================================================= */

static void thread_pool_destroy(ThreadPool *pool)
{
    pthread_mutex_lock(&pool->mutex);

    pool->stop = 1;

    pthread_cond_broadcast(
        &pool->work_available
    );

    pthread_mutex_unlock(&pool->mutex);

    for (int t = 0;
         t < pool->thread_count;
         ++t) {

        pthread_join(pool->threads[t], NULL);
    }

    pthread_cond_destroy(
        &pool->work_available
    );

    pthread_cond_destroy(
        &pool->work_completed
    );

    pthread_mutex_destroy(&pool->mutex);

    free(pool->threads);
    free(pool->contexts);

    pool->threads = NULL;
    pool->contexts = NULL;
}

/* =========================================================
   CLEANUP
   ========================================================= */

static void free_fused(FusedCircuit *F)
{
    for (int i = 0; i < F->count; ++i)
        free(F->ops[i].U);

    free(F->ops);

    F->ops = NULL;
    F->count = 0;
}

static void usage(const char *program)
{
    fprintf(stderr,
        "Usage: %s THREADS N LAYERS [validate]\n"
        "Example: %s 4 16 10 validate\n",
        program, program
    );
}

/* =========================================================
   MAIN
   ========================================================= */

int main(int argc, char **argv)
{
    if (argc < 4 || argc > 5) {

        usage(argv[0]);
        return EXIT_FAILURE;
    }

    int threads = atoi(argv[1]);
    int n = atoi(argv[2]);
    int layers = atoi(argv[3]);

    int validate = (
        argc == 5 &&
        strcmp(argv[4], "validate") == 0
    );

    if (threads < 1 ||
        n < 2 ||
        n > 30 ||
        layers < 1) {

        fprintf(stderr,
                "Invalid arguments.\n");

        usage(argv[0]);

        return EXIT_FAILURE;
    }

    uint64_t N = UINT64_C(1) << n;

    /* =====================================================
       1. BUILD CIRCUIT
       ===================================================== */

    Circuit C;
    build_random(&C, n, layers);

    /* =====================================================
       2. ALLOCATE STATEVECTOR
       ===================================================== */

    cplx *state = calloc(
        (size_t)N,
        sizeof(cplx)
    );

    if (!state) {

        fprintf(stderr,
                "Statevector allocation failed.\n");

        free(C.g);

        return EXIT_FAILURE;
    }

    state[0] = 1.0;

    /* =====================================================
       3. GREEDY FUSION GROUPING
       ===================================================== */

    double grouping_start = now_seconds();

    FusedCircuit F = fuse_circuit(&C);

    double grouping_time =
        now_seconds() - grouping_start;

    /* =====================================================
       4. OPTIONAL REFERENCE SIMULATION
       ===================================================== */

    cplx *reference = NULL;

    if (validate) {

        reference = calloc(
            (size_t)N,
            sizeof(cplx)
        );

        if (!reference) {

            fprintf(stderr,
                    "Validation allocation failed.\n");

            free(state);
            free_fused(&F);
            free(C.g);

            return EXIT_FAILURE;
        }

        reference[0] = 1.0;

        run_plain(reference, N, &C);
    }

    /* =====================================================
       5. INITIALIZE PERSISTENT THREAD POOL
       ===================================================== */

    ThreadPool pool;

    if (thread_pool_init(&pool, threads) != 0) {

        free(reference);
        free(state);
        free_fused(&F);
        free(C.g);

        return EXIT_FAILURE;
    }

    /* =====================================================
       6. PARALLEL FUSION CONSTRUCTION
       ===================================================== */

    double prep_start = now_seconds();

    build_fused_matrices_parallel(
        &F,
        &C,
        &pool
    );

    double prep_time =
        now_seconds() - prep_start;

    /* =====================================================
       7. PARALLEL TILED STATEVECTOR EXECUTION
       ===================================================== */

    double start = now_seconds();

    run_fused(
        state,
        N,
        n,
        &F,
        &pool
    );

    double elapsed =
        now_seconds() - start;

    /* =====================================================
       8. DESTROY THREAD POOL
       ===================================================== */

    thread_pool_destroy(&pool);

    /* =====================================================
       9. CALCULATE METRICS
       ===================================================== */

    double norm, z0;

    calculate_metrics(
        state, N, &norm, &z0
    );

    double fusion_ratio =
        F.count > 0 ?
        (double)C.m / F.count : 0.0;

    /* =====================================================
       10. REPORT RESULTS
       ===================================================== */

    printf(
        "FUSED n=%d layers=%d gates=%d ops=%d "
        "T=%d tile=%d max_fuse=%d "
        "grouping_time=%.9f s "
        "prep_time=%.9f s time=%.9f s "
        "norm=%.12f <Z0>=%.12f fusion_ratio=%.3f",
        n,
        layers,
        C.m,
        F.count,
        threads,
        TILE_SIZE,
        MAX_FUSE_QUBITS,
        grouping_time,
        prep_time,
        elapsed,
        norm,
        z0,
        fusion_ratio
    );

    if (validate) {

        double error = state_difference(
            state,
            reference,
            N
        );

        printf(
            " max_state_error=%.3e",
            error
        );

        if (error > 1e-10)
            printf(" VALIDATION_FAILED\n");
        else
            printf(" VALIDATION_OK\n");
    }
    else {
        printf("\n");
    }

    /* =====================================================
       11. CLEANUP
       ===================================================== */

    free(reference);
    free(state);
    free_fused(&F);
    free(C.g);

    return EXIT_SUCCESS;
}
