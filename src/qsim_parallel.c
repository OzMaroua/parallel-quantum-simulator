
/* qsim_parallel.c
 *
 * Parallel state-vector quantum simulator using pthreads.
 *
 * Parallelized operations:
 *   - Single-qubit gate applications
 *   - Two-qubit gate applications
 *
 * Sequential operations:
 *   - Circuit construction
 *   - Memory allocation
 *   - State initialization
 *   - Final reduction
 *   - Memory cleanup
 *
 * Scheduling strategies:
 *   static : fixed work partitioning
 *   mutex  : dynamic scheduling with a mutex-protected counter
 *   atomic : dynamic scheduling with an atomic counter
 *
 * Build (MinGW UCRT64):
 *   gcc -O3 -march=native -pthread -o build/par.exe src/qsim_parallel.c -lm
 *
 * Run:
 *   par.exe [threads=4] [schedule=static|mutex|atomic]
 *           [n=22] [layers=20] [chunk=4096]
 */

#define _GNU_SOURCE

#include <complex.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <malloc.h>
#define aligned_alloc(al, sz) _aligned_malloc((sz), (al))
#define aligned_free(p)       _aligned_free(p)
#else
#define aligned_free(p)       free(p)
#endif


/* =========================================================
   TYPES
   ========================================================= */

typedef double complex cplx;

typedef enum {
    G_H,
    G_RX,
    G_RZ,
    G_CNOT,
    G_CZ
} GateType;

typedef struct {
    GateType type;
    int t, c;
    cplx u[4];
} Gate;

typedef enum {
    S_STATIC,
    S_MUTEX,
    S_ATOMIC
} Sched;


/* =========================================================
   SHARED DATA
   ========================================================= */

typedef struct {

    cplx *s;
    size_t N;

    const Gate *g;
    int m;

    int T;
    Sched sched;
    size_t chunk;

    pthread_barrier_t bar;
    pthread_mutex_t mtx;

    size_t *counter;

    double t0, t1;

    /* Startup coordination: prevents barrier deadlock
       if a worker cannot be created. */

    pthread_mutex_t start_mtx;
    pthread_cond_t start_cond;

    int start_ready;
    int abort_start;

} Shared;


typedef struct {
    Shared *sh;
    int tid;
} Arg;


/* =========================================================
   GATE CONSTRUCTION (SEQUENTIAL)
   ========================================================= */

static void add_gate(
    Gate *g,
    int *m,
    GateType type,
    int t,
    int c,
    double th
) {

    Gate *x = &g[(*m)++];

    const double r = 1.0 / sqrt(2.0);
    const double co = cos(th / 2.0);
    const double si = sin(th / 2.0);

    x->type = type;
    x->t = t;
    x->c = c;

    switch (type) {

        case G_H:

            x->u[0] = r;
            x->u[1] = r;
            x->u[2] = r;
            x->u[3] = -r;

            break;

        case G_RX:

            x->u[0] = co;
            x->u[1] = -I * si;
            x->u[2] = -I * si;
            x->u[3] = co;

            break;

        case G_RZ:

            x->u[0] = cexp(-I * th / 2.0);
            x->u[1] = 0;
            x->u[2] = 0;
            x->u[3] = cexp(I * th / 2.0);

            break;

        default:

            break;
    }
}


/* H on every qubit, followed by layers of:
   RX on all qubits, RZ on all qubits, CNOT/CZ chain. */

static Gate *build_circuit(
    int n,
    int layers,
    int *m_out
) {

    size_t capacity =
        (size_t)n + (size_t)layers * (3 * (size_t)n);

    Gate *g = malloc(sizeof(Gate) * capacity);

    if (!g)
        return NULL;

    int m = 0;

    /* Initial Hadamard gates */

    for (int q = 0; q < n; q++) {

        add_gate(g, &m, G_H, q, 0, 0);
    }


    for (int l = 0; l < layers; l++) {

        /* RX gates */

        for (int q = 0; q < n; q++) {

            add_gate(
                g, &m,
                G_RX,
                q, 0,
                0.1 * (q + 1) + 0.01 * l
            );
        }


        /* RZ gates */

        for (int q = 0; q < n; q++) {

            add_gate(
                g, &m,
                G_RZ,
                q, 0,
                0.2 * (l + 1)
            );
        }


        /* Alternating CNOT/CZ chain */

        for (int q = 0; q + 1 < n; q++) {

            add_gate(
                g, &m,
                (q & 1) ? G_CZ : G_CNOT,
                q + 1,
                q,
                0
            );
        }
    }

    *m_out = m;

    return g;
}


/* =========================================================
   WORK SIZE
   ========================================================= */

static inline size_t gate_items(
    const Gate *g,
    size_t N
) {

    return (g->type >= G_CNOT)
        ? (N >> 2)
        : (N >> 1);
}


/* =========================================================
   APPLY A RANGE OF INDEPENDENT WORK ITEMS
   ========================================================= */

static void apply_range(
    cplx *restrict s,
    const Gate *g,
    size_t b,
    size_t e
) {

    /* -----------------------------------------------------
       Single-qubit gate
       ----------------------------------------------------- */

    if (g->type < G_CNOT) {

        const size_t bit =
            (size_t)1 << g->t;

        const size_t mask = bit - 1;

        const cplx u0 = g->u[0];
        const cplx u1 = g->u[1];
        const cplx u2 = g->u[2];
        const cplx u3 = g->u[3];

        for (size_t p = b; p < e; p++) {

            size_t i0 =
                ((p & ~mask) << 1) | (p & mask);

            size_t i1 = i0 | bit;

            cplx a = s[i0];
            cplx d = s[i1];

            s[i0] = u0 * a + u1 * d;
            s[i1] = u2 * a + u3 * d;
        }
    }

    /* -----------------------------------------------------
       Two-qubit gate: CNOT or CZ
       ----------------------------------------------------- */

    else {

        const int lo =
            g->c < g->t ? g->c : g->t;

        const int hi =
            g->c < g->t ? g->t : g->c;

        const size_t mlo =
            ((size_t)1 << lo) - 1;

        const size_t mhi =
            ((size_t)1 << hi) - 1;

        const size_t cb =
            (size_t)1 << g->c;

        const size_t tb =
            (size_t)1 << g->t;

        for (size_t p = b; p < e; p++) {

            size_t x =
                ((p & ~mlo) << 1) | (p & mlo);

            x =
                ((x & ~mhi) << 1) | (x & mhi);

            size_t i10 = x | cb;
            size_t i11 = x | cb | tb;

            if (g->type == G_CNOT) {

                cplx tmp = s[i10];

                s[i10] = s[i11];
                s[i11] = tmp;
            }

            else {

                s[i11] = -s[i11];
            }
        }
    }
}


/* =========================================================
   TIMING
   ========================================================= */

static double now(void) {

    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);

    return ts.tv_sec + ts.tv_nsec * 1e-9;
}


/* =========================================================
   WORKER FUNCTION
   ========================================================= */

static void *worker(void *p) {

    Arg *a = p;

    Shared *sh = a->sh;

    const int tid = a->tid;
    const int T = sh->T;

    const size_t N = sh->N;

    cplx *s = sh->s;


    /* -----------------------------------------------------
       Startup coordination
       ----------------------------------------------------- */

    pthread_mutex_lock(&sh->start_mtx);

    while (!sh->start_ready) {

        pthread_cond_wait(
            &sh->start_cond,
            &sh->start_mtx
        );
    }

    int abort = sh->abort_start;

    pthread_mutex_unlock(&sh->start_mtx);

    if (abort)
        return NULL;


    /* -----------------------------------------------------
       Synchronize before timed gate execution
       ----------------------------------------------------- */

    pthread_barrier_wait(&sh->bar);

    if (tid == 0) {

        sh->t0 = now();
    }


    /* -----------------------------------------------------
       Apply gates in circuit order
       ----------------------------------------------------- */

    for (int k = 0; k < sh->m; k++) {

        const Gate *gt = &sh->g[k];

        const size_t items =
            gate_items(gt, N);


        /* ================================================
           STATIC SCHEDULING
           ================================================ */

        if (sh->sched == S_STATIC) {

            size_t b =
                items * (size_t)tid / (size_t)T;

            size_t e =
                items * (size_t)(tid + 1) / (size_t)T;

            if (b < e) {

                apply_range(s, gt, b, e);
            }
        }


        /* ================================================
           DYNAMIC SCHEDULING: MUTEX OR ATOMIC
           ================================================ */

        else {

            const size_t ck = sh->chunk;

            for (;;) {

                size_t b;


                /* Mutex scheduling */

                if (sh->sched == S_MUTEX) {

                    pthread_mutex_lock(&sh->mtx);

                    b = sh->counter[k];

                    if (b < items) {

                        sh->counter[k] =
                            b + (items - b < ck
                                ? items - b : ck);
                    }

                    pthread_mutex_unlock(&sh->mtx);
                }


                /* Atomic scheduling */

                else {

                    b = __atomic_fetch_add(
                        &sh->counter[k],
                        ck,
                        __ATOMIC_RELAXED
                    );
                }


                if (b >= items)
                    break;

                size_t e =
                    b + (items - b < ck
                        ? items - b : ck);

                apply_range(s, gt, b, e);
            }
        }


        /* -------------------------------------------------
           Synchronization barrier

           All threads must finish gate k before any thread
           starts gate k+1.
           ------------------------------------------------- */

        pthread_barrier_wait(&sh->bar);
    }


    /* -----------------------------------------------------
       End of timed circuit execution
       ----------------------------------------------------- */

    if (tid == 0) {

        sh->t1 = now();
    }

    return NULL;
}


/* =========================================================
   STARTUP COORDINATION
   ========================================================= */

static void release_workers(
    Shared *sh,
    int abort
) {

    pthread_mutex_lock(&sh->start_mtx);

    sh->abort_start = abort;
    sh->start_ready = 1;

    pthread_cond_broadcast(&sh->start_cond);

    pthread_mutex_unlock(&sh->start_mtx);
}


/* =========================================================
   MAIN
   ========================================================= */

int main(int argc, char **argv) {

    int T =
        argc > 1 ? atoi(argv[1]) : 4;

    const char *sn =
        argc > 2 ? argv[2] : "static";

    int n =
        argc > 3 ? atoi(argv[3]) : 22;

    int layers =
        argc > 4 ? atoi(argv[4]) : 20;

    size_t chunk =
        argc > 5 ? (size_t)atol(argv[5]) : 4096;


    /* -----------------------------------------------------
       Input validation
       ----------------------------------------------------- */

    if (T < 1 || T > 256 ||
        n < 2 || n >= 31 ||
        layers < 0 ||
        chunk == 0) {

        fprintf(
            stderr,
            "Usage: %s [threads=4] "
            "[static|mutex|atomic] "
            "[n=22] [layers=20] [chunk=4096]\n",
            argv[0]
        );

        return 1;
    }


    Sched sc;

    if (strcmp(sn, "static") == 0) {

        sc = S_STATIC;
    }

    else if (strcmp(sn, "mutex") == 0) {

        sc = S_MUTEX;
    }

    else if (strcmp(sn, "atomic") == 0) {

        sc = S_ATOMIC;
    }

    else {

        fprintf(
            stderr,
            "Invalid scheduling strategy: %s\n",
            sn
        );

        return 1;
    }


    /* -----------------------------------------------------
       Build circuit (SEQUENTIAL)
       ----------------------------------------------------- */

    int m = 0;

    const size_t N = (size_t)1 << n;

    Gate *g = build_circuit(n, layers, &m);

    if (!g) {

        fprintf(stderr, "Circuit allocation failed\n");

        return 1;
    }


    /* -----------------------------------------------------
       Initialize shared data
       ----------------------------------------------------- */

    Shared sh;

    memset(&sh, 0, sizeof(sh));

    sh.N = N;
    sh.g = g;
    sh.m = m;
    sh.T = T;
    sh.sched = sc;
    sh.chunk = chunk;


    /* -----------------------------------------------------
       Allocate memory (SEQUENTIAL)
       ----------------------------------------------------- */

    sh.s = aligned_alloc(
        64,
        N * sizeof(cplx)
    );

    sh.counter = calloc(
        (size_t)m,
        sizeof(size_t)
    );

    pthread_t *th =
        malloc(sizeof(pthread_t) * (size_t)T);

    Arg *ar =
        malloc(sizeof(Arg) * (size_t)T);


    if (!sh.s || !sh.counter || !th || !ar) {

        fprintf(stderr, "Memory allocation failed\n");

        aligned_free(sh.s);

        free(sh.counter);
        free(th);
        free(ar);
        free(g);

        return 1;
    }


    /* -----------------------------------------------------
       State initialization (SEQUENTIAL)
       ----------------------------------------------------- */

    for (size_t i = 0; i < N; i++) {

        sh.s[i] = 0.0;
    }

    sh.s[0] = 1.0;


    /* -----------------------------------------------------
       Initialize synchronization objects
       ----------------------------------------------------- */

    if (pthread_barrier_init(
            &sh.bar, NULL, (unsigned)T) != 0) {

        fprintf(stderr, "Barrier initialization failed\n");

        aligned_free(sh.s);
        free(sh.counter);
        free(th);
        free(ar);
        free(g);

        return 1;
    }


    if (pthread_mutex_init(&sh.mtx, NULL) != 0) {

        fprintf(stderr, "Mutex initialization failed\n");

        pthread_barrier_destroy(&sh.bar);

        aligned_free(sh.s);
        free(sh.counter);
        free(th);
        free(ar);
        free(g);

        return 1;
    }


    if (pthread_mutex_init(&sh.start_mtx, NULL) != 0) {

        fprintf(stderr, "Startup mutex initialization failed\n");

        pthread_mutex_destroy(&sh.mtx);
        pthread_barrier_destroy(&sh.bar);

        aligned_free(sh.s);
        free(sh.counter);
        free(th);
        free(ar);
        free(g);

        return 1;
    }


    if (pthread_cond_init(&sh.start_cond, NULL) != 0) {

        fprintf(stderr, "Startup condition initialization failed\n");

        pthread_mutex_destroy(&sh.start_mtx);
        pthread_mutex_destroy(&sh.mtx);
        pthread_barrier_destroy(&sh.bar);

        aligned_free(sh.s);
        free(sh.counter);
        free(th);
        free(ar);
        free(g);

        return 1;
    }


    /* -----------------------------------------------------
       Create persistent worker threads
       ----------------------------------------------------- */

    int created = 0;
    int creation_failed = 0;

    for (int i = 0; i < T; i++) {

        ar[i].sh = &sh;
        ar[i].tid = i;
    }


    /* Thread 0 is executed by the main thread.
       Threads 1 ... T-1 are created with pthread_create. */

    for (int i = 1; i < T; i++) {

        int rc = pthread_create(
            &th[i],
            NULL,
            worker,
            &ar[i]
        );

        if (rc != 0) {

            fprintf(
                stderr,
                "pthread_create failed for thread %d: %s\n",
                i,
                strerror(rc)
            );

            creation_failed = 1;

            break;
        }

        created++;
    }


    /* -----------------------------------------------------
       Release workers only when all threads were created.

       This prevents deadlock at the T-participant barrier.
       ----------------------------------------------------- */

    if (creation_failed) {

        release_workers(&sh, 1);

        for (int i = 1; i <= created; i++) {

            pthread_join(th[i], NULL);
        }

        pthread_cond_destroy(&sh.start_cond);
        pthread_mutex_destroy(&sh.start_mtx);

        pthread_mutex_destroy(&sh.mtx);
        pthread_barrier_destroy(&sh.bar);

        aligned_free(sh.s);

        free(sh.counter);
        free(th);
        free(ar);
        free(g);

        return 1;
    }


    /* -----------------------------------------------------
       Start computation
       ----------------------------------------------------- */

    release_workers(&sh, 0);

    /* Main thread acts as worker 0. */

    worker(&ar[0]);


    /* Wait for all other workers. */

    for (int i = 1; i < T; i++) {

        int rc = pthread_join(th[i], NULL);

        if (rc != 0) {

            fprintf(
                stderr,
                "pthread_join failed: %s\n",
                strerror(rc)
            );
        }
    }


    /* -----------------------------------------------------
       Final reduction (SEQUENTIAL)
       ----------------------------------------------------- */

    double nrm = 0.0;
    double z = 0.0;

    for (size_t i = 0; i < N; i++) {

        double re = creal(sh.s[i]);
        double im = cimag(sh.s[i]);

        double p = re * re + im * im;

        nrm += p;

        z += (i & 1) ? -p : p;
    }


    /* -----------------------------------------------------
       Display results
       ----------------------------------------------------- */

    printf(
        "PAR  n=%d layers=%d gates=%d  "
        "T=%d sched=%s  "
        "time=%.3f s  norm=%.12f  <Z0>=%.12f\n",

        n,
        layers,
        m,
        T,
        sn,
        sh.t1 - sh.t0,
        nrm,
        z
    );


    /* -----------------------------------------------------
       Cleanup (SEQUENTIAL)
       ----------------------------------------------------- */

    pthread_cond_destroy(&sh.start_cond);
    pthread_mutex_destroy(&sh.start_mtx);

    pthread_mutex_destroy(&sh.mtx);
    pthread_barrier_destroy(&sh.bar);

    aligned_free(sh.s);

    free(sh.counter);
    free(th);
    free(ar);
    free(g);

    return 0;
}
