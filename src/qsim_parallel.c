/*
 * qsim_parallel.c - Statevector quantum circuit simulator, PARALLEL version
 *
 * Gates     : H X Y Z RX RY RZ (single-qubit), CNOT CZ (two-qubit)
 * Schedules : static  - contiguous equal chunks per thread
 *             mutex   - dynamic chunks, shared counter protected by a mutex
 *             atomic  - dynamic chunks, shared counter via atomic fetch-add
 * Threads   : persistent workers (created once per run), one
 *             pthread_barrier_t wait after every op. Thread 0 = main.
 * Reduction : norm and <Z_q> through per-thread partial sums (cache-line
 *             padded; compile with -DNO_PAD to see false sharing) or
 *             through a mutex-protected global accumulator.
 * Fusion (-f K) and cache blocking (-B b) work as in qsim_seq.c, but here
 * they also reduce the number of barriers. Fused-matrix construction and
 * the validation diff use OpenMP loops.
 *
 * A small single-threaded run_seq() is kept only as the reference for
 * speedup / efficiency and for validation. For a pure sequential program
 * use qsim_seq.c.
 *
 * Build : gcc -O3 -march=native -fopenmp -pthread qsim_parallel.c -o qsim_parallel -lm
 * Run   : ./qsim_parallel -h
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
#include <unistd.h>
#ifdef _WIN32
#include <getopt.h>
#include <malloc.h>
#define aligned_alloc(al, sz) _aligned_malloc((sz), (al))
#define aligned_free(p)       _aligned_free(p)
#else
#define aligned_free(p)       free(p)
#endif

typedef double complex cplx;

/* ------------------------------------------------------------------ */
/* Gates                                                               */
/* ------------------------------------------------------------------ */
typedef enum { G_H, G_X, G_Y, G_Z, G_RX, G_RY, G_RZ, G_CNOT, G_CZ } GateType;

typedef struct {
    GateType type;
    int t;        /* target qubit              */
    int c;        /* control qubit (2q gates)  */
    double theta; /* rotation angle            */
    cplx u[4];    /* 2x2 matrix, row-major (single-qubit gates) */
} Gate;

static void make_matrix(Gate *g)
{
    const double r = 1.0 / sqrt(2.0);
    const double c = cos(g->theta / 2), s = sin(g->theta / 2);
    switch (g->type) {
    case G_H:  g->u[0] = r;  g->u[1] = r;  g->u[2] = r;  g->u[3] = -r; break;
    case G_X:  g->u[0] = 0;  g->u[1] = 1;  g->u[2] = 1;  g->u[3] = 0;  break;
    case G_Y:  g->u[0] = 0;  g->u[1] = -I; g->u[2] = I;  g->u[3] = 0;  break;
    case G_Z:  g->u[0] = 1;  g->u[1] = 0;  g->u[2] = 0;  g->u[3] = -1; break;
    case G_RX: g->u[0] = c;  g->u[1] = -I * s; g->u[2] = -I * s; g->u[3] = c; break;
    case G_RY: g->u[0] = c;  g->u[1] = -s; g->u[2] = s;  g->u[3] = c;  break;
    case G_RZ: g->u[0] = cexp(-I * g->theta / 2); g->u[1] = 0;
               g->u[2] = 0;  g->u[3] = cexp(I * g->theta / 2); break;
    default: break;
    }
}

/* independent work items per gate: 1q = N/2 pairs, 2q = N/4 quadruples */
static inline size_t gate_items(const Gate *g, size_t N)
{
    return (g->type == G_CNOT || g->type == G_CZ) ? (N >> 2) : (N >> 1);
}

/* Apply work items [b, e) of gate g. Items never overlap, so threads on
 * disjoint ranges need no locking. */
static void apply_range(cplx *restrict s, const Gate *g, size_t b, size_t e)
{
    if (g->type < G_CNOT) {
        const int t = g->t;
        const size_t bit = (size_t)1 << t, mask = bit - 1;
        const cplx u0 = g->u[0], u1 = g->u[1], u2 = g->u[2], u3 = g->u[3];
        for (size_t p = b; p < e; p++) {
            size_t i0 = ((p & ~mask) << 1) | (p & mask); /* bit t = 0 */
            size_t i1 = i0 | bit;                        /* bit t = 1 */
            cplx a = s[i0], d = s[i1];
            s[i0] = u0 * a + u1 * d;
            s[i1] = u2 * a + u3 * d;
        }
    } else {
        const int lo = g->c < g->t ? g->c : g->t;
        const int hi = g->c < g->t ? g->t : g->c;
        const size_t mlo = ((size_t)1 << lo) - 1, mhi = ((size_t)1 << hi) - 1;
        const size_t cb = (size_t)1 << g->c, tb = (size_t)1 << g->t;
        for (size_t p = b; p < e; p++) {
            size_t x = ((p & ~mlo) << 1) | (p & mlo);  /* insert 0 at lo */
            x = ((x & ~mhi) << 1) | (x & mhi);         /* insert 0 at hi */
            size_t i10 = x | cb;                       /* control=1,target=0 */
            size_t i11 = x | cb | tb;                  /* control=1,target=1 */
            if (g->type == G_CNOT) {
                cplx tmp = s[i10]; s[i10] = s[i11]; s[i11] = tmp;
            } else { /* CZ */
                s[i11] = -s[i11];
            }
        }
    }
}

/* partial norm and <Z_zq> over amplitudes [b, e) */
static void local_reduce(const cplx *s, size_t b, size_t e, int zq,
                         double *nrm, double *z)
{
    double a = 0, zz = 0;
    for (size_t i = b; i < e; i++) {
        double p = creal(s[i]) * creal(s[i]) + cimag(s[i]) * cimag(s[i]);
        a += p;
        zz += ((i >> zq) & 1) ? -p : p;
    }
    *nrm = a; *z = zz;
}

/* ------------------------------------------------------------------ */
/* Circuits                                                            */
/* ------------------------------------------------------------------ */
typedef struct { Gate *g; int m, cap; } Circuit;

static void add_gate(Circuit *C, GateType type, int t, int c, double theta)
{
    if (C->m == C->cap) {
        C->cap = C->cap ? 2 * C->cap : 1024;
        C->g = realloc(C->g, (size_t)C->cap * sizeof(Gate));
        if (!C->g) { perror("realloc"); exit(1); }
    }
    Gate *g = &C->g[C->m++];
    g->type = type; g->t = t; g->c = c; g->theta = theta;
    make_matrix(g);
}

static uint64_t rng_state = 88172645463325252ULL;
static uint64_t rnd(void) /* splitmix64: deterministic across runs */
{
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double rnd01(void) { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }

static void build_ghz(Circuit *C, int n)
{
    add_gate(C, G_H, 0, 0, 0);
    for (int i = 0; i + 1 < n; i++) add_gate(C, G_CNOT, i + 1, i, 0);
}

static void build_random(Circuit *C, int n, int depth, const char *topo)
{
    static const GateType one[] = { G_H, G_X, G_Y, G_Z, G_RX, G_RY, G_RZ };
    for (int l = 0; l < depth; l++) {
        for (int q = 0; q < n; q++)
            add_gate(C, one[rnd() % 7], q, 0, 2.0 * M_PI * rnd01());
        if (!strcmp(topo, "all")) {
            for (int k = 0; k < n; k++) {
                int a = (int)(rnd() % n), b = (int)(rnd() % n);
                if (a == b) b = (b + 1) % n;
                add_gate(C, (k & 1) ? G_CZ : G_CNOT, b, a, 0);
            }
        } else {
            for (int q = 0; q + 1 < n; q++)
                add_gate(C, (q & 1) ? G_CZ : G_CNOT, q + 1, q, 0);
            if (!strcmp(topo, "circular") && n > 2)
                add_gate(C, G_CNOT, 0, n - 1, 0);
        }
    }
}

static void build_target(Circuit *C, int d, int q)
{
    for (int k = 0; k < d; k++) add_gate(C, G_RX, q, 0, 0.1 * (k + 1));
}

/* ------------------------------------------------------------------ */
/* Operations: a plain gate, a fused block, or a cache-blocked run     */
/* ------------------------------------------------------------------ */
#define MAXK 6
#define MAXD (1 << MAXK)

typedef struct {
    int k;                     /* 0 = plain, >0 = #fused qubits, -1 = blocked run */
    Gate g;
    Gate *run; int nrun; int bbits;
    size_t mask[MAXK];
    size_t off[MAXD];
    double *Tr, *Ti;           /* D*D, column-major */
} Op;

static void *abuf(size_t bytes)
{
    bytes = (bytes + 63) & ~(size_t)63;
    void *p = aligned_alloc(64, bytes);
    if (!p) { perror("alloc"); exit(1); }
    return p;
}

static inline size_t op_items(const Op *o, size_t N)
{
    if (o->k < 0) return N >> o->bbits;
    return o->k ? (N >> o->k) : gate_items(&o->g, N);
}

static void apply_fused_range(cplx *restrict s, const Op *op, size_t b, size_t e)
{
    const int k = op->k, D = 1 << k;
    double vr[MAXD], vi[MAXD], orr[MAXD], oi[MAXD];
    for (size_t p = b; p < e; p++) {
        size_t x = p;
        for (int j = 0; j < k; j++)
            x = ((x & ~op->mask[j]) << 1) | (x & op->mask[j]);
        for (int a = 0; a < D; a++) {
            const cplx z = s[x + op->off[a]];
            vr[a] = creal(z); vi[a] = cimag(z); orr[a] = 0; oi[a] = 0;
        }
        for (int c = 0; c < D; c++) {
            const double ar = vr[c], ai = vi[c];
            const double *restrict tr = op->Tr + (size_t)c * D;
            const double *restrict ti = op->Ti + (size_t)c * D;
            for (int r = 0; r < D; r++) {
                orr[r] += tr[r] * ar - ti[r] * ai;
                oi[r]  += tr[r] * ai + ti[r] * ar;
            }
        }
        for (int a = 0; a < D; a++) {
            double *z = (double *)&s[x + op->off[a]];
            z[0] = orr[a]; z[1] = oi[a];
        }
    }
}

static void apply_run_blocks(cplx *restrict s, const Op *o, size_t b, size_t e)
{
    const size_t B = (size_t)1 << o->bbits;
    for (size_t blk = b; blk < e; blk++) {
        cplx *base = s + blk * B;
        for (int i = 0; i < o->nrun; i++)
            apply_range(base, &o->run[i], 0, gate_items(&o->run[i], B));
    }
}

static inline void apply_op(cplx *restrict s, const Op *o, size_t b, size_t e)
{
    if (o->k < 0)      apply_run_blocks(s, o, b, e);
    else if (o->k > 0) apply_fused_range(s, o, b, e);
    else               apply_range(s, &o->g, b, e);
}

/* ------------------------------------------------------------------ */
/* Gate fusion                                                         */
/* ------------------------------------------------------------------ */
static int qadd(int *Q, int nq, int q)
{
    for (int i = 0; i < nq; i++) if (Q[i] == q) return nq;
    Q[nq] = q;
    return nq + 1;
}

static Op build_fused(const Gate *gs, int cnt, const int *Qin, int nq)
{
    Op op;
    memset(&op, 0, sizeof op);
    int Q[MAXK];
    for (int i = 0; i < nq; i++) Q[i] = Qin[i];
    for (int i = 1; i < nq; i++) {
        int v = Q[i], j = i - 1;
        while (j >= 0 && Q[j] > v) { Q[j + 1] = Q[j]; j--; }
        Q[j + 1] = v;
    }
    const int k = nq, D = 1 << k;
    op.k = k;
    for (int j = 0; j < k; j++) op.mask[j] = ((size_t)1 << Q[j]) - 1;
    for (int a = 0; a < D; a++) {
        size_t o = 0;
        for (int j = 0; j < k; j++) if ((a >> j) & 1) o |= (size_t)1 << Q[j];
        op.off[a] = o;
    }
    cplx *M = abuf((size_t)D * D * sizeof(cplx));
    memset(M, 0, (size_t)D * D * sizeof(cplx));
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < D; c++) M[(size_t)c * D + c] = 1;
    for (int i = 0; i < cnt; i++) {
        Gate lg = gs[i];
        for (int j = 0; j < k; j++) {
            if (gs[i].t == Q[j]) lg.t = j;
            if (gs[i].type >= G_CNOT && gs[i].c == Q[j]) lg.c = j;
        }
        const size_t items = gate_items(&lg, (size_t)D);
        /* each column is a separate small statevector: race-free */
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < D; c++)
            apply_range(M + (size_t)c * D, &lg, 0, items);
    }
    op.Tr = abuf((size_t)D * D * sizeof(double));
    op.Ti = abuf((size_t)D * D * sizeof(double));
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < (size_t)D * D; i++) {
        op.Tr[i] = creal(M[i]);
        op.Ti[i] = cimag(M[i]);
    }
    aligned_free(M);
    return op;
}

static Op *plain_ops(const Circuit *C)
{
    Op *ops = calloc((size_t)C->m + 1, sizeof(Op));
    if (!ops) { perror("calloc"); exit(1); }
    for (int i = 0; i < C->m; i++) ops[i].g = C->g[i];
    return ops;
}

static void flush_group(Op *ops, int *no, const Gate *gs, int cnt, const int *Q, int nq)
{
    if (cnt <= 0) return;
    if (cnt == 1) { memset(&ops[*no], 0, sizeof(Op)); ops[*no].g = gs[0]; }
    else          ops[*no] = build_fused(gs, cnt, Q, nq);
    (*no)++;
}

static Op *fuse_circuit(const Circuit *C, int kmax, int *nops)
{
    Op *ops = calloc((size_t)C->m + 1, sizeof(Op));
    if (!ops) { perror("calloc"); exit(1); }
    int no = 0, Q[MAXK + 2], nq = 0, start = 0;
    for (int i = 0; i < C->m; i++) {
        const Gate *g = &C->g[i];
        int tmp[MAXK + 2], nt = nq;
        memcpy(tmp, Q, sizeof tmp);
        nt = qadd(tmp, nt, g->t);
        if (g->type >= G_CNOT) nt = qadd(tmp, nt, g->c);
        if (nt > kmax) {
            flush_group(ops, &no, C->g + start, i - start, Q, nq);
            nq = qadd(Q, 0, g->t);
            if (g->type >= G_CNOT) nq = qadd(Q, nq, g->c);
            start = i;
        } else {
            memcpy(Q, tmp, sizeof Q);
            nq = nt;
        }
    }
    flush_group(ops, &no, C->g + start, C->m - start, Q, nq);
    *nops = no;
    return ops;
}

/* ------------------------------------------------------------------ */
/* Cache blocking                                                      */
/* ------------------------------------------------------------------ */
static Op *block_circuit(const Circuit *C, int bbits, int *nops)
{
    Op *ops = calloc((size_t)C->m + 1, sizeof(Op));
    if (!ops) { perror("calloc"); exit(1); }
    int no = 0, i = 0;
    while (i < C->m) {
        int j = i;
        while (j < C->m && C->g[j].t < bbits &&
               (C->g[j].type < G_CNOT || C->g[j].c < bbits)) j++;
        if (j - i >= 2) {
            ops[no].k = -1; ops[no].bbits = bbits; ops[no].nrun = j - i;
            ops[no].run = malloc(sizeof(Gate) * (size_t)(j - i));
            if (!ops[no].run) { perror("malloc"); exit(1); }
            memcpy(ops[no].run, C->g + i, sizeof(Gate) * (size_t)(j - i));
            no++; i = j;
        } else {
            ops[no++].g = C->g[i]; i++;
        }
    }
    *nops = no;
    return ops;
}

static void free_ops(Op *ops, int m)
{
    for (int i = 0; i < m; i++) {
        if (ops[i].k > 0) { aligned_free(ops[i].Tr); aligned_free(ops[i].Ti); }
        if (ops[i].k < 0) free(ops[i].run);
    }
    free(ops);
}

static void op_cost(const Op *o, size_t N, double *flops, double *bytes)
{
    if (o->k < 0) {
        for (int i = 0; i < o->nrun; i++)
            if (o->run[i].type < G_CNOT) *flops += 14.0 * (double)N;
        *bytes += 32.0 * (double)N;
    } else if (o->k) { *flops += 8.0 * (double)(1 << o->k) * (double)N; *bytes += 32.0 * (double)N; }
    else if (o->g.type < G_CNOT) { *flops += 14.0 * (double)N; *bytes += 32.0 * (double)N; }
    else { *bytes += 16.0 * (double)N; }
}

/* ------------------------------------------------------------------ */
/* Timing + single-thread reference (for speedup and validation only)  */
/* ------------------------------------------------------------------ */
static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct { double t_circ, t_red, norm, z; } Result;

static Result run_seq(cplx *s, size_t N, const Op *ops, int m, int zq)
{
    Result r;
    for (size_t i = 0; i < N; i++) s[i] = 0;
    s[0] = 1;
    double t0 = now();
    for (int g = 0; g < m; g++) apply_op(s, &ops[g], 0, op_items(&ops[g], N));
    double t1 = now();
    local_reduce(s, 0, N, zq, &r.norm, &r.z);
    double t2 = now();
    r.t_circ = t1 - t0; r.t_red = t2 - t1;
    return r;
}

/* ------------------------------------------------------------------ */
/* Parallel version (persistent workers + barrier per op)              */
/* ------------------------------------------------------------------ */
typedef enum { S_STATIC, S_DYN_MUTEX, S_DYN_ATOMIC } Sched;
typedef enum { RED_PARTIAL, RED_MUTEX } Reduce;

#ifdef NO_PAD
typedef struct { double norm, z; } Partial;                 /* false sharing */
#else
typedef struct { double norm, z; char pad[48]; } Partial;   /* 64-byte slot  */
#endif

typedef struct {
    cplx *state; size_t N;
    const Op *ops; int m;
    int T, zq;
    Sched sched; Reduce red; size_t chunk;
    pthread_barrier_t bar;
    pthread_mutex_t mtx;      /* dynamic counter + mutex reduction */
    size_t *counters;         /* one dynamic counter per op (no reset race) */
    Partial *partial;
    double norm, z;           /* mutex-reduction accumulators */
    double t0, t1, t2;
} Shared;

typedef struct { Shared *sh; int tid; } Arg;

static void *worker(void *p)
{
    Arg *a = p;
    Shared *sh = a->sh;
    const int tid = a->tid, T = sh->T;
    const size_t N = sh->N;
    cplx *s = sh->state;

    /* static slice of the state owned by this thread (init + reduction) */
    size_t sc = (N + T - 1) / T, sb = (size_t)tid * sc, se = sb + sc;
    if (sb > N) sb = N;
    if (se > N) se = N;

    /* first-touch initialisation: pages land near the thread that uses them */
    for (size_t i = sb; i < se; i++) s[i] = 0;
    if (tid == 0) s[0] = 1;

    pthread_barrier_wait(&sh->bar);              /* start line */
    if (tid == 0) sh->t0 = now();

    for (int g = 0; g < sh->m; g++) {
        const Op *gt = &sh->ops[g];
        const size_t items = op_items(gt, N);

        if (sh->sched == S_STATIC) {
            size_t ch = (items + T - 1) / T, b = (size_t)tid * ch, e = b + ch;
            if (e > items) e = items;
            if (b < e) apply_op(s, gt, b, e);
        } else {
            const size_t ck = sh->chunk;
            for (;;) {
                size_t b;
                if (sh->sched == S_DYN_MUTEX) {
                    pthread_mutex_lock(&sh->mtx);
                    b = sh->counters[g];
                    sh->counters[g] = b + ck;
                    pthread_mutex_unlock(&sh->mtx);
                } else {
                    b = __atomic_fetch_add(&sh->counters[g], ck, __ATOMIC_RELAXED);
                }
                if (b >= items) break;
                size_t e = b + ck;
                if (e > items) e = items;
                apply_op(s, gt, b, e);
            }
        }
        pthread_barrier_wait(&sh->bar);          /* op g+1 needs op g done */
    }
    if (tid == 0) sh->t1 = now();

    /* reduction of norm and <Z_zq> */
    double ln, lz;
    local_reduce(s, sb, se, sh->zq, &ln, &lz);
    if (sh->red == RED_MUTEX) {
        pthread_mutex_lock(&sh->mtx);
        sh->norm += ln; sh->z += lz;
        pthread_mutex_unlock(&sh->mtx);
        pthread_barrier_wait(&sh->bar);
    } else {
        sh->partial[tid].norm = ln; sh->partial[tid].z = lz;
        pthread_barrier_wait(&sh->bar);
        if (tid == 0) {
            double n2 = 0, z2 = 0;
            for (int i = 0; i < T; i++) { n2 += sh->partial[i].norm; z2 += sh->partial[i].z; }
            sh->norm = n2; sh->z = z2;
        }
    }
    if (tid == 0) sh->t2 = now();
    return NULL;
}

static Result run_parallel(cplx *s, size_t N, const Op *ops, int m, int T,
                           Sched sched, size_t chunk, Reduce red, int zq)
{
    Shared sh;
    memset(&sh, 0, sizeof sh);
    sh.state = s; sh.N = N; sh.ops = ops; sh.m = m; sh.T = T; sh.zq = zq;
    sh.sched = sched; sh.red = red; sh.chunk = chunk ? chunk : 4096;
    sh.counters = calloc((size_t)m + 1, sizeof(size_t));
    sh.partial = aligned_alloc(64, sizeof(Partial) * (size_t)((T + 3) & ~3));
    if (!sh.counters || !sh.partial) { perror("alloc"); exit(1); }
    memset(sh.partial, 0, sizeof(Partial) * (size_t)((T + 3) & ~3));
    pthread_barrier_init(&sh.bar, NULL, (unsigned)T);
    pthread_mutex_init(&sh.mtx, NULL);

    pthread_t *th = malloc(sizeof(pthread_t) * (size_t)T);
    Arg *args = malloc(sizeof(Arg) * (size_t)T);
    for (int i = 0; i < T; i++) { args[i].sh = &sh; args[i].tid = i; }
    for (int i = 1; i < T; i++)
        if (pthread_create(&th[i], NULL, worker, &args[i])) { perror("pthread_create"); exit(1); }
    worker(&args[0]);                            /* main thread is worker 0 */
    for (int i = 1; i < T; i++) pthread_join(th[i], NULL);

    Result r = { sh.t1 - sh.t0, sh.t2 - sh.t1, sh.norm, sh.z };
    pthread_barrier_destroy(&sh.bar);
    pthread_mutex_destroy(&sh.mtx);
    free(sh.counters); aligned_free(sh.partial); free(th); free(args);
    return r;
}

/* ------------------------------------------------------------------ */
/* Driver                                                              */
/* ------------------------------------------------------------------ */
static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static double median(double *v, int n) { qsort(v, (size_t)n, sizeof(double), cmp_d); return v[n / 2]; }

static const char *sched_name(Sched s)
{
    return s == S_STATIC ? "static" : s == S_DYN_MUTEX ? "mutex" : "atomic";
}

static double max_diff(const cplx *a, const cplx *b, size_t N)
{
    double d = 0;
    #pragma omp parallel for reduction(max:d) schedule(static)
    for (size_t i = 0; i < N; i++) {
        double x = cabs(a[i] - b[i]);
        if (x > d) d = x;
    }
    return d;
}

static void usage(void)
{
    puts("usage: qsim_parallel [options]\n"
         "  -n N   qubits (default 20)            -d D  depth / #gates (default 20)\n"
         "  -t T   threads (default 4)            -s S  static|mutex|atomic (default static)\n"
         "  -c C   ghz|random|target (random)     -T X  linear|circular|all (linear)\n"
         "  -q Q   target qubit for -c target     -k K  dynamic chunk, work items (4096)\n"
         "  -r R   repetitions, median (5)        -R M  partial|mutex reduction (partial)\n"
         "  -f K   gate-fusion width 1..6 (default 1 = off)\n"
         "  -B b   cache blocking: block = 2^b amplitudes (default 0 = off; try 13..15)\n"
         "  -b 0/1 also time sequential baselines (1)\n"
         "  -S s   RNG seed                       -V    validate (fusion + parallel)\n"
         "  -H     print CSV header");
}

int main(int argc, char **argv)
{
    int n = 20, depth = 20, T = 4, reps = 5, tq = 0, baseline = 1, validate = 0, fuse = 1, bblk = 0;
    size_t chunk = 4096;
    Sched sched = S_STATIC; Reduce red = RED_PARTIAL;
    const char *circ = "random", *topo = "linear";
    int opt;
    while ((opt = getopt(argc, argv, "n:d:t:s:c:T:q:k:r:R:b:f:B:S:VHh")) != -1) {
        switch (opt) {
        case 'n': n = atoi(optarg); break;
        case 'd': depth = atoi(optarg); break;
        case 't': T = atoi(optarg); break;
        case 's': sched = !strcmp(optarg, "static") ? S_STATIC
                        : !strcmp(optarg, "mutex") ? S_DYN_MUTEX : S_DYN_ATOMIC; break;
        case 'c': circ = optarg; break;
        case 'T': topo = optarg; break;
        case 'q': tq = atoi(optarg); break;
        case 'k': chunk = (size_t)atol(optarg); break;
        case 'r': reps = atoi(optarg); break;
        case 'R': red = !strcmp(optarg, "mutex") ? RED_MUTEX : RED_PARTIAL; break;
        case 'b': baseline = atoi(optarg); break;
        case 'f': fuse = atoi(optarg); break;
        case 'B': bblk = atoi(optarg); break;
        case 'S': rng_state = (uint64_t)atoll(optarg); break;
        case 'V': validate = 1; break;
        case 'H': puts("circuit,n,depth,topology,gates,sched,threads,chunk,reduce,"
                       "circ_ms,red_ms,speedup,efficiency,norm_err,"
                       "fuse,block_bits,ops,ai_flop_per_byte,gflops,abs_speedup"); return 0;
        default: usage(); return 0;
        }
    }
    if (n < 2 || n > 30 || T < 1 || reps < 1 || tq < 0 || tq >= n || fuse < 1 || fuse > MAXK || bblk < 0 || bblk > n) {
        usage(); return 1;
    }
    if (fuse > n) fuse = n;

    Circuit C = { 0 };
    if (!strcmp(circ, "ghz")) build_ghz(&C, n);
    else if (!strcmp(circ, "target")) build_target(&C, depth, tq);
    else build_random(&C, n, depth, topo);

    const size_t N = (size_t)1 << n;
    cplx *s = aligned_alloc(64, N * sizeof(cplx));
    if (!s) { fprintf(stderr, "cannot allocate %.1f MB\n", N * sizeof(cplx) / 1e6); return 1; }
    const int zq = 0;

    Op *ops_plain = plain_ops(&C);
    int mf = C.m;
    Op *ops = ops_plain;
    if (fuse >= 2) ops = fuse_circuit(&C, fuse, &mf);
    else if (bblk >= 2) ops = block_circuit(&C, bblk, &mf);

    if (validate) {
        cplx *ref = aligned_alloc(64, N * sizeof(cplx));
        cplx *ref2 = aligned_alloc(64, N * sizeof(cplx));
        if (!ref || !ref2) { fprintf(stderr, "alloc failed\n"); return 1; }
        Result rs = run_seq(ref, N, ops_plain, C.m, zq);
        printf("sequential (unfused): gates=%d norm=%.15f <Z0>=%.6f\n", C.m, rs.norm, rs.z);
        if (!strcmp(circ, "ghz"))
            printf("GHZ check: |a0|^2=%.12f |a_last|^2=%.12f (expect 0.5, 0.5)\n",
                   pow(cabs(ref[0]), 2), pow(cabs(ref[N - 1]), 2));
        int fails = 0;

        for (int kf = 2; kf <= MAXK && kf <= n; kf++) {
            int mk;
            Op *ok_ops = fuse_circuit(&C, kf, &mk);
            Result r = run_seq(s, N, ok_ops, mk, zq);
            double d = max_diff(ref, s, N);
            int ok = d < 1e-10 && fabs(r.norm - 1) < 1e-9 && fabs(r.z - rs.z) < 1e-9;
            if (!ok) fails++;
            printf("fusion K=%d ops=%-5d (from %d gates) max|diff|=%.2e norm=%.12f  %s\n",
                   kf, mk, C.m, d, r.norm, ok ? "PASS" : "FAIL");
            free_ops(ok_ops, mk);
        }
        for (int bb = 2; bb <= n; bb += (n > 8 ? 3 : 1)) {
            int mk;
            Op *ok_ops = block_circuit(&C, bb, &mk);
            Result r = run_seq(s, N, ok_ops, mk, zq);
            double d = max_diff(ref, s, N);
            int ok = d < 1e-10 && fabs(r.norm - 1) < 1e-9 && fabs(r.z - rs.z) < 1e-9;
            if (!ok) fails++;
            printf("blocking b=%-2d ops=%-5d (from %d gates) max|diff|=%.2e  %s\n",
                   bb, mk, C.m, d, ok ? "PASS" : "FAIL");
            free_ops(ok_ops, mk);
        }

        /* parallel correctness on the op list selected with -f / -B */
        Result rf = run_seq(ref2, N, ops, mf, zq);
        printf("parallel checks use fuse=%d block=%d (%d ops)\n", fuse, bblk, mf);
        const int tlist[] = { 1, 2, 3, 4, T };
        const Sched slist[] = { S_STATIC, S_DYN_MUTEX, S_DYN_ATOMIC };
        for (int a = 0; a < 5; a++)
            for (int b = 0; b < 3; b++)
                for (int rr = 0; rr < 2; rr++) {
                    Result r = run_parallel(s, N, ops, mf, tlist[a], slist[b], 64, (Reduce)rr, zq);
                    double d = max_diff(ref2, s, N);
                    int ok = d < 1e-12 && fabs(r.norm - 1) < 1e-9 && fabs(r.z - rf.z) < 1e-9;
                    if (!ok) fails++;
                    printf("T=%-2d %-6s red=%-7s max|diff|=%.2e norm=%.12f  %s\n", tlist[a],
                           sched_name(slist[b]), rr ? "mutex" : "partial", d, r.norm, ok ? "PASS" : "FAIL");
                }
        printf("%s\n", fails ? "VALIDATION FAILED" : "ALL PASSED");
        return fails != 0;
    }

    double *tc = malloc(sizeof(double) * (size_t)reps), *tr = malloc(sizeof(double) * (size_t)reps);
    double *tb = malloc(sizeof(double) * (size_t)reps);
    double norm_err = 0, seq_ms = 0, abs_seq_ms = 0;

    /* unfused sequential reference -> "absolute" speedup */
    if (baseline && ops != ops_plain) {
        for (int i = 0; i < reps; i++) tb[i] = run_seq(s, N, ops_plain, C.m, zq).t_circ;
        abs_seq_ms = median(tb, reps) * 1e3;
    }
    /* sequential run of the SAME ops -> "relative" speedup / efficiency */
    if (baseline) {
        for (int i = 0; i < reps; i++) tb[i] = run_seq(s, N, ops, mf, zq).t_circ;
        seq_ms = median(tb, reps) * 1e3;
        if (ops == ops_plain) abs_seq_ms = seq_ms;
    }

    for (int i = 0; i < reps; i++) {
        Result r = run_parallel(s, N, ops, mf, T, sched, chunk, red, zq);
        tc[i] = r.t_circ; tr[i] = r.t_red; norm_err = fabs(r.norm - 1);
    }
    const double circ_ms = median(tc, reps) * 1e3, red_ms = median(tr, reps) * 1e3;

    char sp[32] = "NA", ef[32] = "NA", asp[32] = "NA";
    if (baseline) {
        double sup = seq_ms / circ_ms;
        snprintf(sp, sizeof sp, "%.3f", sup);
        snprintf(ef, sizeof ef, "%.3f", sup / T);
        if (abs_seq_ms > 0) snprintf(asp, sizeof asp, "%.3f", abs_seq_ms / circ_ms);
    }
    double flops = 0, bytes = 0;
    for (int i = 0; i < mf; i++) op_cost(&ops[i], N, &flops, &bytes);
    const double ai = bytes > 0 ? flops / bytes : 0;
    const double gflops = flops / (circ_ms * 1e-3) / 1e9;

    char tag[32] = "-";
    if (!strcmp(circ, "random")) snprintf(tag, sizeof tag, "%s", topo);
    else if (!strcmp(circ, "target")) snprintf(tag, sizeof tag, "q%d", tq);
    printf("%s,%d,%d,%s,%d,%s,%d,%zu,%s,%.3f,%.3f,%s,%s,%.2e,%d,%d,%d,%.2f,%.2f,%s\n", circ, n, depth,
           tag, C.m, sched_name(sched), T,
           sched == S_DYN_MUTEX || sched == S_DYN_ATOMIC ? chunk : (size_t)0,
           red == RED_MUTEX ? "mutex" : "partial", circ_ms, red_ms, sp, ef, norm_err,
           fuse, bblk, mf, ai, gflops, asp);

    free(tc); free(tr); free(tb); aligned_free(s); free(C.g);
    if (ops != ops_plain) free_ops(ops, mf);
    free(ops_plain);
    return 0;
}
