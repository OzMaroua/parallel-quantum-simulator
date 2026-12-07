/* par.c - standalone (no other files needed). Build: gcc -O3 -march=native -pthread -o par par.c -lm */
#define _GNU_SOURCE
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Windows (MinGW): no aligned_alloc, use _aligned_malloc */
#ifdef _WIN32
#include <malloc.h>
#define aligned_alloc(al, sz) _aligned_malloc((sz), (al))
#define aligned_free(p)       _aligned_free(p)
#else
#define aligned_free(p)       free(p)
#endif

typedef double complex cplx;
typedef enum { G_H, G_RX, G_RZ, G_CNOT, G_CZ } GateType;
typedef struct { GateType type; int t, c; cplx u[4]; } Gate;

static void add_gate(Gate *g, int *m, GateType type, int t, int c, double th)
{
    Gate *x = &g[(*m)++];
    const double r = 1.0 / sqrt(2.0), co = cos(th / 2), si = sin(th / 2);
    x->type = type; x->t = t; x->c = c;
    switch (type) {
    case G_H:  x->u[0] = r;  x->u[1] = r;  x->u[2] = r; x->u[3] = -r; break;
    case G_RX: x->u[0] = co; x->u[1] = -I * si; x->u[2] = -I * si; x->u[3] = co; break;
    case G_RZ: x->u[0] = cexp(-I * th / 2); x->u[1] = 0; x->u[2] = 0; x->u[3] = cexp(I * th / 2); break;
    default: break;
    }
}

/* FIXED circuit: H on all qubits, then `layers` x [RX(q) , RZ(layer) on every
 * qubit, CNOT/CZ chain]. No randomness: identical gates on every run. */
static Gate *build_circuit(int n, int layers, int *m_out)
{
    Gate *g = malloc(sizeof(Gate) * (size_t)(n + layers * (3 * n)));
    int m = 0;
    for (int q = 0; q < n; q++) add_gate(g, &m, G_H, q, 0, 0);
    for (int l = 0; l < layers; l++) {
        for (int q = 0; q < n; q++) add_gate(g, &m, G_RX, q, 0, 0.1 * (q + 1) + 0.01 * l);
        for (int q = 0; q < n; q++) add_gate(g, &m, G_RZ, q, 0, 0.2 * (l + 1));
        for (int q = 0; q + 1 < n; q++)
            add_gate(g, &m, (q & 1) ? G_CZ : G_CNOT, q + 1, q, 0);
    }
    *m_out = m;
    return g;
}

static inline size_t gate_items(const Gate *g, size_t N)
{ return (g->type >= G_CNOT) ? (N >> 2) : (N >> 1); }

/* apply work items [b,e) of gate g; items are independent => no locking */
static void apply_range(cplx *restrict s, const Gate *g, size_t b, size_t e)
{
    if (g->type < G_CNOT) {
        const size_t bit = (size_t)1 << g->t, mask = bit - 1;
        const cplx u0 = g->u[0], u1 = g->u[1], u2 = g->u[2], u3 = g->u[3];
        for (size_t p = b; p < e; p++) {
            size_t i0 = ((p & ~mask) << 1) | (p & mask), i1 = i0 | bit;
            cplx a = s[i0], d = s[i1];
            s[i0] = u0 * a + u1 * d;
            s[i1] = u2 * a + u3 * d;
        }
    } else {
        const int lo = g->c < g->t ? g->c : g->t, hi = g->c < g->t ? g->t : g->c;
        const size_t mlo = ((size_t)1 << lo) - 1, mhi = ((size_t)1 << hi) - 1;
        const size_t cb = (size_t)1 << g->c, tb = (size_t)1 << g->t;
        for (size_t p = b; p < e; p++) {
            size_t x = ((p & ~mlo) << 1) | (p & mlo);
            x = ((x & ~mhi) << 1) | (x & mhi);
            size_t i10 = x | cb, i11 = x | cb | tb;
            if (g->type == G_CNOT) { cplx t = s[i10]; s[i10] = s[i11]; s[i11] = t; }
            else s[i11] = -s[i11];
        }
    }
}

/* norm and <Z_0> over [b,e) */
static void local_reduce(const cplx *s, size_t b, size_t e, double *nrm, double *z)
{
    double a = 0, zz = 0;
    for (size_t i = b; i < e; i++) {
        double p = creal(s[i]) * creal(s[i]) + cimag(s[i]) * cimag(s[i]);
        a += p; zz += (i & 1) ? -p : p;
    }
    *nrm = a; *z = zz;
}

static double now(void)
{ struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
/* par.c - Pthreads version.  ./par [threads=4] [schedule=static|mutex|atomic] [n=22] [layers=20] [chunk=4096]
 * Persistent workers, one barrier after every gate (gate k+1 needs gate k). */
#include <pthread.h>

typedef enum { S_STATIC, S_MUTEX, S_ATOMIC } Sched;
typedef struct { double norm, z; char pad[48]; } Partial;   /* 64 B: no false sharing */

typedef struct {
    cplx *s; size_t N; const Gate *g; int m, T; Sched sched; size_t chunk;
    pthread_barrier_t bar; pthread_mutex_t mtx;
    size_t *counter;           /* one dynamic counter per gate */
    Partial *part; double t0, t1;
} Shared;
typedef struct { Shared *sh; int tid; } Arg;

static void *worker(void *p)
{
    Arg *a = p; Shared *sh = a->sh; const int tid = a->tid, T = sh->T;
    const size_t N = sh->N; cplx *s = sh->s;
    size_t sc = (N + T - 1) / T, sb = (size_t)tid * sc, se = sb + sc;
    if (sb > N) sb = N;
    if (se > N) se = N;

    for (size_t i = sb; i < se; i++) s[i] = 0;      /* first-touch init */
    if (tid == 0) s[0] = 1;
    pthread_barrier_wait(&sh->bar);
    if (tid == 0) sh->t0 = now();

    for (int k = 0; k < sh->m; k++) {
        const Gate *gt = &sh->g[k];
        const size_t items = gate_items(gt, N);
        if (sh->sched == S_STATIC) {
            size_t ch = (items + T - 1) / T, b = (size_t)tid * ch, e = b + ch;
            if (e > items) e = items;
            if (b < e) apply_range(s, gt, b, e);
        } else {
            const size_t ck = sh->chunk;
            for (;;) {
                size_t b;
                if (sh->sched == S_MUTEX) {
                    pthread_mutex_lock(&sh->mtx);
                    b = sh->counter[k]; sh->counter[k] = b + ck;
                    pthread_mutex_unlock(&sh->mtx);
                } else
                    b = __atomic_fetch_add(&sh->counter[k], ck, __ATOMIC_RELAXED);
                if (b >= items) break;
                size_t e = b + ck; if (e > items) e = items;
                apply_range(s, gt, b, e);
            }
        }
        pthread_barrier_wait(&sh->bar);
    }
    if (tid == 0) sh->t1 = now();
    local_reduce(s, sb, se, &sh->part[tid].norm, &sh->part[tid].z);
    return NULL;
}

int main(int argc, char **argv)
{
    int T = argc > 1 ? atoi(argv[1]) : 4;
    const char *sn = argc > 2 ? argv[2] : "static";
    int n = argc > 3 ? atoi(argv[3]) : 22, layers = argc > 4 ? atoi(argv[4]) : 20;
    size_t chunk = argc > 5 ? (size_t)atol(argv[5]) : 4096;
    Sched sc = !strcmp(sn, "mutex") ? S_MUTEX : !strcmp(sn, "atomic") ? S_ATOMIC : S_STATIC;
    if (T < 1) T = 1;

    int m; size_t N = (size_t)1 << n;
    Gate *g = build_circuit(n, layers, &m);
    Shared sh; memset(&sh, 0, sizeof sh);
    sh.s = aligned_alloc(64, N * sizeof(cplx));
    sh.part = aligned_alloc(64, sizeof(Partial) * (size_t)((T + 3) & ~3));
    sh.counter = calloc((size_t)m + 1, sizeof(size_t));
    if (!sh.s || !sh.part || !sh.counter) { fprintf(stderr, "alloc failed\n"); return 1; }
    sh.N = N; sh.g = g; sh.m = m; sh.T = T; sh.sched = sc; sh.chunk = chunk;
    pthread_barrier_init(&sh.bar, NULL, T); pthread_mutex_init(&sh.mtx, NULL);

    pthread_t *th = malloc(sizeof(pthread_t) * T); Arg *ar = malloc(sizeof(Arg) * T);
    for (int i = 0; i < T; i++) { ar[i].sh = &sh; ar[i].tid = i; }
    for (int i = 1; i < T; i++) pthread_create(&th[i], NULL, worker, &ar[i]);
    worker(&ar[0]);
    for (int i = 1; i < T; i++) pthread_join(th[i], NULL);

    double nrm = 0, z = 0;
    for (int i = 0; i < T; i++) { nrm += sh.part[i].norm; z += sh.part[i].z; }
    printf("PAR  n=%d layers=%d gates=%d  T=%d sched=%s%s  time=%.3f s  norm=%.12f  <Z0>=%.12f\n",
           n, layers, m, T, sn, sc == S_STATIC ? "" : " (chunk)", sh.t1 - sh.t0, nrm, z);
    return 0;
}