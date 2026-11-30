/*
 * qsim.c - Statevector quantum circuit simulator, sequential + Pthreads
 *
 * Gates     : H X Y Z RX RY RZ (single-qubit), CNOT CZ (two-qubit)
 * Schedules : seq     - sequential baseline
 *             static  - contiguous equal chunks per thread
 *             mutex   - dynamic chunks, shared counter protected by a mutex
 *             atomic  - dynamic chunks, shared counter via atomic fetch-add
 * Threads   : persistent workers (created once per run), one
 *             pthread_barrier_t wait after every gate. Thread 0 = main.
 * Reduction : norm and <Z_q> either through per-thread partial sums
 *             (cache-line padded; compile with -DNO_PAD to see false
 *             sharing) or through a mutex-protected global accumulator.
 *
 * Build : make          Run : ./qsim -h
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

/* number of independent work items for one gate:
 * single-qubit: N/2 amplitude pairs, two-qubit: N/4 amplitude quadruples */
static inline size_t gate_items(const Gate *g, size_t N)
{
    return (g->type == G_CNOT || g->type == G_CZ) ? (N >> 2) : (N >> 1);
}

/* Apply work items [b, e) of gate g to the state. Items never overlap, so
 * threads working on disjoint ranges need no locking. */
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

/* depth layers; each layer = random 1q gate on every qubit + entangling layer */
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

/* d identical-cost rotations on a single target qubit: isolates stride effect */
static void build_target(Circuit *C, int d, int q)
{
    for (int k = 0; k < d; k++) add_gate(C, G_RX, q, 0, 0.1 * (k + 1));
}

/* ------------------------------------------------------------------ */
/* Timing                                                              */
/* ------------------------------------------------------------------ */
static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct { double t_circ, t_red, norm, z; } Result;

/* ------------------------------------------------------------------ */
/* Sequential baseline                                                 */
/* ------------------------------------------------------------------ */
static Result run_seq(cplx *s, size_t N, const Gate *gates, int m, int zq)
{
    Result r;
    for (size_t i = 0; i < N; i++) s[i] = 0;
    s[0] = 1;
    double t0 = now();
    for (int g = 0; g < m; g++) apply_range(s, &gates[g], 0, gate_items(&gates[g], N));
    double t1 = now();
    local_reduce(s, 0, N, zq, &r.norm, &r.z);
    double t2 = now();
    r.t_circ = t1 - t0; r.t_red = t2 - t1;
    return r;
}

/* ------------------------------------------------------------------ */
/* Parallel version (persistent workers + barrier per gate)            */
/* ------------------------------------------------------------------ */
typedef enum { S_SEQ, S_STATIC, S_DYN_MUTEX, S_DYN_ATOMIC } Sched;
typedef enum { RED_PARTIAL, RED_MUTEX } Reduce;

#ifdef NO_PAD
typedef struct { double norm, z; } Partial;                 /* false sharing */
#else
typedef struct { double norm, z; char pad[48]; } Partial;   /* 64-byte slot  */
#endif

typedef struct {
    cplx *state; size_t N;
    const Gate *gates; int m;
    int T, zq;
    Sched sched; Reduce red; size_t chunk;
    pthread_barrier_t bar;
    pthread_mutex_t mtx;      /* dynamic counter + mutex reduction */
    size_t *counters;         /* one dynamic counter per gate (no reset race) */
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

    /* static chunk of the state owned by this thread (init + reduction) */
    size_t sc = (N + T - 1) / T, sb = (size_t)tid * sc, se = sb + sc;
    if (sb > N) sb = N;
    if (se > N) se = N;

    /* first-touch initialisation: pages land near the thread that uses them */
    for (size_t i = sb; i < se; i++) s[i] = 0;
    if (tid == 0) s[0] = 1;

    pthread_barrier_wait(&sh->bar);              /* start line */
    if (tid == 0) sh->t0 = now();

    for (int g = 0; g < sh->m; g++) {
        const Gate *gt = &sh->gates[g];
        const size_t items = gate_items(gt, N);

        if (sh->sched == S_STATIC) {
            size_t ch = (items + T - 1) / T, b = (size_t)tid * ch, e = b + ch;
            if (e > items) e = items;
            if (b < e) apply_range(s, gt, b, e);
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
                apply_range(s, gt, b, e);
            }
        }
        pthread_barrier_wait(&sh->bar);          /* gate g+1 needs gate g done */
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

static Result run_parallel(cplx *s, size_t N, const Gate *gates, int m, int T,
                           Sched sched, size_t chunk, Reduce red, int zq)
{
    Shared sh;
    memset(&sh, 0, sizeof sh);
    sh.state = s; sh.N = N; sh.gates = gates; sh.m = m; sh.T = T; sh.zq = zq;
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
    return s == S_SEQ ? "seq" : s == S_STATIC ? "static" : s == S_DYN_MUTEX ? "mutex" : "atomic";
}

static double max_diff(const cplx *a, const cplx *b, size_t N)
{
    double d = 0;
    for (size_t i = 0; i < N; i++) { double x = cabs(a[i] - b[i]); if (x > d) d = x; }
    return d;
}

static void usage(void)
{
    puts("usage: qsim [options]\n"
         "  -n N   qubits (default 20)            -d D  depth / #gates (default 20)\n"
         "  -t T   threads (default 4)            -s S  seq|static|mutex|atomic (default static)\n"
         "  -c C   ghz|random|target (random)     -T X  linear|circular|all (linear)\n"
         "  -q Q   target qubit for -c target     -k K  dynamic chunk, work items (4096)\n"
         "  -r R   repetitions, median (5)        -R M  partial|mutex reduction (partial)\n"
         "  -b 0/1 also time sequential baseline (1)\n"
         "  -S s   RNG seed                       -V    validate parallel vs sequential\n"
         "  -H     print CSV header");
}

int main(int argc, char **argv)
{
    int n = 20, depth = 20, T = 4, reps = 5, tq = 0, baseline = 1, validate = 0;
    size_t chunk = 4096;
    Sched sched = S_STATIC; Reduce red = RED_PARTIAL;
    const char *circ = "random", *topo = "linear";
    int opt;
    while ((opt = getopt(argc, argv, "n:d:t:s:c:T:q:k:r:R:b:S:VHh")) != -1) {
        switch (opt) {
        case 'n': n = atoi(optarg); break;
        case 'd': depth = atoi(optarg); break;
        case 't': T = atoi(optarg); break;
        case 's': sched = !strcmp(optarg, "seq") ? S_SEQ : !strcmp(optarg, "static") ? S_STATIC
                        : !strcmp(optarg, "mutex") ? S_DYN_MUTEX : S_DYN_ATOMIC; break;
        case 'c': circ = optarg; break;
        case 'T': topo = optarg; break;
        case 'q': tq = atoi(optarg); break;
        case 'k': chunk = (size_t)atol(optarg); break;
        case 'r': reps = atoi(optarg); break;
        case 'R': red = !strcmp(optarg, "mutex") ? RED_MUTEX : RED_PARTIAL; break;
        case 'b': baseline = atoi(optarg); break;
        case 'S': rng_state = (uint64_t)atoll(optarg); break;
        case 'V': validate = 1; break;
        case 'H': puts("circuit,n,depth,topology,gates,sched,threads,chunk,reduce,"
                       "circ_ms,red_ms,speedup,efficiency,norm_err"); return 0;
        default: usage(); return 0;
        }
    }
    if (n < 2 || n > 30 || T < 1 || reps < 1 || tq < 0 || tq >= n) { usage(); return 1; }

    Circuit C = { 0 };
    if (!strcmp(circ, "ghz")) build_ghz(&C, n);
    else if (!strcmp(circ, "target")) build_target(&C, depth, tq);
    else build_random(&C, n, depth, topo);

    const size_t N = (size_t)1 << n;
    cplx *s = aligned_alloc(64, N * sizeof(cplx));
    if (!s) { fprintf(stderr, "cannot allocate %.1f MB\n", N * sizeof(cplx) / 1e6); return 1; }
    const int zq = 0;

    if (validate) {
        cplx *ref = aligned_alloc(64, N * sizeof(cplx));
        if (!ref) { fprintf(stderr, "alloc failed\n"); return 1; }
        Result rs = run_seq(ref, N, C.g, C.m, zq);
        printf("sequential: gates=%d norm=%.15f <Z0>=%.6f\n", C.m, rs.norm, rs.z);
        if (!strcmp(circ, "ghz"))
            printf("GHZ check: |a0|^2=%.12f |a_last|^2=%.12f (expect 0.5, 0.5)\n",
                   pow(cabs(ref[0]), 2), pow(cabs(ref[N - 1]), 2));
        int fails = 0;
        const int tlist[] = { 1, 2, 3, 4, T };
        const Sched slist[] = { S_STATIC, S_DYN_MUTEX, S_DYN_ATOMIC };
        for (int a = 0; a < 5; a++)
            for (int b = 0; b < 3; b++)
                for (int rr = 0; rr < 2; rr++) {
                    Result r = run_parallel(s, N, C.g, C.m, tlist[a], slist[b], 64, (Reduce)rr, zq);
                    double d = max_diff(ref, s, N);
                    int ok = d < 1e-12 && fabs(r.norm - 1) < 1e-9 && fabs(r.z - rs.z) < 1e-9;
                    if (!ok) fails++;
                    printf("T=%-2d %-6s red=%-7s max|diff|=%.2e norm=%.12f  %s\n", tlist[a],
                           sched_name(slist[b]), rr ? "mutex" : "partial", d, r.norm, ok ? "PASS" : "FAIL");
                }
        printf("%s\n", fails ? "VALIDATION FAILED" : "ALL PASSED");
        return fails != 0;
    }

    double *tc = malloc(sizeof(double) * (size_t)reps), *tr = malloc(sizeof(double) * (size_t)reps);
    double *tb = malloc(sizeof(double) * (size_t)reps);
    double norm_err = 0, seq_ms = 0;

    if (sched == S_SEQ || baseline) {
        for (int i = 0; i < reps; i++) {
            Result r = run_seq(s, N, C.g, C.m, zq);
            tb[i] = r.t_circ; if (sched == S_SEQ) { tc[i] = r.t_circ; tr[i] = r.t_red; norm_err = fabs(r.norm - 1); }
        }
        seq_ms = median(tb, reps) * 1e3;
    }
    double circ_ms, red_ms;
    if (sched == S_SEQ) {
        circ_ms = median(tc, reps) * 1e3; red_ms = median(tr, reps) * 1e3;
        T = 1;
    } else {
        for (int i = 0; i < reps; i++) {
            Result r = run_parallel(s, N, C.g, C.m, T, sched, chunk, red, zq);
            tc[i] = r.t_circ; tr[i] = r.t_red; norm_err = fabs(r.norm - 1);
        }
        circ_ms = median(tc, reps) * 1e3; red_ms = median(tr, reps) * 1e3;
    }
    char sp[32] = "NA", ef[32] = "NA";
    if (baseline || sched == S_SEQ) {
        double sup = sched == S_SEQ ? 1.0 : seq_ms / circ_ms;
        snprintf(sp, sizeof sp, "%.3f", sup);
        snprintf(ef, sizeof ef, "%.3f", sup / T);
    }
    char tag[32] = "-";
    if (!strcmp(circ, "random")) snprintf(tag, sizeof tag, "%s", topo);
    else if (!strcmp(circ, "target")) snprintf(tag, sizeof tag, "q%d", tq);
    printf("%s,%d,%d,%s,%d,%s,%d,%zu,%s,%.3f,%.3f,%s,%s,%.2e\n", circ, n, depth,
           tag, C.m, sched_name(sched), T,
           sched == S_DYN_MUTEX || sched == S_DYN_ATOMIC ? chunk : (size_t)0,
           red == RED_MUTEX ? "mutex" : "partial", circ_ms, red_ms, sp, ef, norm_err);

    free(tc); free(tr); free(tb); aligned_free(s); free(C.g);
    return 0;
}
