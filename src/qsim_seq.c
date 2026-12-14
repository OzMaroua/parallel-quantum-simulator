
/* qsim_seq.c - plain sequential state-vector simulator.
 *
 * No threads, no barriers.
 * Same fixed circuit and kernels as qsim_parallel.c.
 *
 * Build:
 *   gcc -O3 -march=native -o build/seq.exe src/qsim_seq.c -lm
 *
 * Run:
 *   build/seq.exe [n=22] [layers=20]
 */

#define _GNU_SOURCE

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifdef _WIN32
#include <malloc.h>
#define aligned_alloc(al, sz) _aligned_malloc((sz), (al))
#define aligned_free(p)       _aligned_free(p)
#else
#define aligned_free(p)       free(p)
#endif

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


/* ---------------------------------------------------------
   Gate construction
   --------------------------------------------------------- */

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


/* ---------------------------------------------------------
   Circuit construction

   H on all qubits, then for each layer:

       RX on all qubits
       RZ on all qubits
       CNOT/CZ chain
   --------------------------------------------------------- */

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

    /* Repeated circuit layers */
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


/* ---------------------------------------------------------
   Single-qubit gate

   N/2 independent amplitude pairs.
   --------------------------------------------------------- */

static void apply_1q(
    cplx *s,
    size_t N,
    const Gate *g
) {
    const size_t bit = (size_t)1 << g->t;
    const size_t mask = bit - 1;

    const cplx u0 = g->u[0];
    const cplx u1 = g->u[1];
    const cplx u2 = g->u[2];
    const cplx u3 = g->u[3];

    for (size_t p = 0; p < N / 2; p++) {

        size_t i0 =
            ((p & ~mask) << 1) | (p & mask);

        size_t i1 = i0 | bit;

        cplx a = s[i0];
        cplx d = s[i1];

        s[i0] = u0 * a + u1 * d;
        s[i1] = u2 * a + u3 * d;
    }
}


/* ---------------------------------------------------------
   Two-qubit gates: CNOT and CZ

   N/4 independent amplitude groups.
   --------------------------------------------------------- */

static void apply_2q(
    cplx *s,
    size_t N,
    const Gate *g
) {
    const int lo = g->c < g->t ? g->c : g->t;
    const int hi = g->c < g->t ? g->t : g->c;

    const size_t mlo = ((size_t)1 << lo) - 1;
    const size_t mhi = ((size_t)1 << hi) - 1;

    const size_t cb = (size_t)1 << g->c;
    const size_t tb = (size_t)1 << g->t;

    for (size_t p = 0; p < N / 4; p++) {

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

        } else {

            s[i11] = -s[i11];
        }
    }
}


/* ---------------------------------------------------------
   Timing
   --------------------------------------------------------- */

static double now(void) {

    struct timespec ts;

    clock_gettime(CLOCK_MONOTONIC, &ts);

    return ts.tv_sec + ts.tv_nsec * 1e-9;
}


/* ---------------------------------------------------------
   Main
   --------------------------------------------------------- */

int main(int argc, char **argv) {

    int n = argc > 1 ? atoi(argv[1]) : 22;
    int layers = argc > 2 ? atoi(argv[2]) : 20;

    /* Validate input */
    if (n < 2 || n >= 31 || layers < 0) {

        fprintf(
            stderr,
            "Usage: %s [n=22] [layers=20]\n"
            "Requirements: 2 <= n < 31, layers >= 0\n",
            argv[0]
        );

        return 1;
    }

    const size_t N = (size_t)1 << n;

    int m = 0;

    /* Build circuit */
    Gate *g = build_circuit(n, layers, &m);

    if (!g) {
        fprintf(stderr, "Circuit allocation failed\n");
        return 1;
    }

    /* Allocate aligned state vector */
    cplx *s = aligned_alloc(
        64,
        N * sizeof(cplx)
    );

    if (!s) {

        fprintf(stderr, "State-vector allocation failed\n");

        free(g);

        return 1;
    }

    /* Initialize state vector */
    for (size_t i = 0; i < N; i++) {
        s[i] = 0;
    }

    s[0] = 1;

    /* Execute circuit */
    double t0 = now();

    for (int k = 0; k < m; k++) {

        if (g[k].type < G_CNOT) {

            apply_1q(s, N, &g[k]);

        } else {

            apply_2q(s, N, &g[k]);
        }
    }

    double t1 = now();

    /* Calculate norm and expectation value <Z0> */
    double nrm = 0.0;
    double z = 0.0;

    for (size_t i = 0; i < N; i++) {

        double re = creal(s[i]);
        double im = cimag(s[i]);

        double p = re * re + im * im;

        nrm += p;

        z += (i & 1) ? -p : p;
    }

    /* Display results */
    printf(
        "SEQ  n=%d layers=%d gates=%d  "
        "time=%.3f s  norm=%.12f  <Z0>=%.12f\n",
        n,
        layers,
        m,
        t1 - t0,
        nrm,
        z
    );

    /* Release allocated memory */
    aligned_free(s);
    free(g);

    return 0;
}
