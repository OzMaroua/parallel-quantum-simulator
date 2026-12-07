
/*
 * qsim_seq.c - Sequential quantum statevector simulator
 *
 * Gates:
 *   H, X, Y, Z, RX, RY, RZ, CNOT, CZ
 *
 * Features:
 *   - Sequential execution
 *   - Optional single-qubit gate fusion
 *   - No cache blocking
 *   - No parallelization
 *
 * Compile:
 *   gcc -O2 qsim_seq.c -o qsim_seq.exe -lm
 *
 * Examples:
 *   ./qsim_seq.exe -n 10 -c ghz
 *   ./qsim_seq.exe -n 10 -d 5 -c random -f 1
 *   ./qsim_seq.exe -n 10 -d 5 -c random -f 0
 *   ./qsim_seq.exe -n 10 -d 5 -c target -q 3 -f 1
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include <time.h>
#include <stdint.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef double complex cplx;

/* ============================================================
   1. GATES
   ============================================================ */

typedef enum {
    G_H, G_X, G_Y, G_Z,
    G_RX, G_RY, G_RZ,
    G_FUSED,
    G_CNOT, G_CZ
} GateType;

typedef struct {
    GateType type;
    int target;
    int control;
    double theta;
    cplx matrix[4];
} Gate;

typedef struct {
    Gate *gates;
    int count;
    int capacity;
} Circuit;

/* Check whether a gate acts on one qubit. */
int is_single_qubit_gate(GateType type)
{
    return type <= G_FUSED;
}

/* Create the matrix corresponding to a gate. */
void make_matrix(Gate *g)
{
    double c = cos(g->theta / 2.0);
    double s = sin(g->theta / 2.0);
    double r = 1.0 / sqrt(2.0);

    switch (g->type) {

        case G_H:
            g->matrix[0] = r;
            g->matrix[1] = r;
            g->matrix[2] = r;
            g->matrix[3] = -r;
            break;

        case G_X:
            g->matrix[0] = 0;
            g->matrix[1] = 1;
            g->matrix[2] = 1;
            g->matrix[3] = 0;
            break;

        case G_Y:
            g->matrix[0] = 0;
            g->matrix[1] = -I;
            g->matrix[2] = I;
            g->matrix[3] = 0;
            break;

        case G_Z:
            g->matrix[0] = 1;
            g->matrix[1] = 0;
            g->matrix[2] = 0;
            g->matrix[3] = -1;
            break;

        case G_RX:
            g->matrix[0] = c;
            g->matrix[1] = -I * s;
            g->matrix[2] = -I * s;
            g->matrix[3] = c;
            break;

        case G_RY:
            g->matrix[0] = c;
            g->matrix[1] = -s;
            g->matrix[2] = s;
            g->matrix[3] = c;
            break;

        case G_RZ:
            g->matrix[0] = cexp(-I * g->theta / 2.0);
            g->matrix[1] = 0;
            g->matrix[2] = 0;
            g->matrix[3] = cexp(I * g->theta / 2.0);
            break;

        default:
            break;
    }
}

/* ============================================================
   2. GATE FUSION
   ============================================================ */

/*
 * Multiply two 2x2 matrices.
 *
 * Result = B * A
 *
 * This order is important:
 * A is applied first, then B.
 */
void multiply_matrices(cplx *A, cplx *B, cplx *result)
{
    result[0] = B[0] * A[0] + B[1] * A[2];
    result[1] = B[0] * A[1] + B[1] * A[3];

    result[2] = B[2] * A[0] + B[3] * A[2];
    result[3] = B[2] * A[1] + B[3] * A[3];
}

/*
 * Combine consecutive single-qubit gates acting on
 * the same qubit.
 *
 * The original circuit is modified in place.
 *
 * Returns the number of gates remaining after fusion.
 */
int fuse_gates(Circuit *C)
{
    int read = 0;
    int write = 0;

    while (read < C->count) {

        /* Take the next gate. */
        Gate current = C->gates[read];
        read++;

        /* Try to combine it with following compatible gates. */
        if (is_single_qubit_gate(current.type)) {

            while (read < C->count) {

                Gate next = C->gates[read];

                /* Stop if the next gate cannot be fused. */
                if (!is_single_qubit_gate(next.type) ||
                    next.target != current.target) {
                    break;
                }

                /* Calculate next_matrix * current_matrix. */
                cplx result[4];

                multiply_matrices(
                    current.matrix,
                    next.matrix,
                    result
                );

                /* Store the combined matrix. */
                for (int k = 0; k < 4; k++) {
                    current.matrix[k] = result[k];
                }

                current.type = G_FUSED;

                read++;
            }
        }

        /* Store the resulting gate. */
        C->gates[write] = current;
        write++;
    }

    C->count = write;

    return write;
}

/* ============================================================
   3. APPLYING GATES
   ============================================================ */

/*
 * Apply one gate to the statevector.
 *
 * Single-qubit gates:
 *   Apply the 2x2 matrix to pairs of amplitudes.
 *
 * CNOT:
 *   Swap amplitudes when control = 1 and target = 0.
 *
 * CZ:
 *   Change the sign when control = 1 and target = 1.
 */

void apply_gate(cplx *state, size_t N, Gate *g)
{
    size_t target_bit = (size_t)1 << g->target;

    /* Single-qubit gates, including fused gates. */
    if (is_single_qubit_gate(g->type)) {

        cplx u00 = g->matrix[0];
        cplx u01 = g->matrix[1];
        cplx u10 = g->matrix[2];
        cplx u11 = g->matrix[3];

        for (size_t i = 0; i < N; i++) {

            /* Only process amplitudes where target bit is 0. */
            if ((i & target_bit) == 0) {

                size_t j = i | target_bit;

                cplx a = state[i];
                cplx b = state[j];

                state[i] = u00 * a + u01 * b;
                state[j] = u10 * a + u11 * b;
            }
        }
    }

    /* Two-qubit gates. */
    else {

        size_t control_bit = (size_t)1 << g->control;

        for (size_t i = 0; i < N; i++) {

            int control_is_one = (i & control_bit) != 0;
            int target_is_one = (i & target_bit) != 0;

            if (control_is_one &&
                g->type == G_CNOT &&
                !target_is_one) {

                size_t j = i | target_bit;

                cplx temp = state[i];
                state[i] = state[j];
                state[j] = temp;
            }

            else if (control_is_one &&
                     target_is_one &&
                     g->type == G_CZ) {

                state[i] = -state[i];
            }
        }
    }
}

/* ============================================================
   4. CIRCUIT STRUCTURE
   ============================================================ */

/* Add one gate to the circuit. */
void add_gate(Circuit *C, GateType type, int target,
              int control, double theta)
{
    if (C->count == C->capacity) {

        C->capacity = (C->capacity == 0) ? 16 : C->capacity * 2;

        Gate *new_gates = realloc(
            C->gates,
            C->capacity * sizeof(Gate)
        );

        if (new_gates == NULL) {
            printf("Memory allocation failed.\n");
            exit(1);
        }

        C->gates = new_gates;
    }

    Gate *g = &C->gates[C->count];

    g->type = type;
    g->target = target;
    g->control = control;
    g->theta = theta;

    make_matrix(g);

    C->count++;
}

/* ============================================================
   5. RANDOM NUMBER GENERATOR
   ============================================================ */

static uint64_t rng_state = 88172645463325252ULL;

uint64_t random_number(void)
{
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);

    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;

    return z ^ (z >> 31);
}

double random_double(void)
{
    return (random_number() >> 11) *
           (1.0 / 9007199254740992.0);
}

/* ============================================================
   6. BUILDING CIRCUITS
   ============================================================ */

/* GHZ circuit. */
void build_ghz(Circuit *C, int n)
{
    add_gate(C, G_H, 0, 0, 0);

    for (int q = 0; q < n - 1; q++) {
        add_gate(C, G_CNOT, q + 1, q, 0);
    }
}

/* Random circuit. */
void build_random(Circuit *C, int n, int depth, const char *topology)
{
    GateType single_gates[] = {
        G_H, G_X, G_Y, G_Z, G_RX, G_RY, G_RZ
    };

    for (int layer = 0; layer < depth; layer++) {

        /* Apply one random single-qubit gate to every qubit. */
        for (int q = 0; q < n; q++) {

            GateType type = single_gates[random_number() % 7];

            double angle = 2.0 * M_PI * random_double();

            add_gate(C, type, q, 0, angle);
        }

        /* Apply two-qubit gates. */
        if (strcmp(topology, "all") == 0) {

            for (int k = 0; k < n; k++) {

                int control = random_number() % n;
                int target = random_number() % n;

                if (control == target) {
                    target = (target + 1) % n;
                }

                GateType type = (k % 2 == 0) ? G_CNOT : G_CZ;

                add_gate(C, type, target, control, 0);
            }
        }

        else {

            for (int q = 0; q < n - 1; q++) {

                GateType type = (q % 2 == 0) ? G_CNOT : G_CZ;

                add_gate(C, type, q + 1, q, 0);
            }

            if (strcmp(topology, "circular") == 0 && n > 2) {
                add_gate(C, G_CNOT, 0, n - 1, 0);
            }
        }
    }
}

/* Repeated RX gates on one target qubit. */
void build_target(Circuit *C, int depth, int target)
{
    for (int k = 0; k < depth; k++) {
        add_gate(C, G_RX, target, 0, 0.1 * (k + 1));
    }
}

/* ============================================================
   7. EXECUTING THE CIRCUIT
   ============================================================ */

void run_circuit(cplx *state, size_t N, Circuit *C)
{
    /* Initialize the statevector to |00...0>. */
    for (size_t i = 0; i < N; i++) {
        state[i] = 0.0;
    }

    state[0] = 1.0;

    /* Apply the gates one by one. */
    for (int i = 0; i < C->count; i++) {
        apply_gate(state, N, &C->gates[i]);
    }
}

/* ============================================================
   8. CALCULATING THE NORM
   ============================================================ */

double calculate_norm(cplx *state, size_t N)
{
    double norm = 0.0;

    for (size_t i = 0; i < N; i++) {

        double real_part = creal(state[i]);
        double imag_part = cimag(state[i]);

        norm += real_part * real_part +
                imag_part * imag_part;
    }

    return norm;
}

/* ============================================================
   9. MAIN
   ============================================================ */

int main(int argc, char **argv)
{
    int n = 10;
    int depth = 5;
    int target = 0;
    int repetitions = 5;

    /* Fusion is disabled by default. */
    int fusion_enabled = 0;

    const char *circuit_type = "random";
    const char *topology = "linear";

    /* Read command-line arguments. */
    for (int i = 1; i < argc; i++) {

        if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            n = atoi(argv[++i]);
        }

        else if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) {
            depth = atoi(argv[++i]);
        }

        else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
            circuit_type = argv[++i];
        }

        else if (strcmp(argv[i], "-T") == 0 && i + 1 < argc) {
            topology = argv[++i];
        }

        else if (strcmp(argv[i], "-q") == 0 && i + 1 < argc) {
            target = atoi(argv[++i]);
        }

        else if (strcmp(argv[i], "-r") == 0 && i + 1 < argc) {
            repetitions = atoi(argv[++i]);
        }

        else if (strcmp(argv[i], "-S") == 0 && i + 1 < argc) {
            rng_state = (uint64_t)atoll(argv[++i]);
        }

        else if (strcmp(argv[i], "-f") == 0 && i + 1 < argc) {
            fusion_enabled = atoi(argv[++i]);
        }

        else if (strcmp(argv[i], "-h") == 0) {

            printf("Usage:\n");
            printf("  -n N   Number of qubits (default 10)\n");
            printf("  -d D   Circuit depth (default 5)\n");
            printf("  -c C   ghz | random | target\n");
            printf("  -T T   linear | circular | all\n");
            printf("  -q Q   Target qubit\n");
            printf("  -r R   Number of repetitions (default 5)\n");
            printf("  -S S   Random seed\n");
            printf("  -f F   Gate fusion: 0 = off, 1 = on\n");

            return 0;
        }
    }

    /* Check input parameters. */
    if (n < 2 || n > 30 || depth < 1 ||
        target < 0 || target >= n ||
        repetitions < 1 ||
        (fusion_enabled != 0 && fusion_enabled != 1)) {

        printf("Invalid parameters.\n");
        return 1;
    }

    if (strcmp(circuit_type, "ghz") != 0 &&
        strcmp(circuit_type, "random") != 0 &&
        strcmp(circuit_type, "target") != 0) {

        printf("Unknown circuit type.\n");
        return 1;
    }

    if (strcmp(topology, "linear") != 0 &&
        strcmp(topology, "circular") != 0 &&
        strcmp(topology, "all") != 0) {

        printf("Unknown topology.\n");
        return 1;
    }

    /* Number of amplitudes in the statevector. */
    size_t N = (size_t)1 << n;

    /* Allocate memory for the statevector. */
    cplx *state = malloc(N * sizeof(cplx));

    if (state == NULL) {
        printf("Statevector allocation failed.\n");
        return 1;
    }

    /* Build the circuit. */
    Circuit circuit = { NULL, 0, 0 };

    if (strcmp(circuit_type, "ghz") == 0) {
        build_ghz(&circuit, n);
    }

    else if (strcmp(circuit_type, "random") == 0) {
        build_random(&circuit, n, depth, topology);
    }

    else {
        build_target(&circuit, depth, target);
    }

    /* Save the original number of gates. */
    int original_gate_count = circuit.count;

    /* Apply gate fusion before execution, if requested. */
    if (fusion_enabled) {
        fuse_gates(&circuit);
    }

    /* Execute the circuit several times. */
    double total_time = 0.0;
    double final_norm = 0.0;

    for (int r = 0; r < repetitions; r++) {

        clock_t start = clock();

        run_circuit(state, N, &circuit);

        clock_t end = clock();

        double elapsed =
            (double)(end - start) / CLOCKS_PER_SEC;

        total_time += elapsed;

        final_norm = calculate_norm(state, N);
    }

    double average_time = total_time / repetitions;

    /* ========================================================
       10. DISPLAY RESULTS
       ======================================================== */

    printf("\n");
    printf("========================================\n");
    printf("     SEQUENTIAL QUANTUM SIMULATOR\n");
    printf("========================================\n");

    printf("Circuit:       %s\n", circuit_type);
    printf("Qubits:        %d\n", n);
    printf("Statevector:   %zu amplitudes\n", N);

    printf("Original gates: %d\n", original_gate_count);
    printf("Executed gates: %d\n", circuit.count);

    printf("Gate fusion:   %s\n",
           fusion_enabled ? "ENABLED" : "DISABLED");

    printf("Repetitions:   %d\n", repetitions);

    printf("----------------------------------------\n");

    printf("Average time:  %.6f seconds\n", average_time);
    printf("State norm:    %.12f\n", final_norm);
    printf("Norm error:    %.3e\n", fabs(final_norm - 1.0));

    if (fabs(final_norm - 1.0) < 1e-9) {
        printf("Validation:    PASS\n");
    }
    else {
        printf("Validation:    WARNING\n");
    }

    /* Additional GHZ validation. */
    if (strcmp(circuit_type, "ghz") == 0) {

        double p0 = pow(cabs(state[0]), 2);
        double plast = pow(cabs(state[N - 1]), 2);

        printf("----------------------------------------\n");
        printf("GHZ validation:\n");

        printf("Probability of |00...0>: %.6f\n", p0);
        printf("Probability of |11...1>: %.6f\n", plast);
    }

    printf("========================================\n");

    /* Release allocated memory. */
    free(state);
    free(circuit.gates);

    return 0;
}
