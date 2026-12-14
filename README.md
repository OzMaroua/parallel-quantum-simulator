# Parallel Quantum Statevector Simulator

A high-performance quantum circuit simulator written in C, exploring parallel-computing techniques to accelerate statevector simulation on multicore CPUs.

The project investigates several optimization strategies: **Pthreads-based parallel execution, gate fusion, cache blocking, and hybrid Pthreads/OpenMP parallelization**. It also provides benchmarking scripts to evaluate execution time, scalability, and the impact of each strategy.

## Table of Contents

1. [Overview](#1-overview)
2. [Features](#2-features)
3. [Project Structure](#3-project-structure)
4. [Technologies](#4-technologies)
5. [Requirements](#5-requirements)
6. [Compilation](#6-compilation)
7. [Running the Simulators](#7-running-the-simulators)
8. [Benchmarking](#8-benchmarking)
9. [Performance Metrics](#9-performance-metrics)
10. [Validation](#10-validation)
11. [Current Development Goals](#11-current-development-goals)
12. [Research Context](#12-research-context)
13. [Author](#author)

---

## 1. Overview

An n-qubit quantum system is represented by a complex statevector of 2ⁿ amplitudes:

```text
|ψ⟩ = Σ αᵢ |i⟩        (sum over i = 0 … 2ⁿ − 1, each αᵢ is a complex number)

Normalization:  Σ |αᵢ|² = 1
```

Applying a gate U transforms the state as |ψ'⟩ = U|ψ⟩. A circuit of m gates is an ordered product:

```text
|ψ_out⟩ = U_m · … · U₂ · U₁ |ψ_in⟩
```

### Memory and cost

With double-precision complex amplitudes (16 bytes each):

```text
Memory(n) = 16 · 2ⁿ bytes
```

For example, n = 20 needs 16 MiB and n = 30 needs 16 GiB. A single- or two-qubit gate touches the whole statevector, so each gate costs O(2ⁿ) and a circuit of m gates costs O(m · 2ⁿ). Both memory and runtime grow exponentially with the number of qubits.

### How a gate is applied

A gate is never built as a full 2ⁿ × 2ⁿ matrix. A single-qubit gate U acting on target qubit k (qubit 0 is the least-significant bit) updates independent pairs of amplitudes whose indices differ only in bit k:

```text
[ α'(i₀) ]   [ u00  u01 ]   [ α(i₀) ]
[ α'(i₁) ] = [ u10  u11 ] · [ α(i₁) ]          with  i₁ = i₀ | 2ᵏ
```

There are 2ⁿ⁻¹ such pairs, and they are mutually independent. This is what makes the kernel easy to parallelize: pairs can be split among threads without synchronization.

For a pair counter j = 0 … 2ⁿ⁻¹ − 1, the lower index of each pair is:

```text
i₀(j) = ((j >> k) << (k + 1)) | (j & (2ᵏ − 1))
```

## 2. Features

- **Statevector simulation:** Complex-valued state representation in double precision.
- **Quantum gates:** Hadamard (H), Pauli-X/Y/Z, rotation gates (RX/RY/RZ), CNOT, and CZ.
- **Pthreads parallelization:** Multithreaded statevector gate execution.
- **Scheduling strategies:** Sequential, static, mutex-based dynamic, and atomic dynamic scheduling.
- **Gate fusion:** Combines consecutive compatible gates into larger matrix operations.
- **Cache blocking:** Divides matrix operations into smaller tiles to investigate memory locality.
- **Hybrid parallelization:** Combines Pthreads and OpenMP for selected operations, including fused-matrix construction and validation.
- **Parallel validation:** Parallel maximum-difference calculation.
- **Performance evaluation:** Execution time, speedup, parallel efficiency, and arithmetic-intensity analysis.

### Supported gates

```text
H  = 1/√2 · [ 1   1 ]     X = [ 0  1 ]     Y = [ 0  −i ]     Z = [ 1   0 ]
            [ 1  −1 ]         [ 1  0 ]         [ i   0 ]         [ 0  −1 ]
```

Rotation gates, with c = cos(θ/2) and s = sin(θ/2):

```text
RX(θ) = [  c   −i·s ]     RY(θ) = [ c  −s ]     RZ(θ) = [ e^(−iθ/2)      0     ]
        [ −i·s   c  ]             [ s   c ]             [     0      e^(+iθ/2) ]
```

Two-qubit gates (basis order |00⟩, |01⟩, |10⟩, |11⟩, control = more-significant qubit):

```text
        [ 1 0 0 0 ]
CNOT =  [ 0 1 0 0 ]          CZ = diag(1, 1, 1, −1)
        [ 0 0 0 1 ]
        [ 0 0 1 0 ]
```

CNOT swaps the amplitude pairs where the control bit is 1 (2ⁿ⁻² swaps). CZ only negates the 2ⁿ⁻² amplitudes where both bits are 1.

### Gate fusion

Consecutive gates acting on the same small set of q qubits are multiplied into one 2^q × 2^q matrix:

```text
U_fused = U_r · … · U₂ · U₁
```

The statevector is then traversed once instead of r times. This reduces memory traffic at the price of a more expensive per-group operation (see [Arithmetic intensity](#arithmetic-intensity)).

## 3. Project Structure

```text
parallel-quantum-simulator/
│
├── src/
│   ├── qsim_fused.c
│   └── qsim_hybrid_parallel.c
│
├── scripts/
│   ├── scaling.py
│   └── scaling_fused.py
│
├── build/
│   └── (compiled executables)
│
├── benchmarks/
│   ├── results/
│   └── plots/
│
├── docs/
│   ├── architecture.md
│   ├── methodology.md
│   └── profiling.md
│
├── tests/
│   └── validation.md
│
├── .gitignore
└── README.md
```

## 4. Technologies

| Technology | Purpose |
|---|---|
| C (C11) | Core simulator implementation |
| Pthreads | Multithreaded statevector execution |
| OpenMP | Parallel matrix construction and validation |
| Python | Benchmark automation and data processing |
| NumPy | Numerical processing |
| Matplotlib | Performance visualization |
| GCC | Compilation |

## 5. Requirements

### C toolchain

- GCC with C11 support
- POSIX Threads (Pthreads)
- OpenMP support (required for the hybrid implementation)

### Python environment

- Python 3.9+
- NumPy
- Matplotlib

Install the Python dependencies:

```bash
python -m pip install numpy matplotlib
```

### Platform notes

- **Windows:** the C code can be compiled with the **MSYS2 UCRT64 GCC toolchain**. The commands below can be run from PowerShell when GCC is on the system `PATH`.
- **Linux:** use the same commands; the `.exe` suffix is optional and can be dropped.
- **macOS:** the default Apple Clang does not ship with OpenMP. Install GCC (e.g. `brew install gcc`) and call it by its versioned name (e.g. `gcc-14`).

## 6. Compilation

Run the following commands from the project root.

Create the build directory if it does not already exist:

```bash
mkdir -p build
```

(On PowerShell, use `New-Item -ItemType Directory -Force build`.)

### 6.1 Standard Pthreads implementation

```bash
gcc -O3 -march=native -pthread \
    src/qsim_fused.c \
    -o build/qsim_fused.exe \
    -lm
```

This implementation uses Pthreads for parallel execution and supports the simulator's scheduling and gate-fusion options.

### 6.2 Hybrid Pthreads + OpenMP implementation

```bash
gcc -O3 -march=native -fopenmp -pthread \
    src/qsim_hybrid_parallel.c \
    -o build/qsim_hybrid_parallel.exe \
    -lm
```

This version combines Pthreads and OpenMP to parallelize different parts of the computation.

> **Important:** The two executables are independent. Compiling one does not compile the other.
>
> **Note:** `-march=native` optimizes for the build machine's CPU. Binaries built this way may not run on other machines.

## 7. Running the Simulators

Each executable can be launched directly, without a benchmark script.

### 7.1 Standard Pthreads simulator

```bash
./build/qsim_fused.exe -n 16 -d 10 -t 4 \
    -s static -c random -T linear -r 3 -f 6
```

### 7.2 Hybrid simulator

```bash
./build/qsim_hybrid_parallel.exe -n 16 -d 10 -t 4 \
    -s static -c random -T linear -r 3 -f 6
```

The supported options can differ between executables. Check each one with its help command:

```bash
./build/qsim_fused.exe -h
./build/qsim_hybrid_parallel.exe -h
```

### Command-line parameters

| Option | Description |
|---|---|
| `-n` | Number of qubits |
| `-d` | Circuit depth |
| `-t` | Number of threads |
| `-s` | Scheduling strategy |
| `-c` | Circuit type |
| `-T` | Entanglement topology |
| `-r` | Number of repetitions |
| `-f` | Gate-fusion parameter |
| `-B` | Cache-blocking parameter |
| `-S` | Random seed |
| `-V` | Run validation |
| `-h` | Display help |

**Scheduling strategies** (`-s`):

| Value | Description |
|---|---|
| `seq` | Sequential execution |
| `static` | Static work distribution |
| `mutex` | Dynamic scheduling using a mutex |
| `atomic` | Dynamic scheduling using atomic operations |

**Circuit types** (`-c`): `ghz`, `random`, `target`

**Entanglement topologies** (`-T`): `linear`, `circular`, `all`

> Not every option necessarily applies to every executable. The `-h` output is the authoritative reference.

## 8. Benchmarking

The Python scripts automate experiments: they launch the simulator with different configurations, collect execution measurements, and generate performance plots. Each script can be run independently from the project root.

### 8.1 Standard Pthreads benchmark

```bash
python scripts/scaling.py
```

### 8.2 Fused simulator benchmark

```bash
python scripts/scaling_fused.py
```

Example with selected statevector sizes and thread counts:

```bash
python scripts/scaling_fused.py --sizes 16 18 20 --threads 1 2 4 8
```

The supported arguments depend on the script. Inspect them with:

```bash
python scripts/scaling.py --help
python scripts/scaling_fused.py --help
```

### 8.3 Running a single configuration

For a single configuration, launch the executable directly instead of running a full benchmark script:

```bash
./build/qsim_fused.exe -n 18 -d 20 -t 4 \
    -s static -c random -T linear -r 3 -f 6
```

This is useful for testing a configuration, checking correctness, or collecting one measurement.

### 8.4 Benchmark output

```text
benchmarks/
├── results/
│   └── *.csv
└── plots/
    └── *.png
```

CSV files contain the raw measurements; PNG files contain the generated plots.

## 9. Performance Metrics

### Execution time

The wall-clock time T(p) required to execute a circuit with p threads. With r repetitions (`-r`), report the mean (or median) and the spread across runs.

### Speedup

```text
S(p) = T(1) / T(p)
```

T(1) is the sequential execution time and T(p) the execution time with p threads.

### Parallel efficiency

```text
E(p) = S(p) / p = T(1) / (p · T(p))
```

It measures how effectively the available threads are used. The ideal value is E(p) = 1.

### Amdahl's law (upper bound)

If a fraction f of the work is parallelizable, the achievable speedup is bounded by:

```text
S(p) ≤ 1 / ((1 − f) + f / p)          and          S(∞) = 1 / (1 − f)
```

Statevector kernels are largely memory-bound, so measured speedup typically saturates earlier than this bound, once memory bandwidth is exhausted.

### Arithmetic intensity

```text
AI = floating-point operations / bytes transferred to or from main memory     [FLOP/byte]
```

This metric characterizes the balance between computation and memory traffic. It is the x-axis of the Roofline model:

```text
P_attainable = min( P_peak , AI × B_mem )
```

P_peak is the peak compute rate and B_mem the memory bandwidth.

**Example: single-qubit gate.** Each amplitude pair needs a 2×2 complex matrix–vector product: 4 complex multiplications (6 FLOP each) and 2 complex additions (2 FLOP each), i.e. 28 FLOP. It reads and writes 2 complex values (64 bytes in total):

```text
AI(1 qubit) = 28 / 64 ≈ 0.44 FLOP/byte
```

This is firmly **memory-bound** on modern CPUs.

**Example: fused q-qubit gate.** A dense 2^q × 2^q matrix applied to a group of 2^q amplitudes costs 8·4^q − 2·2^q FLOP for 32·2^q bytes of traffic:

```text
AI(q) = (8·4^q − 2·2^q) / (32·2^q) = (8·2^q − 2) / 32  ≈  2^q / 4
```

For q = 1 this gives 0.44 FLOP/byte again. Fusion raises arithmetic intensity, but only by increasing total FLOPs, so the benefit holds only while the kernel stays memory-bound.

## 10. Validation

The simulator can check numerical consistency between implementations, for example:

```bash
./build/qsim_fused.exe -V
```

Validation can also be combined with a simulation configuration when supported:

```bash
./build/qsim_fused.exe -n 16 -d 10 -t 4 -V
```

Two statevectors, ψ (reference) and φ (optimized or parallel), are compared with the maximum absolute difference:

```text
ε_max = max over i of |ψᵢ − φᵢ|          (i = 0 … 2ⁿ − 1, |·| is the complex modulus)
```

Because floating-point addition is not associative, parallel and fused executions can legitimately differ at the level of machine precision. A run is considered correct when ε_max stays below a small tolerance (for double precision, around 1e-12 is typical for moderate circuit depths). The norm Σ|αᵢ|² = 1 should also be preserved up to the same tolerance.

## 11. Current Development Goals

- Evaluate scaling behavior across different statevector sizes.
- Compare static and dynamic scheduling strategies.
- Study the impact of gate fusion on arithmetic intensity.
- Investigate cache locality and memory bandwidth.
- Profile execution with CPU-oriented tools such as `perf`, Intel VTune, or gprof. (NVIDIA Nsight Systems targets GPU/CUDA workloads and is only relevant if a GPU backend is added.)
- Compare standard Pthreads execution with hybrid Pthreads/OpenMP parallelization.
- Investigate the trade-off between computational overhead and parallel performance.

## 12. Research Context

This project applies High-Performance Computing techniques to classical quantum-circuit simulation.

The central objective is to understand how CPU parallelism, workload distribution, and memory-hierarchy optimizations can accelerate statevector simulation, particularly as the number of qubits grows and the computational requirements increase exponentially.

## Author

**Maroua Ouldzmirli**

Artificial Intelligence and Data Science
École nationale Supérieure d'Informatique (ESI), Algiers

- GitHub: [@OzMaroua](https://github.com/OzMaroua)
- LinkedIn: [maroua-ouldzmirli](https://www.linkedin.com/in/maroua-ouldzmirli/)

---

*This project is developed for academic and research purposes as part of a High-Performance Computing project.*