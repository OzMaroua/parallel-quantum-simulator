
# Parallel Quantum Statevector Simulator

A high-performance quantum circuit simulator implemented in C, exploring parallel computing techniques for accelerating quantum statevector simulation on classical CPUs.

The project focuses on parallel gate execution, gate fusion, cache optimization, and performance evaluation using Pthreads and OpenMP.

## Overview

Quantum statevector simulation represents the state of an \(n\)-qubit quantum system as a complex vector of \(2^n\) amplitudes:

\[
|\psi\rangle = \sum_{i=0}^{2^n-1} \alpha_i |i\rangle
\]

Each quantum gate transforms this vector through matrix operations. As the number of qubits increases, the memory and computational requirements grow exponentially.

This project investigates how parallel programming techniques can improve simulation performance and scalability on multicore CPUs.

## Features

- **Statevector simulation:** Complex-valued state representation using double precision.
- **Quantum gates:** Hadamard (H), Pauli-X/Y/Z, rotation gates (RX/RY/RZ), CNOT, and CZ.
- **Parallel execution:** Multithreaded gate application using Pthreads.
- **Scheduling strategies:**
  - Sequential execution
  - Static scheduling
  - Mutex-based scheduling
  - Atomic scheduling
- **Gate fusion:** Combines consecutive compatible gates into larger matrix operations.
- **Cache blocking:** Improves memory locality during gate execution.
- **Parallel matrix construction:** OpenMP parallelization of independent operations in fused matrix construction.
- **Parallel validation:** Parallel maximum-difference calculation.
- **Performance analysis:** Execution time, speedup, parallel efficiency, and computational intensity measurements.

## Project Structure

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

## Technologies

| Technology | Purpose |
|---|---|
| C | Core simulator implementation |
| Pthreads | Multithreaded statevector execution |
| OpenMP | Parallel matrix construction and validation |
| Python | Benchmark automation and visualization |
| NumPy | Numerical data processing |
| Matplotlib | Performance plots |
| GCC | Compilation |

## Requirements

- GCC compiler with C11 support
- Pthreads
- OpenMP support for the hybrid implementation
- Python 3.9+
- NumPy
- Matplotlib

Install Python dependencies:

```bash
python -m pip install numpy matplotlib
```

## Compilation

Run the following commands from the project root.

### Standard Pthreads implementation

```bash
gcc -O3 -march=native -pthread src/qsim_fused.c -o build/qsim_fused.exe -lm
```

### Hybrid Pthreads + OpenMP implementation

```bash
gcc -O3 -march=native -fopenmp -pthread src/qsim_hybrid_parallel.c -o build/qsim_hybrid_parallel.exe -lm
```

On Windows, these commands can be executed using the MSYS2 UCRT64 GCC toolchain from PowerShell or its terminal.

## Running the Simulator

Example:

```bash
./build/qsim_fused.exe -n 16 -d 10 -t 4 -s static -c random -T linear -r 3 -f 6
```

Parameters:

| Option | Description |
|---|---|
| `-n` | Number of qubits |
| `-d` | Circuit depth |
| `-t` | Number of threads |
| `-s` | Scheduling strategy |
| `-c` | Circuit type |
| `-T` | Entanglement topology |
| `-r` | Number of repetitions |
| `-f` | Gate fusion parameter |
| `-B` | Cache-blocking parameter |
| `-S` | Random seed |
| `-V` | Run validation |
| `-h` | Display help |

Available scheduling strategies include `seq`, `static`, `mutex`, and `atomic`.

Available circuit types include `ghz`, `random`, and `target`.

Available topologies include `linear`, `circular`, and `all`.

For the exact supported options, run:

```bash
./build/qsim_fused.exe -h
```

## Benchmarking

Python scripts automate performance experiments by executing the simulator with different configurations and collecting its output.

### Standard scaling benchmark

```bash
python scripts/scaling.py
```

### Fused simulator benchmark

```bash
python scripts/scaling_fused.py
```

Example experiment:

```bash
python scripts/scaling_fused.py --sizes 16 18 20 --threads 1 2 4 8
```

The benchmark scripts collect measurements and generate performance plots.

Results are organized into:

```text
benchmarks/
├── results/
│   └── *.csv
└── plots/
    └── *.png
```

## Performance Metrics

The project evaluates performance using the following metrics.

**Execution time**

Measures the time required to execute the quantum circuit.

**Speedup**

\[
S(p) = \frac{T(1)}{T(p)}
\]

where \(T(1)\) is the sequential execution time and \(T(p)\) is the execution time using \(p\) threads.

**Parallel efficiency**

\[
E(p) = \frac{S(p)}{p}
\]

This measures how effectively the available threads are utilized.

**Computational intensity**

\[
AI = \frac{\text{Floating-point operations}}{\text{Bytes transferred}}
\]

This helps characterize the balance between computation and memory traffic.

## Validation

The simulator can be checked against its sequential implementation using:

```bash
./build/qsim_fused.exe -V
```

Validation checks help ensure that parallel execution and optimization techniques preserve numerical correctness.

## Current Development Goals

- Evaluate scaling behavior across different statevector sizes.
- Compare scheduling strategies.
- Study the impact of gate fusion on computational intensity.
- Investigate cache locality and memory bandwidth.
- Profile execution using NVIDIA Nsight Systems and other profiling tools where supported.
- Compare standard Pthreads execution with hybrid Pthreads/OpenMP parallelization.

## Research Context

This project is part of an exploration of High-Performance Computing techniques applied to quantum computing.

The central objective is to understand how CPU parallelism and memory-hierarchy optimizations can accelerate classical simulation of quantum circuits, particularly as statevector sizes increase exponentially with the number of qubits.

## Author

**Maroua Ouldzmirli**

Computer Science — Artificial Intelligence and Data Science

École nationale Supérieure d'Informatique (ESI), Algiers

- GitHub: [@OzMaroua](https://github.com/OzMaroua)
- LinkedIn: [maroua-ouldzmirli](https://www.linkedin.com/in/maroua-ouldzmirli/)

---

*This project is developed for academic and research purposes as part of a High-Performance Computing project.*
