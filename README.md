# Parallel Quantum Statevector Simulator

A high-performance quantum circuit simulator implemented in C, exploring parallel computing techniques for accelerating statevector simulation on multicore CPUs.

The project investigates several optimization strategies, including **Pthreads-based parallel execution, gate fusion, cache blocking, and hybrid Pthreads/OpenMP parallelization**. It also provides benchmarking scripts to evaluate execution time, scalability, and the impact of different parallelization strategies.

## 1. Overview

An \(n\)-qubit quantum system is represented by a complex statevector containing \(2^n\) amplitudes:

\[
|\psi\rangle = \sum_{i=0}^{2^n-1}\alpha_i|i\rangle
\]

Each quantum gate transforms the statevector through matrix operations. Since the statevector size grows exponentially with the number of qubits, both memory consumption and computational cost become significant as the system size increases.

This project explores how multicore CPU architectures can be used to accelerate quantum circuit simulation through parallel execution and memory-hierarchy optimizations.

## 2. Features

- **Statevector simulation:** Complex-valued state representation using double precision.
- **Quantum gates:** Hadamard (H), Pauli-X/Y/Z, rotation gates (RX/RY/RZ), CNOT, and CZ.
- **Pthreads parallelization:** Multithreaded statevector gate execution.
- **Scheduling strategies:** Sequential, static, mutex-based dynamic, and atomic dynamic scheduling.
- **Gate fusion:** Combines consecutive compatible gates into larger matrix operations.
- **Cache blocking:** Divides matrix operations into smaller tiles to investigate memory locality.
- **Hybrid parallelization:** Combines Pthreads and OpenMP for selected operations, including fused matrix construction and validation.
- **Parallel validation:** Parallel maximum-difference calculation.
- **Performance evaluation:** Execution time, speedup, parallel efficiency, and computational intensity analysis.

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
| C | Core simulator implementation |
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
- OpenMP support for the hybrid implementation

### Python environment

- Python 3.9+
- NumPy
- Matplotlib

Install the Python dependencies:

```bash
python -m pip install numpy matplotlib
```

### Windows compatibility

On Windows, the C implementations can be compiled using the **MSYS2 UCRT64 GCC toolchain**. The commands below can be executed from PowerShell when GCC is available in the system PATH.

## 6. Compilation

Run the following commands from the project root.

First, create the build directory if it does not already exist:

```bash
mkdir build
```

### 6.1 Standard Pthreads implementation

Compile the standard fused simulator:

```bash
gcc -O3 -march=native -pthread \
    src/qsim_fused.c \
    -o build/qsim_fused.exe \
    -lm
```

This implementation uses Pthreads for parallel execution and supports the simulator's scheduling and gate-fusion options.

### 6.2 Hybrid Pthreads + OpenMP implementation

Compile the hybrid implementation:

```bash
gcc -O3 -march=native -fopenmp -pthread \
    src/qsim_hybrid_parallel.c \
    -o build/qsim_hybrid_parallel.exe \
    -lm
```

This version combines Pthreads and OpenMP to parallelize different parts of the computation.

**Important:** The two executables are independent. Compiling one does not compile the other.

## 7. Running the Simulators Independently

Each executable can be launched directly, without running a benchmark script.

### 7.1 Standard Pthreads simulator

Example:

```bash
./build/qsim_fused.exe -n 16 -d 10 -t 4 \
    -s static -c random -T linear -r 3 -f 6
```

### 7.2 Hybrid simulator

Example:

```bash
./build/qsim_hybrid_parallel.exe -n 16 -d 10 -t 4 \
    -s static -c random -T linear -r 3 -f 6
```

The exact options supported by each executable should be checked independently using its help command:

```bash
./build/qsim_fused.exe -h
```

```bash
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

Available scheduling strategies:

- `seq`: Sequential execution
- `static`: Static work distribution
- `mutex`: Dynamic scheduling using a mutex
- `atomic`: Dynamic scheduling using atomic operations

Available circuit types:

- `ghz`
- `random`
- `target`

Available entanglement topologies:

- `linear`
- `circular`
- `all`

Not every option necessarily applies to every executable. Use the corresponding `-h` output as the authoritative list.

## 8. Benchmarking

The Python scripts automate experiments by launching the simulator with different configurations, collecting execution measurements, and generating performance plots.

Each benchmark script can be executed independently.

### 8.1 Standard Pthreads benchmark

To evaluate the standard simulator:

```bash
python scripts/scaling.py
```

This script runs the standard scaling experiments and organizes the collected measurements and plots in the benchmark directories.

### 8.2 Fused simulator benchmark

To evaluate the fused simulator:

```bash
python scripts/scaling_fused.py
```

An example experiment with selected statevector sizes and thread counts:

```bash
python scripts/scaling_fused.py --sizes 16 18 20 --threads 1 2 4 8
```

The supported arguments depend on the benchmark script. Use its Python help option to inspect them:

```bash
python scripts/scaling.py --help
```

```bash
python scripts/scaling_fused.py --help
```

### 8.3 Running individual benchmark configurations

For a single configuration, launch the relevant executable directly with the desired parameters rather than running the complete benchmark script.

For example:

```bash
./build/qsim_fused.exe -n 18 -d 20 -t 4 \
    -s static -c random -T linear -r 3 -f 6
```

This is useful for testing a configuration, checking correctness, or collecting an individual execution measurement.

### 8.4 Benchmark output

Benchmark scripts organize their outputs as follows:

```text
benchmarks/
├── results/
│   └── *.csv
└── plots/
    └── *.png
```

CSV files contain the collected measurements, while PNG files contain the generated performance visualizations.

## 9. Performance Metrics

The project evaluates performance using several metrics.

### Execution time

The time required to execute a quantum circuit.

### Speedup

\[
S(p)=\frac{T(1)}{T(p)}
\]

where \(T(1)\) is the sequential execution time and \(T(p)\) is the execution time using \(p\) threads.

### Parallel efficiency

\[
E(p)=\frac{S(p)}{p}
\]

This measures how effectively the available threads are utilized.

### Computational intensity

\[
AI=\frac{\text{Floating-point operations}}
{\text{Bytes transferred}}
\]

This metric helps characterize the balance between computation and memory traffic.

## 10. Validation

The simulator provides a validation option to check numerical consistency between implementations.

For example:

```bash
./build/qsim_fused.exe -V
```

The validation option can also be combined with a simulation configuration when supported:

```bash
./build/qsim_fused.exe -n 16 -d 10 -t 4 -V
```

Validation helps ensure that parallel execution and optimization techniques preserve numerical correctness.

## 11. Current Development Goals

- Evaluate scaling behavior across different statevector sizes.
- Compare static and dynamic scheduling strategies.
- Study the impact of gate fusion on computational intensity.
- Investigate cache locality and memory bandwidth.
- Profile execution using NVIDIA Nsight Systems and other profiling tools where supported.
- Compare standard Pthreads execution with hybrid Pthreads/OpenMP parallelization.
- Investigate the trade-off between computational overhead and parallel performance.

## 12. Research Context

This project explores the application of High-Performance Computing techniques to classical quantum circuit simulation.

The central objective is to understand how CPU parallelism, workload distribution, and memory-hierarchy optimizations can accelerate statevector simulation, particularly as the number of qubits increases and the computational requirements grow exponentially.

## Author

**Maroua Ouldzmirli**

Computer Science — Artificial Intelligence and Data Science  
École nationale Supérieure d'Informatique (ESI), Algiers

- GitHub: [@OzMaroua](https://github.com/OzMaroua)
- LinkedIn: [maroua-ouldzmirli](https://www.linkedin.com/in/maroua-ouldzmirli/)

---

*This project is developed for academic and research purposes as part of a High-Performance Computing project.*