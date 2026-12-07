
#!/usr/bin/env python3
"""
experiments.py - Benchmark qsim_parallel across scaling and optimization experiments.

Experiments:
  1. Sequential vs parallel scaling
  2. Gate fusion: K = 2, 4, 6
  3. Cache blocking: block bits = 13, 14, 15
  4. Scheduling: static, mutex, atomic
  5. Dynamic chunk-size comparison

The simulator's -b 1 option enables sequential baselines.
The simulator's -r option performs repeated measurements and reports medians.

Usage from the project root:
    python scripts/experiments.py

    python scripts/experiments.py --sizes 18 20 22
    python scripts/experiments.py --threads 1 2 4 6 8 12
    python scripts/experiments.py --sizes 20 --reps 7

    python scripts/experiments.py --from-csv experiments.csv

Requirements:
    pip install matplotlib
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BUILD_DIR = PROJECT_ROOT / "build"
RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"
PLOTS_DIR = PROJECT_ROOT / "benchmarks" / "plots"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# SIMULATOR CSV FORMAT
# ============================================================

SIMULATOR_HEADER = [
    "circuit",
    "n",
    "depth",
    "topology",
    "gates",
    "sched",
    "threads",
    "chunk",
    "reduce",
    "circ_ms",
    "red_ms",
    "speedup",
    "efficiency",
    "norm_err",
    "fuse",
    "block_bits",
    "ops",
    "ai_flop_per_byte",
    "gflops",
    "abs_speedup"
]


# ============================================================
# EXPERIMENT CSV FORMAT
# ============================================================

CSV_FIELDS = [
    "experiment",
    "n",
    "depth",
    "circuit",
    "threads",
    "scheduler",
    "chunk",
    "fusion",
    "block_bits",
    "seq_ms",
    "par_ms",
    "speedup",
    "absolute_speedup",
    "efficiency",
    "norm_err",
    "gates",
    "ops",
    "ai_flop_per_byte",
    "gflops"
]


# ============================================================
# EXECUTABLE DISCOVERY
# ============================================================

def find_exe(user_exe=None):
    """Find qsim_parallel.exe."""

    if user_exe:
        candidate = Path(user_exe).expanduser()

        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate

        if candidate.is_file():
            return str(candidate.resolve())

        located = shutil.which(user_exe)

        if located:
            return located

        sys.exit(
            f"Cannot find simulator: {user_exe}\n"
            f"Checked: {candidate}"
        )

    candidates = [
        BUILD_DIR / "qsim_parallel.exe",
        BUILD_DIR / "qsim_parallel",
        PROJECT_ROOT / "qsim_parallel.exe",
        PROJECT_ROOT / "qsim_parallel"
    ]

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())

    sys.exit(
        "Cannot find qsim_parallel.\n"
        f"Expected it in: {BUILD_DIR}\n"
        "Compile the simulator or use --exe."
    )


# ============================================================
# RUN ONE SIMULATOR CONFIGURATION
# ============================================================

def run_simulator(exe, config, args):
    """
    Run qsim_parallel once.

    The simulator internally performs args.reps measurements
    and reports median execution times.
    """

    cmd = [
        exe,

        "-n", str(config["n"]),
        "-d", str(args.depth),

        "-t", str(config["threads"]),
        "-s", config["scheduler"],

        "-c", args.circuit,
        "-T", args.topology,

        "-k", str(config["chunk"]),

        "-f", str(config["fusion"]),
        "-B", str(config["block_bits"]),

        "-b", "1",
        "-r", str(args.reps),

        "-S", str(args.seed)
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT
    )

    if result.returncode != 0:
        raise RuntimeError(
            "\nSimulator execution failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"Return code: {result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )

    # Find the CSV data line.
    # Other simulator output, if present, is ignored.
    data_line = None

    for line in reversed(result.stdout.splitlines()):
        line = line.strip()

        if not line:
            continue

        values = next(csv.reader([line]))

        if len(values) == len(SIMULATOR_HEADER):
            data_line = line
            break

    if data_line is None:
        raise RuntimeError(
            "Could not find the simulator's 20-column CSV output.\n"
            f"Output:\n{result.stdout}"
        )

    values = next(csv.reader([data_line]))
    raw = dict(zip(SIMULATOR_HEADER, values))

    par_ms = float(raw["circ_ms"])
    relative_speedup = float(raw["speedup"])
    efficiency = float(raw["efficiency"])
    absolute_speedup = float(raw["abs_speedup"])

    if par_ms <= 0 or relative_speedup <= 0:
        raise RuntimeError(
            f"Invalid timing or speedup returned: {raw}"
        )

    # Sequential baseline for the SAME operation list.
    # This is useful for measuring parallelization efficiency.
    seq_ms = par_ms * relative_speedup

    return {
        "par_ms": par_ms,
        "seq_ms": seq_ms,
        "speedup": relative_speedup,
        "absolute_speedup": absolute_speedup,
        "efficiency": efficiency,
        "norm_err": float(raw["norm_err"]),
        "gates": int(raw["gates"]),
        "ops": int(raw["ops"]),
        "ai_flop_per_byte": float(raw["ai_flop_per_byte"]),
        "gflops": float(raw["gflops"])
    }


# ============================================================
# STORE ONE EXPERIMENT
# ============================================================

def benchmark(exe, args, rows, experiment, n,
              threads, scheduler="static", chunk=4096,
              fusion=1, block_bits=0):

    config = {
        "n": n,
        "threads": threads,
        "scheduler": scheduler,
        "chunk": chunk,
        "fusion": fusion,
        "block_bits": block_bits
    }

    result = run_simulator(exe, config, args)

    row = {
        "experiment": experiment,
        "n": n,
        "depth": args.depth,
        "circuit": args.circuit,
        "threads": threads,
        "scheduler": scheduler,
        "chunk": chunk if scheduler != "static" else 0,
        "fusion": fusion,
        "block_bits": block_bits,
        "seq_ms": result["seq_ms"],
        "par_ms": result["par_ms"],
        "speedup": result["speedup"],
        "absolute_speedup": result["absolute_speedup"],
        "efficiency": result["efficiency"],
        "norm_err": result["norm_err"],
        "gates": result["gates"],
        "ops": result["ops"],
        "ai_flop_per_byte": result["ai_flop_per_byte"],
        "gflops": result["gflops"]
    }

    rows.append(row)

    print(
        f"{experiment:<12} "
        f"n={n:<3} "
        f"T={threads:<2} "
        f"{scheduler:<6} "
        f"K={fusion} "
        f"B={block_bits:<2} "
        f"{result['par_ms']:10.2f} ms "
        f"speedup={result['speedup']:6.2f}x "
        f"absolute={result['absolute_speedup']:6.2f}x",
        flush=True
    )

    return row


# ============================================================
# EXPERIMENT 1: SEQUENTIAL VS PARALLEL SCALING
# ============================================================

def experiment_scaling(exe, args, rows):

    print("\n" + "=" * 75)
    print("EXPERIMENT 1: SEQUENTIAL VS PARALLEL SCALING")
    print("=" * 75)

    for n in args.sizes:

        for threads in args.threads:

            benchmark(
                exe, args, rows,
                experiment="scaling",
                n=n,
                threads=threads,
                scheduler="static",
                fusion=1,
                block_bits=0
            )


# ============================================================
# EXPERIMENT 2: GATE FUSION
# ============================================================

def experiment_fusion(exe, args, rows):

    print("\n" + "=" * 75)
    print("EXPERIMENT 2: GATE FUSION")
    print("=" * 75)

    for n in args.sizes:

        for fusion in args.fusion_widths:

            if fusion > n:
                continue

            benchmark(
                exe, args, rows,
                experiment="fusion",
                n=n,
                threads=args.opt_threads,
                scheduler="static",
                fusion=fusion,
                block_bits=0
            )


# ============================================================
# EXPERIMENT 3: CACHE BLOCKING
# ============================================================

def experiment_blocking(exe, args, rows):

    print("\n" + "=" * 75)
    print("EXPERIMENT 3: CACHE BLOCKING")
    print("=" * 75)

    for n in args.sizes:

        for block_bits in args.block_bits:

            if block_bits >= n:
                print(
                    f"Skipping B={block_bits} for n={n}: "
                    "block size must be smaller than the state size."
                )
                continue

            benchmark(
                exe, args, rows,
                experiment="blocking",
                n=n,
                threads=args.opt_threads,
                scheduler="static",
                fusion=1,
                block_bits=block_bits
            )


# ============================================================
# EXPERIMENT 4: SCHEDULING STRATEGIES
# ============================================================

def experiment_scheduling(exe, args, rows):

    print("\n" + "=" * 75)
    print("EXPERIMENT 4: SCHEDULING STRATEGIES")
    print("=" * 75)

    for n in args.sizes:

        # Static scheduling does not use a dynamic chunk.
        benchmark(
            exe, args, rows,
            experiment="scheduling",
            n=n,
            threads=args.opt_threads,
            scheduler="static",
            fusion=1,
            block_bits=0
        )

        # Compare mutex and atomic scheduling using
        # exactly the same chunk sizes.
        for scheduler in ["mutex", "atomic"]:

            for chunk in args.chunks:

                benchmark(
                    exe, args, rows,
                    experiment="scheduling",
                    n=n,
                    threads=args.opt_threads,
                    scheduler=scheduler,
                    chunk=chunk,
                    fusion=1,
                    block_bits=0
                )


# ============================================================
# RUN ALL EXPERIMENTS
# ============================================================

def collect(args):

    exe = find_exe(args.exe)

    rows = []

    print(f"Executable: {exe}")
    print(f"Logical processors: {os.cpu_count()}")
    print(f"State sizes: {args.sizes}")
    print(f"Scaling threads: {args.threads}")
    print(f"Optimization threads: {args.opt_threads}")
    print(f"Depth: {args.depth}")
    print(f"Repetitions per configuration: {args.reps}")
    print(f"Circuit: {args.circuit}")
    print(f"Topology: {args.topology}")

    experiment_scaling(exe, args, rows)
    experiment_fusion(exe, args, rows)
    experiment_blocking(exe, args, rows)
    experiment_scheduling(exe, args, rows)

    return rows


# ============================================================
# CSV HANDLING
# ============================================================

def save_csv(rows, filename):

    path = Path(filename)

    if not path.is_absolute():
        path = RESULTS_DIR / path

    if path.suffix.lower() != ".csv":
        path = path.with_suffix(".csv")

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV saved to: {path.resolve()}")


def load_csv(filename):

    path = Path(filename)

    if not path.is_absolute():

        candidates = [
            PROJECT_ROOT / path,
            RESULTS_DIR / path
        ]

        for candidate in candidates:
            if candidate.is_file():
                path = candidate
                break

    if not path.is_file():
        sys.exit(f"CSV file not found: {path}")

    rows = []

    with open(path, newline="", encoding="utf-8") as file:

        for row in csv.DictReader(file):

            for key in [
                "n", "depth", "threads", "chunk",
                "fusion", "block_bits", "gates", "ops"
            ]:
                row[key] = int(row[key])

            for key in [
                "seq_ms", "par_ms", "speedup",
                "absolute_speedup", "efficiency",
                "norm_err", "ai_flop_per_byte", "gflops"
            ]:
                row[key] = float(row[key])

            rows.append(row)

    if not rows:
        sys.exit("CSV contains no benchmark results.")

    print(f"Loaded {len(rows)} results from {path.resolve()}")

    return rows


# ============================================================
# GRAPH GENERATION
# ============================================================

def plot_results(rows, output_prefix):

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

    except ImportError:
        sys.exit("Install matplotlib using: pip install matplotlib")

    if not rows:
        sys.exit("No results available to plot.")

    sizes = sorted({row["n"] for row in rows})

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 10)
    )

    ax_scaling, ax_fusion, ax_blocking, ax_sched = axes.flat

    # --------------------------------------------------------
    # 1. Scaling: speedup vs threads
    # --------------------------------------------------------

    scaling_rows = [
        row for row in rows
        if row["experiment"] == "scaling"
    ]

    for n in sizes:

        points = sorted(
            [r for r in scaling_rows if r["n"] == n],
            key=lambda r: r["threads"]
        )

        if not points:
            continue

        x = [r["threads"] for r in points]
        y = [r["speedup"] for r in points]

        ax_scaling.plot(
            x, y,
            marker="o",
            label=f"n={n}"
        )

    thread_values = sorted({
        r["threads"] for r in scaling_rows
    })

    if thread_values:
        ax_scaling.plot(
            thread_values,
            thread_values,
            "k--",
            label="Ideal speedup"
        )

    ax_scaling.set_title("Sequential vs parallel scaling")
    ax_scaling.set_xlabel("Number of threads")
    ax_scaling.set_ylabel("Speedup")
    ax_scaling.grid(alpha=0.3)
    ax_scaling.legend()

    # --------------------------------------------------------
    # 2. Fusion: absolute speedup vs fusion width
    # --------------------------------------------------------

    fusion_rows = [
        row for row in rows
        if row["experiment"] == "fusion"
    ]

    for n in sizes:

        points = sorted(
            [r for r in fusion_rows if r["n"] == n],
            key=lambda r: r["fusion"]
        )

        if not points:
            continue

        x = [r["fusion"] for r in points]
        y = [r["absolute_speedup"] for r in points]

        ax_fusion.plot(
            x, y,
            marker="o",
            label=f"n={n}"
        )

    ax_fusion.set_title("Gate fusion")
    ax_fusion.set_xlabel("Fusion width K")
    ax_fusion.set_ylabel("Speedup vs unfused sequential")
    ax_fusion.set_xticks(sorted({
        r["fusion"] for r in fusion_rows
    }))
    ax_fusion.grid(alpha=0.3)
    ax_fusion.legend()

    # --------------------------------------------------------
    # 3. Blocking: absolute speedup vs block bits
    # --------------------------------------------------------

    blocking_rows = [
        row for row in rows
        if row["experiment"] == "blocking"
    ]

    for n in sizes:

        points = sorted(
            [r for r in blocking_rows if r["n"] == n],
            key=lambda r: r["block_bits"]
        )

        if not points:
            continue

        x = [r["block_bits"] for r in points]
        y = [r["absolute_speedup"] for r in points]

        ax_blocking.plot(
            x, y,
            marker="o",
            label=f"n={n}"
        )

    ax_blocking.set_title("Cache blocking")
    ax_blocking.set_xlabel("Block exponent B (block = 2^B amplitudes)")
    ax_blocking.set_ylabel("Speedup vs unfused sequential")
    ax_blocking.grid(alpha=0.3)
    ax_blocking.legend()

    # --------------------------------------------------------
    # 4. Scheduling: parallel execution time
    # --------------------------------------------------------

    scheduling_rows = [
        row for row in rows
        if row["experiment"] == "scheduling"
    ]

    if scheduling_rows:

        # Plot one group per state size.
        # Labels distinguish scheduler and chunk size.
        for n in sizes:

            points = [
                r for r in scheduling_rows
                if r["n"] == n
            ]

            labels = [
                (
                    f"{r['scheduler']}\n"
                    f"k={r['chunk']}"
                    if r["scheduler"] != "static"
                    else "static"
                )
                for r in points
            ]

            values = [r["par_ms"] for r in points]

            positions = list(range(len(labels)))

            ax_sched.plot(
                positions,
                values,
                marker="o",
                label=f"n={n}"
            )

            ax_sched.set_xticks(positions)
            ax_sched.set_xticklabels(
                labels,
                rotation=35,
                ha="right",
                fontsize=8
            )

    ax_sched.set_title("Scheduling strategy comparison")
    ax_sched.set_ylabel("Parallel execution time (ms)")
    ax_sched.set_xlabel("Scheduler and dynamic chunk size")
    ax_sched.grid(alpha=0.3)
    ax_sched.legend()

    # --------------------------------------------------------
    # Figure layout and saving
    # --------------------------------------------------------

    fig.suptitle(
        "Quantum Statevector Simulator - Performance Experiments",
        fontsize=14
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    filename = Path(output_prefix)

    if not filename.is_absolute():
        filename = PLOTS_DIR / filename

    if filename.suffix.lower() != ".png":
        filename = filename.with_suffix(".png")

    filename.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nPlot saved to: {filename.resolve()}")

    # --------------------------------------------------------
    # Best configuration summary
    # --------------------------------------------------------

    print("\nBEST RESULTS")
    print("-" * 65)

    for experiment in [
        "scaling", "fusion", "blocking", "scheduling"
    ]:

        points = [
            r for r in rows
            if r["experiment"] == experiment
        ]

        if not points:
            continue

        best = max(
            points,
            key=lambda r: r["absolute_speedup"]
        )

        print(
            f"{experiment:<12} "
            f"n={best['n']} "
            f"T={best['threads']} "
            f"scheduler={best['scheduler']} "
            f"K={best['fusion']} "
            f"B={best['block_bits']} "
            f"absolute speedup={best['absolute_speedup']:.2f}x"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--exe",
        help="Path to qsim_parallel.exe."
    )

    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[18, 20, 22],
        help="Number of qubits."
    )

    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 2, 4, 6, 8, 12],
        help="Thread counts for scaling experiment."
    )

    parser.add_argument(
        "--opt-threads",
        type=int,
        default=4,
        help="Thread count for fusion, blocking and scheduling tests."
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=20,
        help="Circuit depth."
    )

    parser.add_argument(
        "--reps",
        type=int,
        default=5,
        help="Number of repetitions inside the simulator."
    )

    parser.add_argument(
        "--circuit",
        choices=["random", "ghz", "target"],
        default="random"
    )

    parser.add_argument(
        "--topology",
        choices=["linear", "circular", "all"],
        default="linear"
    )

    parser.add_argument(
        "--fusion-widths",
        type=int,
        nargs="+",
        default=[2, 4, 6]
    )

    parser.add_argument(
        "--block-bits",
        type=int,
        nargs="+",
        default=[13, 14, 15]
    )

    parser.add_argument(
        "--chunks",
        type=int,
        nargs="+",
        default=[1024, 4096]
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--out",
        default="experiments",
        help="Output filename prefix."
    )

    parser.add_argument(
        "--from-csv",
        help="Plot existing CSV results without rerunning."
    )

    args = parser.parse_args()

    if args.from_csv:

        rows = load_csv(args.from_csv)

    else:

        if any(n < 2 or n > 30 for n in args.sizes):
            sys.exit("Qubit counts must be between 2 and 30.")

        if any(t < 1 for t in args.threads):
            sys.exit("Thread counts must be positive.")

        if args.opt_threads < 1:
            sys.exit("--opt-threads must be positive.")

        if args.depth < 1 or args.reps < 1:
            sys.exit("Depth and repetitions must be positive.")

        if any(k < 2 or k > 6 for k in args.fusion_widths):
            sys.exit("Fusion widths must be between 2 and 6.")

        if any(b < 2 for b in args.block_bits):
            sys.exit("Block bits must be at least 2.")

        if any(k < 1 for k in args.chunks):
            sys.exit("Chunk sizes must be positive.")

        rows = collect(args)

        save_csv(rows, args.out)

    plot_results(rows, args.out)


if __name__ == "__main__":
    main()
