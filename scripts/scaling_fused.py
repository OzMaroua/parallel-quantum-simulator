#!/usr/bin/env python3
"""
scaling_fused.py - Benchmark qsim_fused across state sizes and thread counts.

Collects the simulator's measurements, saves the complete CSV output,
and plots speedup and parallel efficiency.

Repository structure:

parallel-quantum-simulator/
├── build/
│   └── qsim_fused.exe
├── benchmarks/
│   ├── results/
│   └── plots/
└── scripts/
    └── scaling_fused.py

Examples:
    python scripts/scaling_fused.py

    python scripts/scaling_fused.py --sizes 16 18 20 --threads 1 2 4 8

    python scripts/scaling_fused.py --sizes 20 --threads 1 2 4 8 10 \
        --fusion 5 --depth 30

    python scripts/scaling_fused.py --sched atomic --fusion 4

    python scripts/scaling_fused.py --from-csv scaling_fused.csv

    python scripts/scaling_fused.py --exe build/qsim_fused.exe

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

# Project root: parent directory of scripts/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Main directories
BUILD_DIR = PROJECT_ROOT / "build"
RESULTS_DIR = PROJECT_ROOT / "benchmarks" / "results"
PLOTS_DIR = PROJECT_ROOT / "benchmarks" / "plots"

# Create output directories automatically
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CSV FORMAT
# ============================================================

HEADER = [
    "circuit", "n", "depth", "topology", "gates", "sched", "threads",
    "chunk", "reduce", "circ_ms", "red_ms", "speedup", "efficiency",
    "norm_err", "fuse", "block_bits", "ops", "ai_flop_per_byte",
    "gflops", "abs_speedup"
]


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Scaling experiments for qsim_fused.",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    default_exe = BUILD_DIR / (
        "qsim_fused.exe" if os.name == "nt" else "qsim_fused"
    )

    parser.add_argument(
        "--exe",
        type=Path,
        default=default_exe,
        help="Path to qsim_fused executable."
    )

    parser.add_argument(
        "--sizes", "--qubits",
        dest="sizes",
        nargs="+",
        type=int,
        default=[16, 18, 20],
        help="Number of qubits to test."
    )

    parser.add_argument(
        "--threads",
        nargs="+",
        type=int,
        default=[1, 2, 4, 8],
        help="Thread counts to test."
    )

    parser.add_argument("--depth", type=int, default=20)

    parser.add_argument("--reps", type=int, default=5)

    parser.add_argument(
        "--fusion",
        type=int,
        default=5,
        help="Fusion width K (1 disables fusion)."
    )

    parser.add_argument(
        "--topology",
        choices=["linear", "circular", "all"],
        default="linear"
    )

    parser.add_argument(
        "--sched",
        choices=["static", "mutex", "atomic"],
        default="static"
    )

    parser.add_argument("--chunk", type=int, default=4096)

    parser.add_argument("--seed", type=int, default=12345)

    parser.add_argument(
        "--out",
        default="scaling_fused",
        help="Output filename prefix (without extension)."
    )

    parser.add_argument(
        "--from-csv",
        type=Path,
        help="Load an existing CSV instead of running the simulator."
    )

    return parser.parse_args()


# ============================================================
# PATH RESOLUTION
# ============================================================

def resolve_input_path(path):
    """
    Resolve an input path.

    Relative paths are first checked against the current working
    directory, then against the project root.
    """

    path = Path(path).expanduser()

    if path.is_absolute():
        return path

    current_path = Path.cwd() / path

    if current_path.exists():
        return current_path.resolve()

    return (PROJECT_ROOT / path).resolve()


def find_exe(user_exe):
    """Find and validate the simulator executable."""

    exe_path = resolve_input_path(user_exe)

    if exe_path.is_file():
        return str(exe_path)

    # Also check PATH for executable names.
    located = shutil.which(str(user_exe))

    if located:
        return str(Path(located).resolve())

    sys.exit(
        f"Cannot find simulator: {user_exe}\n\n"
        f"Expected location: {exe_path}\n\n"
        "Compile qsim_fused.c first or specify --exe."
    )


def get_output_paths(output_prefix):
    """
    Construct CSV and plot output paths.

    By default:
        benchmarks/results/scaling_fused.csv
        benchmarks/plots/scaling_fused.png
    """

    prefix = Path(output_prefix)

    # Use only the filename portion of the prefix.
    # An absolute path or directory in --out does not override
    # the repository's standard output directories.
    name = prefix.stem

    if not name:
        name = "scaling_fused"

    csv_path = RESULTS_DIR / f"{name}.csv"
    plot_path = PLOTS_DIR / f"{name}.png"

    return csv_path, plot_path


# ============================================================
# SIMULATOR EXECUTION
# ============================================================

def run_one(exe, args, n, threads):
    """Run one configuration and return its CSV rows."""

    cmd = [
        exe,
        "-n", str(n),
        "-d", str(args.depth),
        "-t", str(threads),
        "-s", args.sched,
        "-c", "random",
        "-T", args.topology,
        "-k", str(args.chunk),
        "-r", str(args.reps),
        "-f", str(args.fusion),
        "-B", "0",
        "-b", "1",
        "-S", str(args.seed)
    ]

    print(
        f"[RUN] n={n}, threads={threads}, "
        f"scheduler={args.sched}, fusion={args.fusion}",
        flush=True
    )

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT
    )

    if result.returncode != 0:

        raise RuntimeError(
            f"Simulator failed with exit code {result.returncode}.\n"
            f"Command: {' '.join(cmd)}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )

    output_lines = [
        line.strip()
        for line in result.stdout.splitlines()
        if line.strip()
    ]

    if not output_lines:

        raise RuntimeError(
            "Simulator produced no output.\n"
            f"stderr:\n{result.stderr}"
        )

    rows = []

    # -T all may produce more than one CSV data row.
    for line in output_lines:

        values = next(csv.reader([line]))

        if len(values) != len(HEADER):

            raise RuntimeError(
                "Unexpected CSV format.\n"
                f"Expected {len(HEADER)} columns, got {len(values)}.\n"
                f"Output: {line}"
            )

        rows.append(dict(zip(HEADER, values)))

    return rows


# ============================================================
# BENCHMARK COLLECTION
# ============================================================

def collect(args):
    """Run all requested qubit/thread configurations."""

    exe = find_exe(args.exe)

    results = []

    print("=" * 60)
    print("QUANTUM SIMULATOR SCALING EXPERIMENT")
    print("=" * 60)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Logical processors reported by OS: {os.cpu_count()}")
    print(f"Executable: {exe}")
    print(f"Qubit sizes: {args.sizes}")
    print(f"Thread counts: {args.threads}")
    print(f"Circuit depth: {args.depth}")
    print(f"Scheduler: {args.sched}")
    print(f"Fusion width: {args.fusion}")
    print(f"Repetitions: {args.reps}")

    print()

    for n in args.sizes:

        for threads in args.threads:

            rows = run_one(exe, args, n, threads)

            results.extend(rows)

            for row in rows:

                print(
                    f"  topology={row['topology']:<8} "
                    f"circuit={float(row['circ_ms']):9.3f} ms  "
                    f"speedup={float(row['speedup']):6.2f}x  "
                    f"efficiency={float(row['efficiency']):6.2f}  "
                    f"AI={float(row['ai_flop_per_byte']):7.3f}  "
                    f"GFLOP/s={float(row['gflops']):7.3f}",
                    flush=True
                )

    return results


# ============================================================
# CSV HANDLING
# ============================================================

def save_csv(rows, filename):
    """Save all simulator measurements."""

    filename.parent.mkdir(parents=True, exist_ok=True)

    with open(filename, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=HEADER
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nResults saved to: {filename.resolve()}")


def load_csv(filename):
    """Load measurements from a previous experiment."""

    filename = resolve_input_path(filename)

    if not filename.is_file():

        sys.exit(f"CSV file not found: {filename}")

    with open(filename, newline="", encoding="utf-8") as f:

        rows = list(csv.DictReader(f))

    if not rows:
        sys.exit(f"No measurements found in: {filename}")

    return rows


# ============================================================
# GRAPH GENERATION
# ============================================================

def plot(rows, output_path):
    """Plot speedup and parallel efficiency."""

    try:

        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

    except ImportError:

        sys.exit(
            "matplotlib missing. Install it with: pip install matplotlib"
        )

    if not rows:
        sys.exit("No results available to plot.")

    sizes = sorted({
        int(r["n"]) for r in rows
    })

    threads = sorted({
        int(r["threads"]) for r in rows
    })

    topologies = sorted({
        r["topology"] for r in rows
    })

    schedulers = sorted({
        r["sched"] for r in rows
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    # --------------------------------------------------------
    # Speedup and efficiency curves
    # --------------------------------------------------------

    for n in sizes:

        for topology in topologies:

            points = [
                r for r in rows
                if int(r["n"]) == n
                and r["topology"] == topology
            ]

            points.sort(
                key=lambda r: int(r["threads"])
            )

            if not points:
                continue

            x = [
                int(r["threads"])
                for r in points
            ]

            speedup = [
                float(r["speedup"])
                for r in points
            ]

            efficiency = [
                float(r["efficiency"])
                for r in points
            ]

            label = f"n={n}, {topology}"

            ax1.plot(
                x,
                speedup,
                marker="o",
                label=label
            )

            ax2.plot(
                x,
                efficiency,
                marker="o",
                label=label
            )

    # --------------------------------------------------------
    # Ideal speedup reference
    # --------------------------------------------------------

    ax1.plot(
        threads,
        threads,
        "k--",
        linewidth=1,
        label="Ideal speedup"
    )

    # --------------------------------------------------------
    # Ideal efficiency reference
    # --------------------------------------------------------

    ax2.axhline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1,
        label="Ideal efficiency"
    )

    # --------------------------------------------------------
    # Axis formatting
    # --------------------------------------------------------

    for ax in (ax1, ax2):

        ax.set_xticks(threads)

        ax.set_xlabel(
            "Number of threads"
        )

        ax.grid(alpha=0.3)

        ax.legend(fontsize=8)

    ax1.set_ylabel("Speedup")

    ax1.set_title(
        "Speedup vs number of threads"
    )

    ax2.set_ylabel("Parallel efficiency")

    ax2.set_title(
        "Parallel efficiency vs number of threads"
    )

    scheduler_label = ", ".join(schedulers)

    fig.suptitle(
        f"qsim_fused scaling experiment ({scheduler_label})"
    )

    fig.tight_layout()

    # --------------------------------------------------------
    # Save figure
    # --------------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"\nPlot saved to: {output_path.resolve()}"
    )

    # --------------------------------------------------------
    # Best speedup per qubit count and topology
    # --------------------------------------------------------

    print("\nBest speedup:")

    for n in sizes:

        for topology in topologies:

            points = [
                r for r in rows
                if int(r["n"]) == n
                and r["topology"] == topology
            ]

            if not points:
                continue

            best = max(
                points,
                key=lambda r: float(r["speedup"])
            )

            print(
                f"  n={n}, {topology}: "
                f"{float(best['speedup']):.2f}x "
                f"at {best['threads']} threads "
                f"(efficiency={float(best['efficiency']):.2f})"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    csv_path, plot_path = get_output_paths(args.out)

    if args.from_csv:

        input_csv = resolve_input_path(args.from_csv)

        rows = load_csv(input_csv)

        print(
            f"Loaded {len(rows)} measurements from {input_csv}"
        )

    else:

        if any(n < 2 or n > 30 for n in args.sizes):

            sys.exit(
                "Qubit counts must be between 2 and 30."
            )

        if any(t < 1 for t in args.threads):

            sys.exit(
                "Thread counts must be at least 1."
            )

        if args.fusion < 1 or args.fusion > 6:

            sys.exit(
                "Fusion width must be between 1 and 6."
            )

        if args.reps < 1:

            sys.exit(
                "Repetitions must be at least 1."
            )

        if args.depth < 1:

            sys.exit(
                "Circuit depth must be at least 1."
            )

        if args.chunk < 1:

            sys.exit(
                "Chunk size must be at least 1."
            )

        rows = collect(args)

        save_csv(
            rows,
            csv_path
        )

    plot(
        rows,
        plot_path
    )


if __name__ == "__main__":

    main()