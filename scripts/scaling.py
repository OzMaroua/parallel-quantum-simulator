
#!/usr/bin/env python3
"""
scaling.py - Run qsim for several state sizes and thread counts.

Saves benchmark results to CSV and plots speedup / efficiency
against the number of threads.

Repository structure:
    parallel-quantum-simulator/
    ├── build/
    │   └── qsim_fused.exe
    ├── scripts/
    │   └── scaling.py
    └── benchmarks/
        ├── results/
        └── plots/

Usage (from project root):
    python scripts/scaling.py

    python scripts/scaling.py --sizes 16 20 22 --threads 1 2 4 6 8 16 --reps 5

    python scripts/scaling.py --sched mutex

    python scripts/scaling.py --from-csv benchmarks/results/scaling.csv

Requirements:
    Python 3.8+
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
# CSV CONFIGURATION
# ============================================================

CSV_FIELDS = [
    "n",
    "threads",
    "sched",
    "seq_ms",
    "par_ms",
    "speedup",
    "efficiency"
]


# ============================================================
# EXECUTABLE DISCOVERY
# ============================================================

def find_exe(user_exe=None):
    """Find the simulator executable."""

    if user_exe:
        candidate = Path(user_exe).expanduser()

        # Relative user paths are interpreted from the project root.
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate

        if candidate.is_file():
            return str(candidate.resolve())

        located = shutil.which(user_exe)
        if located:
            return located

        sys.exit(
            f"Cannot find simulator: {user_exe}\n"
            f"Checked: {candidate}\n"
            "Compile the simulator first or provide a valid --exe path."
        )

    # Default executable locations
    candidates = [
        BUILD_DIR / "qsim_fused.exe",
        BUILD_DIR / "qsim.exe",
        BUILD_DIR / "qsim",
        PROJECT_ROOT / "qsim.exe",
        PROJECT_ROOT / "qsim"
    ]

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())

    sys.exit(
        "Cannot find the qsim executable.\n"
        f"Expected it in: {BUILD_DIR}\n"
        "Compile the simulator first or specify --exe."
    )


# ============================================================
# SIMULATOR EXECUTION
# ============================================================


def run(exe, args):
    """Run qsim once and return its CSV output as a dictionary."""

    cmd = [exe] + args

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"qsim failed with exit code {result.returncode}.\n"
            f"Command: {' '.join(cmd)}\n"
            f"stderr:\n{result.stderr}"
        )

    output_lines = [
        line.strip()
        for line in result.stdout.splitlines()
        if line.strip()
    ]

    if not output_lines:
        raise RuntimeError(
            "qsim produced no output.\n"
            f"Command: {' '.join(cmd)}"
        )

    line = output_lines[-1]
    values = next(csv.reader([line]))

    # Current qsim_fused output format: 20 columns
    header = [
        "circuit", "n", "depth", "topology", "gates",
        "sched", "threads", "chunk", "reduce",
        "circ_ms", "red_ms", "speedup", "efficiency",
        "norm_err", "fuse", "block_bits", "ops",
        "ai_flop_per_byte", "gflops", "abs_speedup"
    ]

    if len(values) != len(header):
        raise RuntimeError(
            "Unexpected simulator CSV format.\n"
            f"Expected {len(header)} columns, received {len(values)}.\n"
            f"Output: {line}"
        )

    return dict(zip(header, values))

# ============================================================
# BENCHMARK COLLECTION
# ============================================================

def collect(args):
    """Run sequential baselines and parallel configurations."""

    exe = find_exe(args.exe)
    rows = []

    print(f"Executable: {exe}")
    print(f"Logical processors reported by OS: {os.cpu_count()}")
    print(f"Scheduler: {args.sched}")
    print()

    for n in args.sizes:

        # ----------------------------------------------------
        # Sequential baseline
        # ----------------------------------------------------

        baseline = run(
            exe,
            [
                "-n", str(n),
                "-d", str(args.depth),
                "-s", "seq",
                "-r", str(args.reps),
                "-c", args.circuit
            ]
        )

        seq_ms = float(baseline["circ_ms"])

        print(
            f"n={n:<3} sequential: {seq_ms:9.2f} ms",
            flush=True
        )

        # ----------------------------------------------------
        # Parallel configurations
        # ----------------------------------------------------

        for threads in args.threads:

            result = run(
                exe,
                [
                    "-n", str(n),
                    "-d", str(args.depth),
                    "-t", str(threads),
                    "-s", args.sched,
                    "-b", "0",
                    "-r", str(args.reps),
                    "-c", args.circuit
                ]
            )

            par_ms = float(result["circ_ms"])

            if par_ms <= 0:
                raise RuntimeError(
                    f"Invalid parallel execution time: {par_ms}"
                )

            speedup = seq_ms / par_ms
            efficiency = speedup / threads

            row = {
                "n": n,
                "threads": threads,
                "sched": args.sched,
                "seq_ms": seq_ms,
                "par_ms": par_ms,
                "speedup": speedup,
                "efficiency": efficiency
            }

            rows.append(row)

            print(
                f"n={n:<3} "
                f"T={threads:<3} "
                f"{args.sched:<7} "
                f"{par_ms:9.2f} ms  "
                f"speedup {speedup:5.2f}x  "
                f"eff {efficiency:5.2f}",
                flush=True
            )

    return rows


# ============================================================
# CSV HANDLING
# ============================================================

def save_csv(rows, filename):
    """Save benchmark results in the results directory."""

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

    print(f"\nResults saved to: {path.resolve()}")


def load_csv(filename):
    """Load measurements from an existing CSV."""

    path = Path(filename)

    if not path.is_absolute():
        # First interpret paths relative to the project root.
        root_candidate = PROJECT_ROOT / path

        # Otherwise, look inside the results directory.
        results_candidate = RESULTS_DIR / path

        if root_candidate.is_file():
            path = root_candidate
        elif results_candidate.is_file():
            path = results_candidate

    if not path.is_file():
        sys.exit(f"CSV file not found: {path}")

    rows = []

    with open(path, newline="", encoding="utf-8") as file:
        for result in csv.DictReader(file):
            rows.append({
                "n": int(result["n"]),
                "threads": int(result["threads"]),
                "sched": result["sched"],
                "seq_ms": float(result["seq_ms"]),
                "par_ms": float(result["par_ms"]),
                "speedup": float(result["speedup"]),
                "efficiency": float(result["efficiency"])
            })

    if not rows:
        sys.exit(f"No benchmark data found in: {path}")

    print(f"Loaded {len(rows)} measurements from: {path.resolve()}")

    return rows


# ============================================================
# GRAPH GENERATION
# ============================================================

def plot(rows, output_prefix):
    """Generate speedup and parallel efficiency plots."""

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

    except ImportError:
        sys.exit(
            "matplotlib is missing.\n"
            "Install it using: pip install matplotlib"
        )

    if not rows:
        sys.exit("No results available to plot.")

    cores = os.cpu_count() or 0

    sizes = sorted({row["n"] for row in rows})
    threads = sorted({row["threads"] for row in rows})
    schedulers = sorted({row["sched"] for row in rows})

    # --------------------------------------------------------
    # Create figure
    # --------------------------------------------------------

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12, 4.6)
    )

    # --------------------------------------------------------
    # Plot each state size
    # --------------------------------------------------------

    for n in sizes:

        points = sorted(
            (row for row in rows if row["n"] == n),
            key=lambda row: row["threads"]
        )

        # Statevector memory footprint:
        # 2^n complex double amplitudes = 16 * 2^n bytes.
        memory_mb = 16 * (2 ** n) / (2 ** 20)

        label = f"n={n} ({memory_mb:g} MB)"

        x = [point["threads"] for point in points]

        speedup = [
            point["speedup"]
            for point in points
        ]

        efficiency = [
            point["efficiency"]
            for point in points
        ]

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
    # Ideal performance references
    # --------------------------------------------------------

    ax1.plot(
        threads,
        threads,
        "k--",
        linewidth=1,
        label="Ideal speedup"
    )

    ax2.axhline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1,
        label="Ideal efficiency"
    )

    # --------------------------------------------------------
    # Axes formatting
    # --------------------------------------------------------

    for ax in (ax1, ax2):

        if cores:
            ax.axvline(
                cores,
                color="gray",
                linestyle=":",
                linewidth=1.2
            )

            ax.text(
                cores,
                ax.get_ylim()[1] * 0.97,
                f" {cores} logical cores",
                color="gray",
                va="top",
                fontsize=8
            )

        ax.set_xticks(threads)
        ax.set_xlabel("Number of threads")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    ax1.set_ylabel("Speedup (T_seq / T_par)")
    ax1.set_title("Speedup vs number of threads")

    ax2.set_ylabel("Parallel efficiency (speedup / threads)")
    ax2.set_title("Parallel efficiency")

    # --------------------------------------------------------
    # Figure title and layout
    # --------------------------------------------------------

    scheduler_label = ", ".join(schedulers)

    fig.suptitle(
        f"qsim scaling experiment ({scheduler_label} scheduling)"
    )

    fig.tight_layout()

    # --------------------------------------------------------
    # Save graph
    # --------------------------------------------------------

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
    # Performance summary
    # --------------------------------------------------------

    print("\nSummary (best speedup per state size):")

    for n in sizes:

        points = [
            row for row in rows
            if row["n"] == n
        ]

        best = max(
            points,
            key=lambda row: row["speedup"]
        )

        print(
            f"  n={n}: "
            f"{best['speedup']:.2f}x at "
            f"{best['threads']} threads "
            f"(efficiency {best['efficiency']:.2f})"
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
        help="Path to qsim executable (auto-detected in build/)."
    )

    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[16, 20, 22],
        help="Qubit counts."
    )

    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 2, 4, 6, 8, 16],
        help="Thread counts to benchmark."
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=20
    )

    parser.add_argument(
        "--reps",
        type=int,
        default=5
    )

    parser.add_argument(
        "--sched",
        default="static",
        choices=["static", "mutex", "atomic"]
    )

    parser.add_argument(
        "--circuit",
        default="random",
        choices=["random", "ghz"]
    )

    parser.add_argument(
        "--out",
        default="scaling",
        help="Output filename prefix (default: scaling)."
    )

    parser.add_argument(
        "--from-csv",
        help="Load an existing CSV instead of running the simulator."
    )

    args = parser.parse_args()

    if args.from_csv:

        rows = load_csv(args.from_csv)

    else:

        if any(n < 2 or n > 30 for n in args.sizes):
            sys.exit("Qubit counts must be between 2 and 30.")

        if any(t < 1 for t in args.threads):
            sys.exit("Thread counts must be at least 1.")

        if args.depth < 1 or args.reps < 1:
            sys.exit("Depth and repetitions must be at least 1.")

        rows = collect(args)

        save_csv(
            rows,
            args.out
        )

    plot(
        rows,
        args.out
    )


if __name__ == "__main__":
    main()
