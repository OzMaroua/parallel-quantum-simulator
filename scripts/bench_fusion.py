
#!/usr/bin/env python3
"""
Benchmark: Sequential vs Original Parallel vs Parallel Gate-Fused Simulator.

Executables:

Sequential:
    seq.exe N LAYERS

Original parallel:
    par.exe THREADS static N LAYERS CHUNK

Parallel fused:
    qsim_tileXX.exe THREADS N LAYERS

Outputs:
    benchmarks/results/fusion_results.csv
    benchmarks/results/table_fusion.tex

    benchmarks/plots/fusion_time_nXX.png
    benchmarks/plots/fusion_gain_all.png
    benchmarks/plots/fusion_scalability.png
    benchmarks/plots/tile_comparison.png
    benchmarks/plots/speedup_vs_seq.png

Notes:
    - Sequential and parallel execution times are measured separately.
    - Fused preprocessing and simulation execution are measured separately.
    - Fused total time = preprocessing + simulation execution.
    - Tile 64 is the no-blocking control when MAX_FUSE_QUBITS=6.
"""

import argparse
import csv
import math
import re
import statistics
import subprocess
import sys
import time

from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

SRC_DIR = ROOT / "src"
BUILD_DIR = ROOT / "build"

RESULTS_DIR = ROOT / "benchmarks" / "results"
PLOTS_DIR = ROOT / "benchmarks" / "plots"

SEQ_EXE = BUILD_DIR / "seq.exe"
PAR_EXE = BUILD_DIR / "par.exe"

FUSED_SRC = SRC_DIR / "qsim_fused.c"


# ============================================================
# REGULAR EXPRESSIONS
# ============================================================

NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"

TIME_RE = re.compile(
    r"\btime\s*=\s*" + NUMBER + r"\s*(ms|s)\b",
    re.IGNORECASE
)

PREP_RE = re.compile(
    r"\bprep_time\s*=\s*" + NUMBER + r"\s*s\b",
    re.IGNORECASE
)

NORM_RE = re.compile(
    r"\bnorm\s*=\s*" + NUMBER,
    re.IGNORECASE
)

Z0_RE = re.compile(
    r"<Z0>\s*=\s*" + NUMBER,
    re.IGNORECASE
)

FUSION_RE = re.compile(
    r"\bfusion_ratio\s*=\s*" + NUMBER,
    re.IGNORECASE
)

TILE_RE = re.compile(
    r"\btile\s*=\s*(\d+)",
    re.IGNORECASE
)

FUSE_WIDTH_RE = re.compile(
    r"\bmax_fuse\s*=\s*(\d+)",
    re.IGNORECASE
)

GATES_RE = re.compile(
    r"\bgates\s*=\s*(\d+)",
    re.IGNORECASE
)

OPS_RE = re.compile(
    r"\bops\s*=\s*(\d+)",
    re.IGNORECASE
)

ERROR_RE = re.compile(
    r"\bmax_state_error\s*=\s*" + NUMBER,
    re.IGNORECASE
)


class BenchmarkError(Exception):
    pass


# ============================================================
# OUTPUT PARSING
# ============================================================

def extract(regex, line, field, required=True, default=None):

    match = regex.search(line)

    if not match:

        if required:
            raise BenchmarkError(
                f"Could not extract {field} from:\n{line}"
            )

        return default

    return match.group(1)


def parse_output(output, expected_tag):

    lines = [
        line.strip()
        for line in output.splitlines()
        if line.strip()
    ]

    matching = [
        line for line in lines
        if line.startswith(expected_tag)
    ]

    if not matching:

        raise BenchmarkError(
            f"Expected {expected_tag} output, received:\n"
            + "\n".join(lines)
        )

    line = matching[-1]

    time_match = TIME_RE.search(line)

    if not time_match:
        raise BenchmarkError(
            f"Could not extract execution time:\n{line}"
        )

    elapsed = float(time_match.group(1))
    unit = time_match.group(2).lower()

    if unit == "ms":
        elapsed /= 1000.0

    norm = float(
        extract(NORM_RE, line, "norm")
    )

    z0 = float(
        extract(Z0_RE, line, "<Z0>")
    )

    if not math.isfinite(elapsed) or elapsed <= 0:
        raise BenchmarkError(
            f"Invalid execution time: {elapsed}"
        )

    result = {
        "time": elapsed,
        "norm": norm,
        "z0": z0,
        "raw_output": line,
    }

    if expected_tag == "FUSED":

        result["prep_time"] = float(
            extract(PREP_RE, line, "preprocessing time")
        )

        result["tile"] = int(
            extract(TILE_RE, line, "tile size")
        )

        result["max_fuse"] = int(
            extract(FUSE_WIDTH_RE, line, "fusion width")
        )

        result["fusion_ratio"] = float(
            extract(FUSION_RE, line, "fusion ratio")
        )

        result["gates"] = int(
            extract(GATES_RE, line, "gate count")
        )

        result["ops"] = int(
            extract(OPS_RE, line, "fused operation count")
        )

        result["max_error"] = float(
            extract(
                ERROR_RE,
                line,
                "validation error",
                required=False,
                default="nan",
            )
        )

        result["total_time"] = (
            result["prep_time"] + result["time"]
        )

    else:

        result["prep_time"] = 0.0
        result["total_time"] = elapsed

    return result


# ============================================================
# COMPILATION
# ============================================================

def compile_command(command, name):

    print(f"\nCompiling {name}:")
    print("  " + subprocess.list2cmdline(command))

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:

        raise BenchmarkError(
            f"Compilation failed for {name}:\n"
            f"{result.stdout}\n{result.stderr}"
        )

    if result.stderr.strip():
        print(result.stderr)

    print("Compilation successful.")


def compile_simulators(tile_sizes, max_fuse):

    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    if not SEQ_EXE.exists():

        raise BenchmarkError(
            f"Sequential executable not found: {SEQ_EXE}\n"
            "Compile your sequential simulator first."
        )

    if not PAR_EXE.exists():

        raise BenchmarkError(
            f"Parallel executable not found: {PAR_EXE}\n"
            "Compile your original parallel simulator first."
        )

    if not FUSED_SRC.exists():

        raise BenchmarkError(
            f"Fused source not found: {FUSED_SRC}"
        )

    executables = {}

    for tile in tile_sizes:

        executable = BUILD_DIR / f"qsim_tile{tile}.exe"

        compile_command(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-std=c11",
                "-pthread",
                f"-DTILE_SIZE={tile}",
                f"-DMAX_FUSE_QUBITS={max_fuse}",
                "-o",
                str(executable),
                str(FUSED_SRC),
                "-lm",
            ],
            f"fused simulator (tile={tile})",
        )

        executables[tile] = executable

    return executables


# ============================================================
# EXECUTION
# ============================================================

def execute(command, expected_tag, timeout):

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    except subprocess.TimeoutExpired:

        raise BenchmarkError(
            f"Execution timed out after {timeout} seconds:\n"
            + subprocess.list2cmdline(command)
        )

    if result.returncode != 0:

        raise BenchmarkError(
            f"Simulator returned exit code {result.returncode}:\n"
            f"{result.stdout}\n{result.stderr}"
        )

    return parse_output(
        result.stdout,
        expected_tag
    )


def run_seq(n, layers, timeout):

    command = [
        str(SEQ_EXE),
        str(n),
        str(layers),
    ]

    return execute(
        command,
        "SEQ",
        timeout
    )


def run_par(threads, n, layers, chunk, timeout):

    command = [
        str(PAR_EXE),
        str(threads),
        "static",
        str(n),
        str(layers),
        str(chunk),
    ]

    return execute(
        command,
        "PAR",
        timeout
    )


def run_fused(executable, threads, n, layers, timeout):

    command = [
        str(executable),
        str(threads),
        str(n),
        str(layers),
    ]

    return execute(
        command,
        "FUSED",
        timeout
    )


# ============================================================
# STATISTICS
# ============================================================

def mean(values):
    return statistics.mean(values)


def std(values):

    return (
        statistics.stdev(values)
        if len(values) > 1 else 0.0
    )


# ============================================================
# BENCHMARK CONFIGURATION
# ============================================================

def benchmark_configuration(
    n,
    threads,
    runs,
    layers,
    chunk,
    timeout,
    tile_sizes,
    executables,
    config_number,
    total_configs,
):

    print("\n" + "=" * 85)

    print(
        f"[{config_number}/{total_configs}] "
        f"n={n}, threads={threads}"
    )

    print("=" * 85)

    # --------------------------------------------------------
    # Sequential measurements
    # --------------------------------------------------------

    seq_times = []
    seq_norms = []
    seq_z0 = []

    # --------------------------------------------------------
    # Original parallel measurements
    # --------------------------------------------------------

    par_times = []
    par_norms = []
    par_z0 = []

    # --------------------------------------------------------
    # Fused measurements
    # --------------------------------------------------------

    fused_data = {

        tile: {

            "times": [],
            "prep_times": [],
            "total_times": [],

            "norms": [],
            "z0": [],

            "fusion_ratios": [],
            "gates": [],
            "ops": [],

            "errors": [],

        }

        for tile in tile_sizes
    }

    # --------------------------------------------------------
    # Repetitions
    # --------------------------------------------------------

    for run_index in range(runs):

        print(
            f"\nRun {run_index + 1}/{runs}"
        )

        # Alternate execution order to reduce systematic
        # measurement bias from always running the same
        # implementation first.

        if run_index % 2 == 0:

            order = (
                ["SEQ", "PAR"] + list(tile_sizes)
            )

        else:

            order = (
                list(reversed(tile_sizes))
                + ["PAR", "SEQ"]
            )

        for item in order:

            # ----------------------------------------------
            # Sequential
            # ----------------------------------------------

            if item == "SEQ":

                result = run_seq(
                    n,
                    layers,
                    timeout,
                )

                seq_times.append(result["time"])
                seq_norms.append(result["norm"])
                seq_z0.append(result["z0"])

                print(
                    f"  SEQ      | "
                    f"{result['time']:.6f} s"
                )

            # ----------------------------------------------
            # Original parallel
            # ----------------------------------------------

            elif item == "PAR":

                result = run_par(
                    threads,
                    n,
                    layers,
                    chunk,
                    timeout,
                )

                par_times.append(result["time"])
                par_norms.append(result["norm"])
                par_z0.append(result["z0"])

                print(
                    f"  PAR      | T={threads:2d} "
                    f"| {result['time']:.6f} s"
                )

            # ----------------------------------------------
            # Fused
            # ----------------------------------------------

            else:

                tile = item

                result = run_fused(
                    executables[tile],
                    threads,
                    n,
                    layers,
                    timeout,
                )

                data = fused_data[tile]

                data["times"].append(
                    result["time"]
                )

                data["prep_times"].append(
                    result["prep_time"]
                )

                data["total_times"].append(
                    result["total_time"]
                )

                data["norms"].append(
                    result["norm"]
                )

                data["z0"].append(
                    result["z0"]
                )

                data["fusion_ratios"].append(
                    result["fusion_ratio"]
                )

                data["gates"].append(
                    result["gates"]
                )

                data["ops"].append(
                    result["ops"]
                )

                data["errors"].append(
                    result["max_error"]
                )

                print(
                    f"  TILE {tile:2d} | "
                    f"execution={result['time']:.6f} s "
                    f"| prep={result['prep_time']:.6f} s "
                    f"| total={result['total_time']:.6f} s"
                )

    # ========================================================
    # AGGREGATE RESULTS
    # ========================================================

    rows = []

    seq_mean = mean(seq_times)
    par_mean = mean(par_times)

    for tile in tile_sizes:

        data = fused_data[tile]

        fused_mean = mean(data["times"])
        prep_mean = mean(data["prep_times"])
        total_mean = mean(data["total_times"])

        rows.append({

            "n": n,
            "threads": threads,
            "layers": layers,
            "runs": runs,
            "tile": tile,

            # Sequential baseline
            "seq_mean": seq_mean,
            "seq_std": std(seq_times),

            # Original parallel
            "par_mean": par_mean,
            "par_std": std(par_times),

            # Fused execution
            "fused_mean": fused_mean,
            "fused_std": std(data["times"]),

            "prep_mean": prep_mean,
            "prep_std": std(data["prep_times"]),

            "fused_total_mean": total_mean,
            "fused_total_std": std(data["total_times"]),

            # Relative performance
            "par_vs_seq": (
                seq_mean / par_mean
            ),

            "fused_vs_seq": (
                seq_mean / fused_mean
            ),

            "fused_total_vs_seq": (
                seq_mean / total_mean
            ),

            "fusion_gain": (
                par_mean / fused_mean
            ),

            "total_gain": (
                par_mean / total_mean
            ),

            # Numerical metrics
            "seq_norm": mean(seq_norms),
            "par_norm": mean(par_norms),
            "fused_norm": mean(data["norms"]),

            "seq_z0": mean(seq_z0),
            "par_z0": mean(par_z0),
            "fused_z0": mean(data["z0"]),

            # Fusion information
            "fusion_ratio": mean(data["fusion_ratios"]),
            "gates": int(mean(data["gates"])),
            "ops": int(mean(data["ops"])),

            "max_error": max(
                (
                    e for e in data["errors"]
                    if math.isfinite(e)
                ),
                default=float("nan"),
            ),
        })

    return rows


# ============================================================
# DERIVED PERFORMANCE METRICS
# ============================================================

def calculate_metrics(rows):

    sizes = sorted(
        set(row["n"] for row in rows)
    )

    tile_sizes = sorted(
        set(row["tile"] for row in rows)
    )

    thread_counts = sorted(
        set(row["threads"] for row in rows)
    )

    # --------------------------------------------------------
    # Parallel scalability
    # --------------------------------------------------------

    for n in sizes:

        for tile in tile_sizes:

            selected = [
                row for row in rows
                if row["n"] == n
                and row["tile"] == tile
            ]

            baseline_par = next(
                (
                    row["par_mean"]
                    for row in selected
                    if row["threads"] == 1
                ),
                None,
            )

            baseline_fused = next(
                (
                    row["fused_mean"]
                    for row in selected
                    if row["threads"] == 1
                ),
                None,
            )

            baseline_total = next(
                (
                    row["fused_total_mean"]
                    for row in selected
                    if row["threads"] == 1
                ),
                None,
            )

            for row in selected:

                if baseline_par is not None:

                    row["par_speedup"] = (
                        baseline_par / row["par_mean"]
                    )

                    row["par_efficiency"] = (
                        row["par_speedup"] /
                        row["threads"]
                    )

                else:

                    row["par_speedup"] = float("nan")
                    row["par_efficiency"] = float("nan")

                if baseline_fused is not None:

                    row["fused_speedup"] = (
                        baseline_fused /
                        row["fused_mean"]
                    )

                    row["fused_efficiency"] = (
                        row["fused_speedup"] /
                        row["threads"]
                    )

                else:

                    row["fused_speedup"] = float("nan")
                    row["fused_efficiency"] = float("nan")

                if baseline_total is not None:

                    row["total_speedup"] = (
                        baseline_total /
                        row["fused_total_mean"]
                    )

                else:

                    row["total_speedup"] = float("nan")

    # --------------------------------------------------------
    # Tile-size comparison
    # --------------------------------------------------------

    control_tile = (
        64 if 64 in tile_sizes else max(tile_sizes)
    )

    for n in sizes:

        for threads in thread_counts:

            selected = [
                row for row in rows
                if row["n"] == n
                and row["threads"] == threads
            ]

            control = next(
                (
                    row for row in selected
                    if row["tile"] == control_tile
                ),
                None,
            )

            for row in selected:

                if control is not None:

                    row["tile_speedup"] = (
                        control["fused_mean"] /
                        row["fused_mean"]
                    )

                    row["tile_total_speedup"] = (
                        control["fused_total_mean"] /
                        row["fused_total_mean"]
                    )

                else:

                    row["tile_speedup"] = float("nan")
                    row["tile_total_speedup"] = float("nan")


# ============================================================
# CSV
# ============================================================

def save_csv(rows):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = RESULTS_DIR / "fusion_results.csv"

    fields = [

        "n",
        "threads",
        "layers",
        "runs",
        "tile",

        "seq_mean",
        "seq_std",

        "par_mean",
        "par_std",

        "fused_mean",
        "fused_std",

        "prep_mean",
        "prep_std",

        "fused_total_mean",
        "fused_total_std",

        "par_vs_seq",
        "fused_vs_seq",
        "fused_total_vs_seq",

        "fusion_gain",
        "total_gain",

        "tile_speedup",
        "tile_total_speedup",

        "par_speedup",
        "par_efficiency",

        "fused_speedup",
        "fused_efficiency",
        "total_speedup",

        "fusion_ratio",
        "gates",
        "ops",

        "seq_norm",
        "par_norm",
        "fused_norm",

        "seq_z0",
        "par_z0",
        "fused_z0",

        "max_error",
    ]

    with output.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for row in rows:

            writer.writerow({
                key: row.get(key, "")
                for key in fields
            })

    print(f"\nCSV saved: {output}")


# ============================================================
# LATEX TABLE
# ============================================================

def save_latex(rows):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = RESULTS_DIR / "table_fusion.tex"

    lines = [

        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Performance comparison of sequential, parallel and gate-fused quantum simulators.}",
        r"\label{tab:fusion}",
        r"\begin{tabular}{rrrrrrrrrr}",
        r"\toprule",

        r"$n$ & $T$ & Tile & Seq. (s) & PAR (s) "
        r"& Fused (s) & Prep. (s) & Total (s) "
        r"& PAR/Fused & Seq/Fused \\",

        r"\midrule",
    ]

    for row in rows:

        lines.append(

            f"{row['n']} & "
            f"{row['threads']} & "
            f"{row['tile']} & "

            f"{row['seq_mean']:.6f} & "
            f"{row['par_mean']:.6f} & "
            f"{row['fused_mean']:.6f} & "

            f"{row['prep_mean']:.6f} & "
            f"{row['fused_total_mean']:.6f} & "

            f"{row['fusion_gain']:.3f} & "
            f"{row['fused_vs_seq']:.3f} \\\\"
        )

    lines.extend([

        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",

    ])

    output.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"LaTeX table saved: {output}")


# ============================================================
# PLOTS
# ============================================================

def create_plots(rows):

    try:

        import matplotlib.pyplot as plt

    except ImportError:

        print(
            "\nMatplotlib is not installed. "
            "Install it using: "
            "python -m pip install matplotlib"
        )

        return

    PLOTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sizes = sorted(
        set(row["n"] for row in rows)
    )

    thread_counts = sorted(
        set(row["threads"] for row in rows)
    )

    tile_sizes = sorted(
        set(row["tile"] for row in rows)
    )

    # --------------------------------------------------------
    # 1. Runtime per problem size
    # --------------------------------------------------------

    for n in sizes:

        selected = [
            row for row in rows
            if row["n"] == n
        ]

        plt.figure(figsize=(9, 5))

        # Sequential baseline.
        seq_data = {}

        for row in selected:

            seq_data[row["threads"]] = (
                row["seq_mean"],
                row["seq_std"],
            )

        seq_value = statistics.mean(
            value[0] for value in seq_data.values()
        )

        plt.axhline(
            seq_value,
            linestyle=":",
            label="Sequential",
        )

        # Original parallel.
        par_data = {}

        for row in selected:

            par_data[row["threads"]] = (
                row["par_mean"],
                row["par_std"],
            )

        x = sorted(par_data)

        plt.errorbar(
            x,
            [par_data[t][0] for t in x],
            yerr=[par_data[t][1] for t in x],
            marker="o",
            capsize=4,
            label="Original parallel",
        )

        # Fused implementations.
        for tile in tile_sizes:

            tile_data = sorted(
                [
                    row for row in selected
                    if row["tile"] == tile
                ],
                key=lambda row: row["threads"],
            )

            plt.errorbar(
                [row["threads"] for row in tile_data],
                [row["fused_mean"] for row in tile_data],
                yerr=[row["fused_std"] for row in tile_data],
                marker="s",
                capsize=3,
                label=f"Fused tile={tile}",
            )

        plt.xlabel("Number of threads")
        plt.ylabel("Execution time (seconds)")
        plt.title(f"Execution time: n={n}")

        plt.xticks(thread_counts)
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.tight_layout()

        path = PLOTS_DIR / f"fusion_time_n{n}.png"

        plt.savefig(path, dpi=300)
        plt.close()

        print(f"Plot saved: {path}")

    # --------------------------------------------------------
    # 2. Fusion gain: PAR / FUSED
    # --------------------------------------------------------

    plt.figure(figsize=(9, 5))

    for tile in tile_sizes:

        for n in sizes:

            selected = sorted(
                [
                    row for row in rows
                    if row["n"] == n
                    and row["tile"] == tile
                ],
                key=lambda row: row["threads"],
            )

            plt.plot(
                [row["threads"] for row in selected],
                [row["fusion_gain"] for row in selected],
                marker="o",
                label=f"n={n}, tile={tile}",
            )

    plt.axhline(
        1.0,
        linestyle="--",
        label="Equal performance",
    )

    plt.xlabel("Number of threads")
    plt.ylabel("PAR / FUSED execution time")
    plt.title("Gate-fusion performance gain")

    plt.xticks(thread_counts)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)

    plt.tight_layout()

    path = PLOTS_DIR / "fusion_gain_all.png"

    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Plot saved: {path}")

    # --------------------------------------------------------
    # 3. Scalability relative to T=1
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    for tile in tile_sizes:

        for n in sizes:

            selected = sorted(
                [
                    row for row in rows
                    if row["n"] == n
                    and row["tile"] == tile
                ],
                key=lambda row: row["threads"],
            )

            plt.plot(
                [row["threads"] for row in selected],
                [row["fused_speedup"] for row in selected],
                marker="o",
                label=f"Fused n={n}, tile={tile}",
            )

    # Original parallel scalability.
    for n in sizes:

        selected = sorted(
            [
                row for row in rows
                if row["n"] == n
                and row["tile"] == tile_sizes[0]
            ],
            key=lambda row: row["threads"],
        )

        plt.plot(
            [row["threads"] for row in selected],
            [row["par_speedup"] for row in selected],
            linestyle="--",
            marker="x",
            label=f"Original n={n}",
        )

    plt.plot(
        thread_counts,
        thread_counts,
        linestyle=":",
        label="Ideal speedup",
    )

    plt.xlabel("Number of threads")
    plt.ylabel("Speedup relative to T=1")
    plt.title("Parallel scalability")

    plt.xticks(thread_counts)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)

    plt.tight_layout()

    path = PLOTS_DIR / "fusion_scalability.png"

    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Plot saved: {path}")

    # --------------------------------------------------------
    # 4. Tile-size comparison
    # --------------------------------------------------------

    plt.figure(figsize=(9, 5))

    for n in sizes:

        for threads in thread_counts:

            selected = sorted(
                [
                    row for row in rows
                    if row["n"] == n
                    and row["threads"] == threads
                ],
                key=lambda row: row["tile"],
            )

            if not selected:
                continue

            plt.plot(
                [row["tile"] for row in selected],
                [row["fused_mean"] for row in selected],
                marker="o",
                label=f"n={n}, T={threads}",
            )

    plt.xlabel("Tile size")
    plt.ylabel("Fused execution time (seconds)")
    plt.title("Cache tile-size comparison")

    plt.xticks(tile_sizes)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)

    plt.tight_layout()

    path = PLOTS_DIR / "tile_comparison.png"

    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Plot saved: {path}")

    # --------------------------------------------------------
    # 5. All implementations relative to sequential baseline
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    for n in sizes:

        for tile in tile_sizes:

            selected = sorted(
                [
                    row for row in rows
                    if row["n"] == n
                    and row["tile"] == tile
                ],
                key=lambda row: row["threads"],
            )

            plt.plot(
                [row["threads"] for row in selected],
                [row["par_vs_seq"] for row in selected],
                linestyle="--",
                marker="x",
                label=f"PAR n={n}, tile={tile}",
            )

            plt.plot(
                [row["threads"] for row in selected],
                [row["fused_vs_seq"] for row in selected],
                marker="o",
                label=f"FUSED n={n}, tile={tile}",
            )

    plt.axhline(
        1.0,
        linestyle=":",
        label="Sequential baseline",
    )

    plt.xlabel("Number of threads")
    plt.ylabel("Speedup relative to sequential")
    plt.title("Performance relative to sequential simulator")

    plt.xticks(thread_counts)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=6, ncol=2)

    plt.tight_layout()

    path = PLOTS_DIR / "speedup_vs_seq.png"

    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Plot saved: {path}")


# ============================================================
# SUMMARY
# ============================================================

def print_summary(rows):

    print("\n" + "=" * 125)
    print("THREE-WAY BENCHMARK SUMMARY")
    print("=" * 125)

    header = (

        f"{'n':>4} "
        f"{'T':>3} "
        f"{'Tile':>5} "

        f"{'SEQ(s)':>10} "
        f"{'PAR(s)':>10} "
        f"{'FUSED(s)':>10} "

        f"{'Prep(s)':>9} "
        f"{'Total(s)':>10} "

        f"{'PAR/SEQ':>9} "
        f"{'FUS/SEQ':>9} "
        f"{'PAR/FUS':>9}"

    )

    print(header)
    print("-" * len(header))

    for row in rows:

        print(

            f"{row['n']:4d} "
            f"{row['threads']:3d} "
            f"{row['tile']:5d} "

            f"{row['seq_mean']:10.6f} "
            f"{row['par_mean']:10.6f} "
            f"{row['fused_mean']:10.6f} "

            f"{row['prep_mean']:9.6f} "
            f"{row['fused_total_mean']:10.6f} "

            f"{row['par_vs_seq']:9.3f} "
            f"{row['fused_vs_seq']:9.3f} "
            f"{row['fusion_gain']:9.3f}"

        )

    print("\nInterpretation:")

    print("  PAR/SEQ > 1  : Original parallel is faster than sequential.")
    print("  FUS/SEQ > 1  : Fused execution is faster than sequential.")
    print("  PAR/FUS > 1  : Fused execution is faster than original parallel.")

    print("  Prep         : Fusion preprocessing time.")
    print("  Total        : Fusion preprocessing + fused simulation.")
    print("  Tile speedup : tile=64 execution time / current tile time.")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Benchmark sequential, original parallel "
            "and parallel gate-fused quantum simulators."
        )
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[16, 18, 20, 22],
    )

    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 2, 4, 6, 8, 12],
    )

    parser.add_argument(
        "--layers",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--chunk",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--tile-sizes",
        type=int,
        nargs="+",
        default=[8, 16, 32, 64],
        help="Tile sizes to benchmark.",
    )

    parser.add_argument(
        "--max-fuse",
        type=int,
        default=6,
        help="Maximum number of fused qubits.",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
    )

    parser.add_argument(
        "--no-compile",
        action="store_true",
    )

    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")

    if args.layers < 1:
        parser.error("--layers must be at least 1")

    if args.max_fuse < 1 or args.max_fuse > 10:
        parser.error("--max-fuse must be between 1 and 10")

    if any(n < 2 or n > 30 for n in args.sizes):
        parser.error("Qubit counts must be between 2 and 30")

    if any(t < 1 for t in args.threads):
        parser.error("Thread counts must be positive")

    if any(tile < 1 for tile in args.tile_sizes):
        parser.error("Tile sizes must be positive")

    if len(set(args.tile_sizes)) != len(args.tile_sizes):
        parser.error("Tile sizes must not contain duplicates")

    sizes = sorted(set(args.sizes))
    threads = sorted(set(args.threads))
    tile_sizes = sorted(set(args.tile_sizes))

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PLOTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 85)
    print("QUANTUM SIMULATOR: SEQUENTIAL vs PARALLEL vs GATE FUSION")
    print("=" * 85)

    if args.no_compile:

        print("\nCompilation skipped.")

        executables = {
            tile: BUILD_DIR / f"qsim_tile{tile}.exe"
            for tile in tile_sizes
        }

    else:

        executables = compile_simulators(
            tile_sizes,
            args.max_fuse,
        )

    required = (
        [SEQ_EXE, PAR_EXE]
        + list(executables.values())
    )

    for executable in required:

        if not executable.exists():

            raise BenchmarkError(
                f"Executable not found: {executable}"
            )

    print("\nBenchmark configuration")

    print(f"  Runs              : {args.runs}")
    print(f"  Qubit counts      : {sizes}")
    print(f"  Thread counts     : {threads}")
    print(f"  Circuit layers    : {args.layers}")
    print(f"  Chunk size        : {args.chunk}")
    print(f"  Tile sizes        : {tile_sizes}")
    print(f"  Maximum fusion    : {args.max_fuse} qubits")

    print(f"  Sequential        : {SEQ_EXE}")
    print(f"  Original parallel : {PAR_EXE}")

    for tile, executable in executables.items():

        print(
            f"  Fused tile {tile:<3}   : {executable}"
        )

    print("\nComparison:")
    print("  SEQ vs PAR vs parallel FUSED")
    print("  PAR/SEQ measures parallel speedup.")
    print("  FUSED/SEQ measures fused speedup.")
    print("  PAR/FUSED measures fusion gain.")
    print("  Preprocessing and execution are measured separately.")

    total = len(sizes) * len(threads)

    rows = []

    benchmark_start = time.perf_counter()

    config_number = 0

    for n in sizes:

        print("\n" + "#" * 85)
        print(
            f"PROBLEM SIZE n={n} "
            f"(2^{n} amplitudes)"
        )
        print("#" * 85)

        for t in threads:

            config_number += 1

            configuration_rows = benchmark_configuration(

                n=n,
                threads=t,
                runs=args.runs,
                layers=args.layers,
                chunk=args.chunk,
                timeout=args.timeout,

                tile_sizes=tile_sizes,
                executables=executables,

                config_number=config_number,
                total_configs=total,

            )

            rows.extend(configuration_rows)

    calculate_metrics(rows)

    save_csv(rows)
    save_latex(rows)

    create_plots(rows)

    print_summary(rows)

    elapsed = (
        time.perf_counter() - benchmark_start
    )

    print("\n" + "=" * 85)
    print(
        f"BENCHMARK COMPLETED in {elapsed:.2f} seconds"
    )
    print("=" * 85)

    print(f"Results : {RESULTS_DIR}")
    print(f"Plots   : {PLOTS_DIR}")


if __name__ == "__main__":

    try:

        main()

    except BenchmarkError as error:

        print("\nBENCHMARK ERROR:")
        print(error)

        sys.exit(1)

    except KeyboardInterrupt:

        print("\nBenchmark interrupted by user.")

        sys.exit(130)
