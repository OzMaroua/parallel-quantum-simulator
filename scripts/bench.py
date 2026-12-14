#!/usr/bin/env python3
"""
bench.py - Benchmark sequential and parallel quantum simulators.

Experiment 1: sequential vs parallel (static scheduling), varying the
              number of threads and the problem size.
Experiment 2: parallelization strategies at a fixed size: static vs dynamic
              with mutex vs dynamic with atomic, varying threads and chunk size.

Outputs (default locations, all referenced by the report):
  benchmarks/results/static_results.csv      Experiment 1, one row per config
  benchmarks/results/scheduling_results.csv Experiment 2, one row per config
  benchmarks/results/table_exp1_time.tex     LaTeX tables, ready for \\input
  benchmarks/results/table_exp1_speedup.tex
  benchmarks/results/table_exp2.tex
  benchmarks/plots/static_n<n>.png           time + speedup per size
  benchmarks/plots/speedup_all.png           speedup vs threads, all sizes
  benchmarks/plots/efficiency_all.png        efficiency vs threads, all sizes
  benchmarks/plots/time_vs_size.png          time vs n (sequential and each T)
  benchmarks/plots/dynamic_T<T>.png          time + speedup vs chunk size
  benchmarks/plots/strategies_vs_threads.png static vs best mutex vs best atomic
  benchmarks/plots/chunk_heatmap.png         speedup for every (chunk, T)

Every result is checked against the sequential output: the norm must be 1 and
<Z0> must match; the largest deviation is stored in the column max_dev.

Run from the project root:
    python scripts/bench.py

Quick test:
    python scripts/bench.py --runs 2 --sizes 16 18

Full benchmark (the settings used in the report):
    python scripts/bench.py --runs 10 --sizes 16 18 20 22 24 26 \\
        --threads 1 2 4 6 8 12 16 --sched-n 22 --sched-threads 2 4 8 12

No recompilation:
    python scripts/bench.py --no-compile

Regenerate plots and tables from existing CSV files (no benchmark run):
    python scripts/bench.py --plots-only

Requires:
    python -m pip install matplotlib
"""

import argparse
import csv
import math
import os
import re
import statistics
import subprocess
import sys

try:
    import matplotlib
    matplotlib.use("Agg")                  # plots are saved, never displayed
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError:
    sys.exit(
        "matplotlib is missing. "
        "Run: python -m pip install matplotlib"
    )


# =========================================================
# 1. PATHS AND GLOBAL SETTINGS
# =========================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

BUILD_DIR = os.path.join(PROJECT_DIR, "build")
SRC_DIR = os.path.join(PROJECT_DIR, "src")

RESULTS_DIR = os.path.join(PROJECT_DIR, "benchmarks", "results")
PLOTS_DIR = os.path.join(PROJECT_DIR, "benchmarks", "plots")

SEQ_EXE = os.path.join(BUILD_DIR, "seq.exe")
PAR_EXE = os.path.join(BUILD_DIR, "par.exe")

SEQ_SRC = os.path.join(SRC_DIR, "qsim_seq.c")
PAR_SRC = os.path.join(SRC_DIR, "qsim_parallel.c")

TIMEOUT = 180000            # seconds allowed for one execution
TOLERANCE = 1e-9          # allowed deviation of norm / <Z0> (12 printed digits)
CPU = os.cpu_count() or 1 # logical processors of this machine
MISMATCHES = []           # configurations whose result differs from sequential

CHUNK_FIELD = "chunk"
STATIC_FIELDS = [
    "n", "approach", "threads", "mean_ms", "std_ms",
    "speedup", "efficiency_pct", "max_dev",
]
DYNAMIC_FIELDS = [
    "n", "schedule", "threads", CHUNK_FIELD, "mean_ms", "std_ms",
    "speedup", "efficiency_pct", "max_dev",
]

plt.rcParams.update({
    "savefig.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "font.size": 10,
})


# =========================================================
# 2. COMPILATION
# =========================================================

def compile_program(source, output, flags):

    source = os.path.abspath(source)
    output = os.path.abspath(output)

    if not os.path.exists(source):
        sys.exit(f"Source file not found: {source}")

    os.makedirs(os.path.dirname(output), exist_ok=True)

    cmd = ["gcc"] + flags + ["-o", output, source, "-lm"]

    print("\nCompiling:", os.path.basename(source))
    print(">", " ".join(cmd), flush=True)

    try:
        p = subprocess.run(
            cmd, cwd=PROJECT_DIR, capture_output=True, text=True
        )
    except FileNotFoundError:
        sys.exit(
            "GCC was not found. Check your MinGW installation and PATH."
        )

    if p.stdout:
        print(p.stdout)

    if p.returncode != 0:
        sys.exit("\nCOMPILATION FAILED\n" + p.stderr)

    if p.stderr:
        print(p.stderr)

    print("Compilation successful.", flush=True)


# =========================================================
# 3. EXECUTION AND OUTPUT PARSING
# =========================================================

NUM = r"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)"

TIME_RE = re.compile(
    r"time\s*=\s*" + NUM + r"\s*(milliseconds|ms|seconds|sec|s)?\b",
    re.IGNORECASE,
)
NORM_RE = re.compile(r"norm\s*=\s*" + NUM, re.IGNORECASE)
Z0_RE = re.compile(r"<Z0>\s*=\s*" + NUM, re.IGNORECASE)


def execute(exe, arguments):

    cmd = [exe] + [str(x) for x in arguments]

    print(">", " ".join(cmd), flush=True)

    try:
        p = subprocess.run(
            cmd,
            cwd=PROJECT_DIR,
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
        )
    except FileNotFoundError:
        sys.exit(f"Executable not found: {exe}")
    except subprocess.TimeoutExpired:
        sys.exit(f"Execution timed out: {' '.join(cmd)}")

    if p.returncode != 0:
        sys.exit(
            "\nEXECUTION ERROR\n"
            f"Command: {cmd}\n"
            f"Return code: {p.returncode}\n"
            f"STDOUT:\n{p.stdout}\n"
            f"STDERR:\n{p.stderr}"
        )

    return p.stdout


def parse_output(output):
    """Return (time in ms, norm, <Z0>) from one program output line."""

    # Expected output:
    # SEQ n=16 layers=20 gates=956 time=0.068 s norm=... <Z0>=...

    matches = TIME_RE.findall(output)

    if not matches:
        sys.exit(
            "Could not extract execution time from output:\n" + output
        )

    value, unit = matches[-1]
    value = float(value)

    if unit and unit.lower().startswith("m"):
        ms = value
    else:
        ms = value * 1000.0          # default unit: seconds

    norm = NORM_RE.search(output)
    z0 = Z0_RE.search(output)

    return (
        ms,
        float(norm.group(1)) if norm else None,
        float(z0.group(1)) if z0 else None,
    )


# =========================================================
# 4. REPEATED MEASUREMENTS AND CORRECTNESS CHECK
# =========================================================

def benchmark(label, command, runs):
    """Run `command()` `runs` times; return mean/std and the results."""

    times, norms, zs = [], [], []

    for r in range(runs):

        print(f"    {label} | run {r + 1}/{runs}", flush=True)

        ms, norm, z0 = command()

        times.append(ms)
        norms.append(norm)
        zs.append(z0)

    return {
        "mean": statistics.mean(times),
        "std": statistics.stdev(times) if runs > 1 else 0.0,
        "norm": norms,
        "z0": zs,
    }


def benchmark_seq(exe, n, layers, runs):

    return benchmark(
        f"Sequential n={n}",
        lambda: parse_output(execute(exe, [n, layers])),
        runs,
    )


def benchmark_parallel(exe, threads, schedule, n, layers, chunk, runs):

    return benchmark(
        f"{schedule} | n={n} | T={threads} | chunk={chunk}",
        lambda: parse_output(
            execute(exe, [threads, schedule, n, layers, chunk])
        ),
        runs,
    )


def deviation(res, ref_z0):
    """Largest |norm - 1| and |<Z0> - reference| over all runs."""

    devs = []

    for norm, z0 in zip(res["norm"], res["z0"]):

        if norm is None or z0 is None:
            return float("nan")

        devs.append(abs(norm - 1.0))

        if ref_z0 is not None:
            devs.append(abs(z0 - ref_z0))

    return max(devs) if devs else float("nan")


def check(label, dev):

    if math.isnan(dev) or dev > TOLERANCE:

        print(
            f"  !! RESULT MISMATCH for {label}: max deviation = {dev}",
            flush=True,
        )

        MISMATCHES.append(label)


# =========================================================
# 5. ROWS AND INCREMENTAL CSV
# =========================================================

class CsvLog:
    """CSV file written row by row, so a crash never loses results."""

    def __init__(self, filename, fields):

        self.path = os.path.join(RESULTS_DIR, filename)
        self.fields = fields

        self.file = open(self.path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=fields)
        self.writer.writeheader()
        self.file.flush()

    def add(self, row):

        self.writer.writerow({
            k: (round(v, 6) if isinstance(v, float) else v)
            for k, v in row.items()
        })
        self.file.flush()

    def close(self):

        self.file.close()
        print(f"Saved: {self.path}")


def make_row(res, seq_mean, ref_z0, threads, **labels):

    mean = res["mean"]
    speedup = seq_mean / mean if mean > 0 else float("nan")

    row = dict(labels)
    row.update({
        "threads": threads,
        "mean_ms": mean,
        "std_ms": res["std"],
        "speedup": speedup,
        "efficiency_pct": 100.0 * speedup / threads,
        "max_dev": deviation(res, ref_z0),
    })

    return row


def load_csv(filename):

    path = os.path.join(RESULTS_DIR, filename)

    if not os.path.exists(path):
        sys.exit(f"Missing results file: {path}")

    rows = []

    with open(path, newline="", encoding="utf-8") as f:

        for r in csv.DictReader(f):

            for key in ("n", "threads"):
                if key in r:
                    r[key] = int(r[key])

            if CHUNK_FIELD in r:
                r[CHUNK_FIELD] = (
                    int(r[CHUNK_FIELD])
                    if r[CHUNK_FIELD].lstrip("-").isdigit()
                    and r[CHUNK_FIELD] != "-"
                    else "-"
                )

            for key in (
                "mean_ms", "std_ms", "speedup",
                "efficiency_pct", "max_dev",
            ):
                if key in r:
                    r[key] = float(r[key])

            rows.append(r)

    return rows


# =========================================================
# 6. CONSOLE TABLES
# =========================================================

def print_static_table(rows):

    print("\n" + "=" * 96)
    print("EXPERIMENT 1: SEQUENTIAL VS PARALLEL STATIC")
    print("=" * 96)

    print(
        f"{'n':>4} {'Approach':>11} {'Threads':>8} {'Time (ms)':>13} "
        f"{'Std (ms)':>11} {'Speedup':>9} {'Eff (%)':>9} {'MaxDev':>10}"
    )
    print("-" * 96)

    for x in rows:
        print(
            f"{x['n']:>4} {x['approach']:>11} {x['threads']:>8} "
            f"{x['mean_ms']:>13.3f} {x['std_ms']:>11.3f} "
            f"{x['speedup']:>9.3f} {x['efficiency_pct']:>9.1f} "
            f"{x['max_dev']:>10.1e}"
        )


def print_dynamic_table(rows):

    print("\n" + "=" * 96)
    print("EXPERIMENT 2: STATIC VS DYNAMIC SCHEDULING")
    print("=" * 96)

    print(
        f"{'Schedule':>10} {'Threads':>8} {'Chunk':>8} {'Time (ms)':>13} "
        f"{'Std (ms)':>11} {'Speedup':>9} {'Eff (%)':>9} {'MaxDev':>10}"
    )
    print("-" * 96)

    for x in rows:
        print(
            f"{x['schedule']:>10} {x['threads']:>8} "
            f"{str(x[CHUNK_FIELD]):>8} {x['mean_ms']:>13.3f} "
            f"{x['std_ms']:>11.3f} {x['speedup']:>9.3f} "
            f"{x['efficiency_pct']:>9.1f} {x['max_dev']:>10.1e}"
        )


# =========================================================
# 7. PLOT HELPERS
# =========================================================

def save_fig(fig, name):

    path = os.path.join(PLOTS_DIR, name)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

    print(f"Saved: {path}")


def mark_cpu(ax, xs):
    """Vertical line at the number of logical processors."""

    if xs and min(xs) <= CPU <= max(xs):
        ax.axvline(
            CPU, color="gray", linestyle=":", linewidth=1.3,
            label=f"{CPU} logical processors",
        )


def parallel_rows(rows, n):

    return sorted(
        [x for x in rows if x["n"] == n and x["approach"] == "Parallel"],
        key=lambda x: x["threads"],
    )


def color_for(i, count, cmap):

    return cmap(0.1 + 0.8 * i / max(1, count - 1))


# =========================================================
# 8. EXPERIMENT 1 PLOTS
# =========================================================

def plot_static(rows, sizes):
    """One figure per size: time and speedup against threads."""

    for n in sizes:

        par = parallel_rows(rows, n)
        seqs = [
            x for x in rows
            if x["n"] == n and x["approach"] == "Sequential"
        ]

        if not par or not seqs:
            continue

        seq = seqs[0]
        T = [x["threads"] for x in par]

        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        fig.suptitle(
            f"Experiment 1 | static scheduling | n={n} "
            f"(N=2^{n} amplitudes)"
        )

        # Execution time

        ax[0].errorbar(
            T,
            [x["mean_ms"] for x in par],
            yerr=[x["std_ms"] for x in par],
            fmt="o-", capsize=3, label="Parallel (static)",
        )
        ax[0].axhline(
            seq["mean_ms"], color="tab:red", linestyle="--",
            label=f"Sequential ({seq['mean_ms']:.1f} ms)",
        )
        ax[0].set(
            xlabel="Number of threads",
            ylabel="Execution time (ms)",
            title="Execution time",
        )

        # Speedup

        ax[1].plot(
            T, [x["speedup"] for x in par], "o-", label="Measured speedup"
        )
        ax[1].plot(T, T, "k--", label="Ideal speedup")

        best = max(par, key=lambda x: x["speedup"])
        ax[1].annotate(
            f"best {best['speedup']:.2f}x\n(T={best['threads']})",
            xy=(best["threads"], best["speedup"]),
            xytext=(8, -28), textcoords="offset points",
            arrowprops={"arrowstyle": "->"}, fontsize=8.5,
        )
        ax[1].set(
            xlabel="Number of threads",
            ylabel="Speedup",
            title="Speedup",
        )

        for axis in ax:
            axis.set_xticks(T)
            mark_cpu(axis, T)
            axis.legend()

        save_fig(fig, f"static_n{n}.png")


def plot_speedup_overview(rows, sizes):
    """Speedup against threads, one curve per problem size."""

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    all_T = set()

    for i, n in enumerate(sizes):

        par = parallel_rows(rows, n)

        if not par:
            continue

        T = [x["threads"] for x in par]
        all_T.update(T)

        ax.plot(
            T, [x["speedup"] for x in par], "o-",
            color=color_for(i, len(sizes), plt.cm.viridis),
            label=f"n={n}",
        )

    if not all_T:
        plt.close(fig)
        return

    T = sorted(all_T)
    ax.plot(T, T, "k--", label="Ideal")
    mark_cpu(ax, T)
    ax.set_xticks(T)
    ax.set(
        xlabel="Number of threads",
        ylabel="Speedup vs sequential",
        title="Experiment 1: speedup for every problem size",
    )
    ax.legend()

    save_fig(fig, "speedup_all.png")


def plot_efficiency_overview(rows, sizes):
    """Parallel efficiency against threads, one curve per problem size."""

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    all_T = set()

    for i, n in enumerate(sizes):

        par = parallel_rows(rows, n)

        if not par:
            continue

        T = [x["threads"] for x in par]
        all_T.update(T)

        ax.plot(
            T, [x["efficiency_pct"] for x in par], "o-",
            color=color_for(i, len(sizes), plt.cm.viridis),
            label=f"n={n}",
        )

    if not all_T:
        plt.close(fig)
        return

    T = sorted(all_T)
    ax.axhline(100, color="k", linestyle="--", label="Ideal (100%)")
    mark_cpu(ax, T)
    ax.set_xticks(T)
    ax.set(
        xlabel="Number of threads",
        ylabel="Parallel efficiency (%)",
        title="Experiment 1: efficiency for every problem size",
    )
    ax.legend()

    save_fig(fig, "efficiency_all.png")


def plot_time_vs_size(rows, sizes, threads):
    """Execution time against the number of qubits (log scale)."""

    seq = sorted(
        [x for x in rows if x["approach"] == "Sequential"],
        key=lambda x: x["n"],
    )

    if not seq:
        return

    fig, ax = plt.subplots(figsize=(6.6, 4.6))

    ax.plot(
        [x["n"] for x in seq], [x["mean_ms"] for x in seq],
        "ks--", label="Sequential",
    )

    for i, T in enumerate(threads):

        pts = sorted(
            [
                x for x in rows
                if x["approach"] == "Parallel" and x["threads"] == T
            ],
            key=lambda x: x["n"],
        )

        if not pts:
            continue

        ax.plot(
            [x["n"] for x in pts], [x["mean_ms"] for x in pts], "o-",
            color=color_for(i, len(threads), plt.cm.plasma),
            label=f"T={T}",
        )

    ax.set_yscale("log")
    ax.set_xticks(sizes)
    ax.set(
        xlabel="Number of qubits n  (N = 2^n amplitudes)",
        ylabel="Execution time (ms, log scale)",
        title="Experiment 1: execution time against problem size",
    )
    ax.legend(ncol=2)

    save_fig(fig, "time_vs_size.png")


# =========================================================
# 9. EXPERIMENT 2 PLOTS
# =========================================================

STYLE = {
    "mutex": ("tab:orange", "s"),
    "atomic": ("tab:blue", "o"),
}


def chunk_axis(ax, chunks):

    ax.set_xscale("log", base=2)
    ax.set_xticks(chunks)
    ax.set_xticklabels([str(c) for c in chunks], rotation=30)
    ax.minorticks_off()


def plot_dynamic(rows, threads_list, chunks, sched_n):
    """One figure per thread count: time and speedup against chunk size."""

    seq = [x for x in rows if x["schedule"] == "sequential"]
    seq_ms = seq[0]["mean_ms"] if seq else None

    for T in threads_list:

        subset = [
            x for x in rows
            if x["threads"] == T
            and x["schedule"] in ("static", "mutex", "atomic")
        ]
        statics = [x for x in subset if x["schedule"] == "static"]

        if not statics:
            continue

        static = statics[0]

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
        fig.suptitle(
            f"Experiment 2 | scheduling strategies | n={sched_n}, T={T}"
        )

        for schedule, (color, marker) in STYLE.items():

            sel = sorted(
                [x for x in subset if x["schedule"] == schedule],
                key=lambda x: x[CHUNK_FIELD],
            )

            if not sel:
                continue

            xs = [x[CHUNK_FIELD] for x in sel]

            ax[0].errorbar(
                xs, [x["mean_ms"] for x in sel],
                yerr=[x["std_ms"] for x in sel],
                fmt=marker + "-", color=color, capsize=3, label=schedule,
            )
            ax[1].plot(
                xs, [x["speedup"] for x in sel], marker + "-",
                color=color, label=schedule,
            )

            best = max(sel, key=lambda x: x["speedup"])
            ax[1].annotate(
                f"{best['speedup']:.2f}x",
                xy=(best[CHUNK_FIELD], best["speedup"]),
                xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=8, color=color,
            )

        ax[0].axhline(
            static["mean_ms"], color="black", linestyle="--",
            label=f"Static ({static['mean_ms']:.1f} ms)",
        )

        if seq_ms:
            ax[0].axhline(
                seq_ms, color="tab:red", linestyle=":",
                label=f"Sequential ({seq_ms:.1f} ms)",
            )

        ax[1].axhline(
            static["speedup"], color="black", linestyle="--",
            label=f"Static ({static['speedup']:.2f}x)",
        )

        ax[0].set(
            xlabel="Chunk size (work items)",
            ylabel="Execution time (ms)",
            title="Execution time vs chunk size",
        )
        ax[1].set(
            xlabel="Chunk size (work items)",
            ylabel="Speedup vs sequential",
            title="Speedup vs chunk size",
        )

        for axis in ax:
            chunk_axis(axis, chunks)
            axis.legend()

        save_fig(fig, f"dynamic_T{T}.png")


def plot_strategies(rows, threads_list):
    """Static against the best chunk of mutex and atomic, for each T."""

    series = {"static": [], "mutex": [], "atomic": []}

    for T in threads_list:

        for schedule in series:

            sel = [
                x for x in rows
                if x["threads"] == T and x["schedule"] == schedule
            ]

            series[schedule].append(
                max(sel, key=lambda x: x["speedup"]) if sel else None
            )

    if all(v is None for v in series["static"]):
        return

    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    width = 0.26
    colors = {
        "static": "tab:green",
        "mutex": STYLE["mutex"][0],
        "atomic": STYLE["atomic"][0],
    }
    top = 0.0

    for j, schedule in enumerate(("static", "mutex", "atomic")):

        for i, best in enumerate(series[schedule]):

            if best is None:
                continue

            x = i + (j - 1) * width
            ax.bar(
                x, best["speedup"], width, color=colors[schedule],
                label=(
                    {"static": "Static",
                     "mutex": "Dynamic, mutex (best chunk)",
                     "atomic": "Dynamic, atomic (best chunk)"}[schedule]
                    if i == 0 else None
                ),
            )

            text = f"{best['speedup']:.2f}"

            if schedule != "static":
                text += f"\nc={best[CHUNK_FIELD]}"

            ax.text(
                x, best["speedup"], text, ha="center", va="bottom",
                fontsize=7.5,
            )

            top = max(top, best["speedup"])

    ax.set_xticks(range(len(threads_list)))
    ax.set_xticklabels([f"T={t}" for t in threads_list])
    ax.set_ylim(0, top * 1.22 if top else 1)
    ax.set(
        ylabel="Speedup vs sequential",
        title="Experiment 2: static vs best dynamic configuration",
    )
    ax.legend(loc="upper left")

    save_fig(fig, "strategies_vs_threads.png")


def plot_chunk_heatmap(rows, threads_list, chunks):
    """Speedup of mutex and atomic for every (chunk, threads) pair."""

    matrices = {}

    for schedule in ("mutex", "atomic"):

        m = np.full((len(chunks), len(threads_list)), np.nan)

        for x in rows:
            if x["schedule"] == schedule and x["threads"] in threads_list \
                    and x[CHUNK_FIELD] in chunks:
                m[chunks.index(x[CHUNK_FIELD]),
                  threads_list.index(x["threads"])] = x["speedup"]

        matrices[schedule] = m

    values = np.concatenate([m.ravel() for m in matrices.values()])
    values = values[~np.isnan(values)]

    if values.size == 0:
        return

    vmin, vmax = values.min(), values.max()

    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 4.2), sharey=True, constrained_layout=True
    )

    im = None

    for ax, schedule in zip(axes, ("mutex", "atomic")):

        m = matrices[schedule]
        im = ax.imshow(
            m, aspect="auto", cmap="YlGnBu", vmin=vmin, vmax=vmax
        )

        ax.set_xticks(range(len(threads_list)))
        ax.set_xticklabels([f"T={t}" for t in threads_list])
        ax.set_yticks(range(len(chunks)))
        ax.set_yticklabels([str(c) for c in chunks])
        ax.set_title(f"{schedule}")
        ax.grid(False)

        for i in range(len(chunks)):
            for j in range(len(threads_list)):
                if not np.isnan(m[i, j]):
                    ax.text(
                        j, i, f"{m[i, j]:.2f}", ha="center", va="center",
                        fontsize=8,
                        color="white" if m[i, j] > vmin + 0.6 * (vmax - vmin)
                        else "black",
                    )

    axes[0].set_ylabel("Chunk size (work items)")
    fig.colorbar(im, ax=axes, label="Speedup vs sequential")
    fig.suptitle("Experiment 2: speedup for every chunk size and thread count")

    path = os.path.join(PLOTS_DIR, "chunk_heatmap.png")
    fig.savefig(path)
    plt.close(fig)

    print(f"Saved: {path}")


# =========================================================
# 10. LATEX TABLES (same layout and labels as the report)
# =========================================================

def fmt_ms(v):

    return f"{v:.2f}" if v < 10 else f"{v:.1f}"


def write_tex(filename, text):

    path = os.path.join(RESULTS_DIR, filename)

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Saved: {path}")


def write_latex_tables(static_rows, dynamic_rows, sizes, threads,
                       sched_threads, chunks, sched_n):

    tabs = [t for t in threads if t != 1]

    seq = {x["n"]: x for x in static_rows if x["approach"] == "Sequential"}
    par = {
        (x["n"], x["threads"]): x
        for x in static_rows if x["approach"] == "Parallel"
    }

    # ---- Table: execution time ----

    head = " & ".join(f"$T={t}$" for t in tabs)
    body = []

    for n in sizes:

        cells = [str(n), f"$2^{{{n}}}$",
                 fmt_ms(seq[n]["mean_ms"]) if n in seq else "--"]

        for t in tabs:
            cells.append(
                fmt_ms(par[(n, t)]["mean_ms"]) if (n, t) in par else "--"
            )

        body.append(" & ".join(cells) + r" \\")

    write_tex("table_exp1_time.tex", "\n".join([
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Experiment 1: mean execution time (ms), static scheduling}",
        r"\label{tab:exp1-time}",
        r"\small",
        r"\begin{tabular}{" + "c" * (3 + len(tabs)) + "}",
        r"\toprule",
        r"$n$ & $N=2^n$ & Seq. & " + head + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]))

    # ---- Table: speedup and efficiency ----

    body = []

    for n in sizes:

        cells = [str(n)]

        for t in tabs:
            x = par.get((n, t))
            cells.append(
                f"{x['speedup']:.2f} ({x['efficiency_pct']:.0f}\\%)"
                if x else "--"
            )

        body.append(" & ".join(cells) + r" \\")

    write_tex("table_exp1_speedup.tex", "\n".join([
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Experiment 1: speedup $S(T)$ and, in brackets, "
        r"efficiency $E(T)$}",
        r"\label{tab:exp1-speedup}",
        r"\small",
        r"\begin{tabular}{c" + "c" * len(tabs) + "}",
        r"\toprule",
        r"$n$ & " + head + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]))

    # ---- Table: strategies ----

    dyn = {
        (x["schedule"], x["threads"], x[CHUNK_FIELD]): x
        for x in dynamic_rows
    }

    def cell(schedule, t, chunk):

        x = dyn.get((schedule, t, chunk))

        return (
            f"{fmt_ms(x['mean_ms'])} ({x['speedup']:.2f})" if x else "--"
        )

    head = " & ".join(f"$T={t}$" for t in sched_threads)

    body = [
        " & ".join(["Static", "---"]
                   + [cell("static", t, "-") for t in sched_threads])
        + r" \\",
    ]

    for schedule in ("mutex", "atomic"):

        body.append(r"\midrule")

        for c in chunks:
            body.append(
                " & ".join([schedule.capitalize(), str(c)]
                           + [cell(schedule, t, c) for t in sched_threads])
                + r" \\"
            )

    write_tex("table_exp2.tex", "\n".join([
        r"\begin{table}[H]",
        r"\centering",
        rf"\caption{{Experiment 2: mean time in ms and, in brackets, "
        rf"speedup ($n={sched_n}$)}}",
        r"\label{tab:exp2}",
        r"\small",
        r"\begin{tabular}{l r" + "c" * len(sched_threads) + "}",
        r"\toprule",
        r"\textbf{Strategy} & \textbf{Chunk} & " + head + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]))


# =========================================================
# 11. OUTPUTS FROM THE ROWS (shared by a full run and --plots-only)
# =========================================================

def produce_outputs(static_rows, dynamic_rows):

    sizes = sorted({x["n"] for x in static_rows})
    threads = sorted({
        x["threads"] for x in static_rows if x["approach"] == "Parallel"
    })
    sched_threads = sorted({
        x["threads"] for x in dynamic_rows
        if x["schedule"] in ("static", "mutex", "atomic")
    })
    chunks = sorted({
        x[CHUNK_FIELD] for x in dynamic_rows
        if isinstance(x[CHUNK_FIELD], int)
    })
    sched_n = dynamic_rows[0]["n"] if dynamic_rows else 0

    print("\nGenerating plots...")

    plot_static(static_rows, sizes)
    plot_speedup_overview(static_rows, sizes)
    plot_efficiency_overview(static_rows, sizes)
    plot_time_vs_size(static_rows, sizes, threads)

    if dynamic_rows:
        plot_dynamic(dynamic_rows, sched_threads, chunks, sched_n)
        plot_strategies(dynamic_rows, sched_threads)
        plot_chunk_heatmap(dynamic_rows, sched_threads, chunks)

    print("\nGenerating LaTeX tables...")

    write_latex_tables(
        static_rows, dynamic_rows, sizes, threads,
        sched_threads, chunks, sched_n,
    )


# =========================================================
# 12. MAIN
# =========================================================

def main():

    global RESULTS_DIR, PLOTS_DIR, TIMEOUT

    ap = argparse.ArgumentParser(
        description="Benchmark sequential and parallel quantum simulators"
    )

    ap.add_argument("--seq-exe", default=SEQ_EXE)
    ap.add_argument("--par-exe", default=PAR_EXE)
    ap.add_argument("--seq-src", default=SEQ_SRC)
    ap.add_argument("--par-src", default=PAR_SRC)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument(
        "--plots-only", action="store_true",
        help="regenerate plots and tables from the existing CSV files",
    )

    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument(
        "--sizes", type=int, nargs="+", default=[16, 18, 20, 22]
    )
    ap.add_argument(
        "--threads", type=int, nargs="+", default=[2, 4, 6, 8, 12, 16]
    )
    ap.add_argument("--sched-n", type=int, default=22)
    ap.add_argument(
        "--sched-threads", type=int, nargs="+", default=[2, 4, 8, 12]
    )
    ap.add_argument(
        "--chunks", type=int, nargs="+",
        default=[256, 1024, 4096, 16384, 65536],
    )
    ap.add_argument("--layers", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=TIMEOUT,
                    help="seconds allowed for one execution")
    ap.add_argument("--out", default=RESULTS_DIR)
    ap.add_argument("--plots-dir", default=PLOTS_DIR)
    ap.add_argument(
        "--no-show", action="store_true",
        help="kept for compatibility (plots are always saved, not shown)",
    )

    a = ap.parse_args()

    RESULTS_DIR = os.path.abspath(a.out)
    PLOTS_DIR = os.path.abspath(a.plots_dir)
    TIMEOUT = a.timeout

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # -----------------------------------------------------
    # PLOTS ONLY
    # -----------------------------------------------------

    if a.plots_only:

        produce_outputs(
            load_csv("static_results.csv"),
            load_csv("scheduling_results.csv"),
        )

        print(f"\nPlots directory: {PLOTS_DIR}")
        return

    # -----------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------

    if a.runs < 1:
        sys.exit("--runs must be at least 1")

    if any(n < 2 for n in a.sizes):
        sys.exit("All problem sizes must be at least 2.")

    if any(t < 1 for t in a.threads + a.sched_threads):
        sys.exit("Thread counts must be positive.")

    if any(c < 1 for c in a.chunks):
        sys.exit("Chunk sizes must be positive.")

    if a.sched_n < 2:
        sys.exit("--sched-n must be at least 2.")

    chunks = sorted(set(a.chunks))

    seq_exe = os.path.abspath(a.seq_exe)
    par_exe = os.path.abspath(a.par_exe)
    seq_src = os.path.abspath(a.seq_src)
    par_src = os.path.abspath(a.par_src)

    # -----------------------------------------------------
    # COMPILE
    # -----------------------------------------------------

    if not a.no_compile:

        print("\nCompiling sequential simulator...")
        compile_program(seq_src, seq_exe, ["-O3", "-march=native"])

        print("\nCompiling parallel simulator...")
        compile_program(
            par_src, par_exe, ["-O3", "-march=native", "-pthread"]
        )

        print("\nBoth executables are ready.")

    if not os.path.exists(seq_exe):
        sys.exit(f"Sequential executable not found: {seq_exe}")

    if not os.path.exists(par_exe):
        sys.exit(f"Parallel executable not found: {par_exe}")

    # -----------------------------------------------------
    # EXPERIMENT 1: sequential vs parallel static
    # -----------------------------------------------------

    print("\n\nEXPERIMENT 1: SEQUENTIAL VS PARALLEL STATIC")
    print("Running benchmarks...\n")

    static_log = CsvLog("static_results.csv", STATIC_FIELDS)
    static_rows = []
    seq_cache = {}                       # n -> (mean, reference <Z0>)

    for n in a.sizes:

        print(f"\n--- Problem size: n={n} ---")

        seq = benchmark_seq(seq_exe, n, a.layers, a.runs)
        ref_z0 = seq["z0"][0]
        seq_cache[n] = (seq["mean"], ref_z0)

        row = make_row(
            seq, seq["mean"], ref_z0, 1, n=n, approach="Sequential"
        )
        check(f"sequential n={n}", row["max_dev"])
        static_rows.append(row)
        static_log.add(row)

        print(f"Sequential mean: {seq['mean']:.3f} ms")

        for T in a.threads:

            res = benchmark_parallel(
                par_exe, T, "static", n, a.layers, 4096, a.runs
            )

            row = make_row(
                res, seq["mean"], ref_z0, T, n=n, approach="Parallel"
            )
            check(f"static n={n} T={T}", row["max_dev"])
            static_rows.append(row)
            static_log.add(row)

    static_log.close()
    print_static_table(static_rows)

    # -----------------------------------------------------
    # EXPERIMENT 2: static vs dynamic (mutex, atomic) + chunk size
    # -----------------------------------------------------

    print("\n\nEXPERIMENT 2: SCHEDULING COMPARISON")
    print("Running benchmarks...\n")

    sched_n = a.sched_n

    if sched_n in seq_cache:
        seq_mean, ref_z0 = seq_cache[sched_n]
        print(f"Sequential baseline for n={sched_n} reused from Experiment 1")
        seq_res = None
    else:
        seq_res = benchmark_seq(seq_exe, sched_n, a.layers, a.runs)
        seq_mean, ref_z0 = seq_res["mean"], seq_res["z0"][0]

    print(f"\nSequential baseline for n={sched_n}: {seq_mean:.3f} ms")

    dynamic_log = CsvLog("scheduling_results.csv", DYNAMIC_FIELDS)
    dynamic_rows = []

    seq_row = {
        "n": sched_n, "schedule": "sequential", "threads": 1,
        CHUNK_FIELD: "-", "mean_ms": seq_mean, "std_ms": 0.0,
        "speedup": 1.0, "efficiency_pct": 100.0, "max_dev": 0.0,
    }
    dynamic_rows.append(seq_row)
    dynamic_log.add(seq_row)

    for T in a.sched_threads:

        print(f"\n--- Thread count: T={T} ---")

        configs = [("static", "-", 4096)] + [
            (schedule, c, c)
            for schedule in ("mutex", "atomic") for c in chunks
        ]

        for schedule, label_chunk, chunk in configs:

            res = benchmark_parallel(
                par_exe, T, schedule, sched_n, a.layers, chunk, a.runs
            )

            row = make_row(
                res, seq_mean, ref_z0, T,
                n=sched_n, schedule=schedule, **{CHUNK_FIELD: label_chunk},
            )
            check(f"{schedule} T={T} chunk={label_chunk}", row["max_dev"])
            dynamic_rows.append(row)
            dynamic_log.add(row)

    dynamic_log.close()
    print_dynamic_table(dynamic_rows)

    # -----------------------------------------------------
    # PLOTS AND LATEX TABLES
    # -----------------------------------------------------

    produce_outputs(static_rows, dynamic_rows)

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("BENCHMARK COMPLETED")
    print("=" * 65)

    print(f"\nCSV and LaTeX tables: {RESULTS_DIR}")
    print(f"Plots: {PLOTS_DIR}")

    if MISMATCHES:
        print(
            f"\nWARNING: {len(MISMATCHES)} configuration(s) gave a result "
            "different from the sequential program:"
        )
        for label in MISMATCHES:
            print("  -", label)
    else:
        print(
            "\nCorrectness: all runs match the sequential result "
            f"(deviation <= {TOLERANCE:g})."
        )


if __name__ == "__main__":
    main()