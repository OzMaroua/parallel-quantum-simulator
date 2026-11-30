#!/usr/bin/env python3
"""
scaling.py - run qsim for several state sizes and thread counts, save the
results to CSV and plot speedup / efficiency against the number of threads.

Usage (from the folder containing qsim.exe or qsim):
    python scaling.py                       # default grid
    python scaling.py --sizes 16 20 22 --threads 1 2 4 6 8 16 --reps 5
    python scaling.py --sched mutex         # another scheduling variant
    python scaling.py --from-csv scaling.csv   # re-plot without re-running

Needs: Python 3.8+ and matplotlib  (pip install matplotlib)
"""
import argparse
import csv
import os
import subprocess
import sys

HEADER = ["circuit", "n", "depth", "topology", "gates", "sched", "threads",
          "chunk", "reduce", "circ_ms", "red_ms", "speedup", "efficiency",
          "norm_err"]


def find_exe(user_exe):
    if user_exe:
        return user_exe
    for cand in ("qsim.exe", "qsim", os.path.join(".", "qsim")):
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    sys.exit("Cannot find qsim.exe / qsim in this folder. Build it first or use --exe.")


def run(exe, args):
    """Run qsim once and return its CSV line as a dict."""
    res = subprocess.run([exe] + args, capture_output=True, text=True)
    if res.returncode != 0 or not res.stdout.strip():
        sys.exit(f"qsim failed (exit {res.returncode}) for args {args}\n{res.stderr}")
    line = res.stdout.strip().splitlines()[-1]
    return dict(zip(HEADER, line.split(",")))


def collect(a):
    exe = find_exe(a.exe)
    rows = []
    for n in a.sizes:
        base = run(exe, ["-n", str(n), "-d", str(a.depth), "-s", "seq",
                         "-r", str(a.reps), "-c", a.circuit])
        seq_ms = float(base["circ_ms"])
        print(f"n={n:<3} sequential: {seq_ms:9.2f} ms", flush=True)
        for t in a.threads:
            r = run(exe, ["-n", str(n), "-d", str(a.depth), "-t", str(t),
                          "-s", a.sched, "-b", "0", "-r", str(a.reps),
                          "-c", a.circuit])
            ms = float(r["circ_ms"])
            sp = seq_ms / ms
            rows.append({"n": n, "threads": t, "sched": a.sched, "seq_ms": seq_ms,
                         "par_ms": ms, "speedup": sp, "efficiency": sp / t})
            print(f"n={n:<3} T={t:<3} {a.sched:<7} {ms:9.2f} ms  "
                  f"speedup {sp:5.2f}  eff {sp / t:5.2f}", flush=True)
    return rows


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "threads", "sched", "seq_ms",
                                          "par_ms", "speedup", "efficiency"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}")


def load_csv(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({"n": int(r["n"]), "threads": int(r["threads"]),
                         "sched": r["sched"], "seq_ms": float(r["seq_ms"]),
                         "par_ms": float(r["par_ms"]),
                         "speedup": float(r["speedup"]),
                         "efficiency": float(r["efficiency"])})
    return rows


def plot(rows, png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("matplotlib is missing: run  pip install matplotlib  then use --from-csv")

    cores = os.cpu_count() or 0
    sizes = sorted({r["n"] for r in rows})
    threads = sorted({r["threads"] for r in rows})
    sched = rows[0]["sched"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for n in sizes:
        pts = sorted((r for r in rows if r["n"] == n), key=lambda r: r["threads"])
        mb = 16 * 2 ** n / 2 ** 20
        label = f"n={n} ({mb:g} MB)"
        ax1.plot([p["threads"] for p in pts], [p["speedup"] for p in pts],
                 marker="o", label=label)
        ax2.plot([p["threads"] for p in pts], [p["efficiency"] for p in pts],
                 marker="o", label=label)

    ax1.plot(threads, threads, "k--", linewidth=1, label="ideal")
    ax2.axhline(1.0, color="k", linestyle="--", linewidth=1, label="ideal")
    for ax in (ax1, ax2):
        if cores:
            ax.axvline(cores, color="gray", linestyle=":", linewidth=1.2)
            ax.text(cores, ax.get_ylim()[1] * 0.97, f" {cores} logical cores",
                    color="gray", va="top", fontsize=8)
        ax.set_xticks(threads)
        ax.set_xlabel("threads")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    ax1.set_ylabel("speedup  (T_seq / T_par)")
    ax1.set_title(f"Speedup vs threads ({sched} scheduling)")
    ax2.set_ylabel("efficiency  (speedup / threads)")
    ax2.set_title("Parallel efficiency")
    fig.tight_layout()
    fig.savefig(png, dpi=160)
    print(f"saved {png}")

    print("\nsummary (best speedup per size):")
    for n in sizes:
        best = max((r for r in rows if r["n"] == n), key=lambda r: r["speedup"])
        print(f"  n={n}: {best['speedup']:.2f}x at {best['threads']} threads "
              f"(efficiency {best['efficiency']:.2f})")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exe", help="path to qsim executable (auto-detected)")
    p.add_argument("--sizes", type=int, nargs="+", default=[16, 20, 22],
                   help="qubit counts (RAM needed: 16 * 2^n bytes)")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 6, 8, 16])
    p.add_argument("--depth", type=int, default=20)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--sched", default="static", choices=["static", "mutex", "atomic"])
    p.add_argument("--circuit", default="random", choices=["random", "ghz"])
    p.add_argument("--out", default="scaling", help="output file prefix")
    p.add_argument("--from-csv", help="skip running, plot an existing CSV")
    a = p.parse_args()

    if a.from_csv:
        rows = load_csv(a.from_csv)
    else:
        print(f"logical cores reported by the OS: {os.cpu_count()}")
        rows = collect(a)
        save_csv(rows, a.out + ".csv")
    plot(rows, a.out + ".png")


if __name__ == "__main__":
    main()
