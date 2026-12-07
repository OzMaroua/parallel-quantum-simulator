#!/usr/bin/env python3
"""
bench.py - run the sequential and parallel simulators, collect timings, plot.

Run from the project folder (the one that contains build/):
    python scripts/bench.py
    python scripts/bench.py -n 22 --threads 1 2 4 8
    python scripts/bench.py --baseline parallel      # baseline = parallel exe's own sequential run
    python scripts/bench.py --no-show                # save files only

Needs:  pip install matplotlib
"""
import argparse
import csv
import os
import re
import subprocess
import sys

try:
    import matplotlib
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib is missing. Run:  pip install matplotlib")

# Column layout of qsim_parallel's CSV line (used if -H cannot be read)
DEFAULT_COLS = ("circuit,n,depth,topology,gates,sched,threads,chunk,reduce,"
                "circ_ms,red_ms,speedup,efficiency,norm_err,"
                "fuse,block_bits,ops,ai_flop_per_byte,gflops,abs_speedup").split(",")


def execute(exe, args):
    cmd = [exe] + [str(a) for a in args]
    print(">", " ".join(cmd), flush=True)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError:
        sys.exit(f"cannot find '{exe}'. Run from the project folder or use --seq-exe/--par-exe.")
    if p.returncode != 0:
        sys.exit(f"command failed (exit {p.returncode}):\n{p.stdout}\n{p.stderr}")
    return p.stdout


def parallel_columns(exe):
    try:
        out = subprocess.run([exe, "-H"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if "circ_ms" in line:
                return line.strip().split(",")
    except Exception:
        pass
    return DEFAULT_COLS


def run_parallel(exe, cols, args):
    out = execute(exe, args)
    lines = [l for l in out.strip().splitlines() if l.count(",") >= 9]
    if not lines:
        sys.exit(f"no CSV line in the parallel output:\n{out}")
    vals = lines[-1].strip().split(",")
    row = dict(zip(cols, vals))
    if "circ_ms" not in row:
        sys.exit(f"'circ_ms' column not found. Header={cols}\nLine={vals}")
    print(f"    circ_ms = {row['circ_ms']}", flush=True)
    return row


def run_seq(exe, args):
    """Sequential exe prints a text report: 'Average time: 10.25 seconds'."""
    out = execute(exe, args)
    m = re.search(r"(?:Average|Median|Total)?\s*time:\s*([0-9]*\.?[0-9]+(?:[eE][+-]?\d+)?)\s*(ms|milliseconds|s|sec|seconds)",
                  out, re.IGNORECASE)
    if m:
        v = float(m.group(1))
        ms = v if m.group(2).lower().startswith("m") else v * 1000.0
    else:                                   # fallback: a CSV line with circ_ms
        lines = [l for l in out.strip().splitlines() if l.count(",") >= 9]
        if not lines:
            sys.exit(f"could not find the time in the sequential output:\n{out}")
        ms = float(lines[-1].split(",")[9])
    print(f"    circ_ms = {ms:.3f}", flush=True)
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-exe", default=os.path.join("build", "qsim_seq.exe"))
    ap.add_argument("--par-exe", default=os.path.join("build", "qsim_parallel.exe"))
    ap.add_argument("-n", type=int, default=24, help="qubits")
    ap.add_argument("-d", type=int, default=10, help="depth")
    ap.add_argument("-c", default="random", help="ghz|random|target")
    ap.add_argument("-T", default="linear", help="linear|circular|all")
    ap.add_argument("-r", type=int, default=3, help="repetitions")
    ap.add_argument("--fuse", type=int, default=1, help="fusion width, parallel exe only (1=off)")
    ap.add_argument("--block", type=int, default=0, help="cache-block bits, parallel exe only (0=off)")
    ap.add_argument("--sched", default="static", help="static|mutex|atomic")
    ap.add_argument("--reduce", default="partial", help="partial|mutex")
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 6, 8, 16])
    ap.add_argument("--baseline", choices=["seq", "parallel"], default="seq",
                    help="seq: time qsim_seq.exe (default); parallel: use qsim_parallel's own sequential run")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-show", action="store_true")
    a = ap.parse_args()

    if a.no_show:
        matplotlib.use("Agg")

    cols = parallel_columns(a.par_exe)
    base = ["-n", a.n, "-d", a.d, "-c", a.c, "-T", a.T, "-r", a.r]
    popt = []
    if a.fuse > 1:
        popt += ["-f", a.fuse]
    if a.block > 1:
        popt += ["-B", a.block]

    # ---------------- baseline ----------------
    t_seq = None
    if a.baseline == "seq":
        t_seq = run_seq(a.seq_exe, base)          # unfused sequential program

    # ---------------- parallel sweep ----------------
    rows = []
    for T in a.threads:
        args = base + popt + ["-t", T, "-s", a.sched, "-R", a.reduce]
        if a.sched != "static":
            args += ["-k", a.chunk]
        need_internal = (a.baseline == "parallel" and t_seq is None)
        args += ["-b", 1 if need_internal else 0]
        r = run_parallel(a.par_exe, cols, args)
        t_par = float(r["circ_ms"])
        if need_internal:
            # speedup column = seq_ms / circ_ms  ->  recover seq_ms
            t_seq = float(r["speedup"]) * t_par
            print(f"    baseline (parallel exe, sequential ops) = {t_seq:.3f} ms")
        sp = t_seq / t_par
        eff = sp / T
        kf = (1 / sp - 1 / T) / (1 - 1 / T) if T > 1 else float("nan")
        rows.append({
            "threads": T, "time_ms": t_par, "red_ms": float(r.get("red_ms", 0)),
            "speedup": sp, "efficiency": eff, "karp_flatt": kf,
            "gflops": float(r.get("gflops", 0)),
        })

    # ---------------- table + csv ----------------
    print(f"\nsequential baseline: {t_seq:.1f} ms  ({a.baseline})")
    print(f"{'T':>3} {'time_ms':>11} {'speedup':>8} {'eff':>6} {'karp-flatt':>10} {'GFLOP/s':>8}")
    for x in rows:
        print(f"{x['threads']:>3} {x['time_ms']:>11.1f} {x['speedup']:>8.2f} "
              f"{x['efficiency']:>6.2f} {x['karp_flatt']:>10.3f} {x['gflops']:>8.2f}")
    with open(a.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---------------- plots ----------------
    T = [x["threads"] for x in rows]
    cores = os.cpu_count() or 0
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    fig.suptitle(f"n={a.n}, d={a.d}, {a.c}/{a.T}, fuse={a.fuse}, block={a.block}, "
                 f"{a.sched}, reps={a.r}")

    ax[0].plot(T, [x["time_ms"] / 1000 for x in rows], "o-", label="parallel")
    ax[0].axhline(t_seq / 1000, color="r", ls="--", label="sequential")
    ax[0].set(xlabel="threads", ylabel="time (s)", title="Execution time")
    ax[0].legend()

    ax[1].plot(T, [x["speedup"] for x in rows], "o-", label="measured")
    ax[1].plot(T, T, "k--", label="ideal (S = T)")
    ax[1].set(xlabel="threads", ylabel="speedup", title="Speedup")
    ax[1].legend()

    ax[2].plot(T, [x["efficiency"] for x in rows], "o-")
    ax[2].axhline(1.0, color="k", ls="--")
    ax[2].set(xlabel="threads", ylabel="efficiency", title="Efficiency",
              ylim=(0, max(1.15, max(x["efficiency"] for x in rows) * 1.1)))

    for axis in ax:
        axis.set_xticks(T)
        axis.grid(alpha=0.3)
        if cores:
            axis.axvline(cores, color="g", ls=":", alpha=0.7)
    if cores:
        ax[1].text(cores, 0.02, f" {cores} logical cores", color="g",
                   transform=ax[1].get_xaxis_transform(), va="bottom")

    fig.tight_layout()
    fig.savefig(a.out + ".png", dpi=200)
    print(f"\nsaved {a.out}.csv and {a.out}.png")
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()