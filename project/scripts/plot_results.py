#!/usr/bin/env python3
import sys
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv = sys.argv[1] if len(sys.argv) > 1 else "results/results.csv"
outdir = sys.argv[2] if len(sys.argv) > 2 else "results/plots"
os.makedirs(outdir, exist_ok=True)

df = pd.read_csv(csv)
df["workers"] = df["procs"] * df["threads"]
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3})

report = []

for mode in sorted(df["mode"].unique()):
    d = df[df["mode"] == mode]
    title = "Pi estimation" if mode == "pi" else "European option pricing"

    seq = d[d.experiment == "seq"]
    strong = d[d.experiment == "strong"]
    if len(seq) and len(strong):
        t_seq = seq["time_s"].mean()
        g = (strong.groupby(["procs", "threads", "workers"], as_index=False)
                   .agg(time_s=("time_s", "mean"), time_std=("time_s", "std")))
        g["speedup"] = t_seq / g["time_s"]
        g["efficiency"] = g["speedup"] / g["workers"]
        with np.errstate(divide="ignore", invalid="ignore"):
            g["karp_flatt"] = np.where(g.workers > 1,
                                       (1 / g.speedup - 1 / g.workers) / (1 - 1 / g.workers), np.nan)

        report.append(f"\n## {title} -- strong scaling (N = {int(strong.trials.iloc[0]):,}, "
                      f"T_seq = {t_seq:.3f} s)\n")
        report.append("| P (MPI) | T (OpenMP) | P x T | time (s) | speedup | efficiency | Karp-Flatt e |")
        report.append("|---|---|---|---|---|---|---|")
        for _, r in g.sort_values(["workers", "procs"]).iterrows():
            kf = "" if np.isnan(r.karp_flatt) else f"{r.karp_flatt:.4f}"
            report.append(f"| {int(r.procs)} | {int(r.threads)} | {int(r.workers)} | {r.time_s:.3f} | "
                          f"{r.speedup:.2f} | {r.efficiency * 100:.1f}% | {kf} |")

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        maxw = g.workers.max()
        for T, gt in g.groupby("threads"):
            gt = gt.sort_values("workers")
            ax[0].plot(gt.workers, gt.speedup, "o-", label=f"{T} thread(s)/process")
            ax[1].plot(gt.workers, gt.efficiency * 100, "o-", label=f"{T} thread(s)/process")
            for _, r in gt.iterrows():
                ax[0].annotate(f"{int(r.procs)}x{int(r.threads)}", (r.workers, r.speedup),
                               textcoords="offset points", xytext=(4, -10), fontsize=7)
        ax[0].plot([1, maxw], [1, maxw], "k--", lw=1, label="ideal (linear)")
        ax[0].set(xlabel="total workers P x T", ylabel="speedup  T_seq / T_par",
                  title=f"{title}: speedup")
        ax[1].axhline(100, color="k", ls="--", lw=1)
        ax[1].set(xlabel="total workers P x T", ylabel="efficiency (%)",
                  title=f"{title}: efficiency", ylim=(0, 115))
        for a in ax:
            a.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{outdir}/{mode}_strong_speedup_efficiency.png")
        plt.close(fig)

        g2 = g.sort_values(["workers", "procs"])
        labels = [f"{p}x{t}" for p, t in zip(g2.procs, g2.threads)]
        fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(g2) + 2), 4.5))
        ax.bar(["seq"] + labels, [t_seq] + list(g2.time_s),
               yerr=[seq.time_s.std()] + list(g2.time_std.fillna(0)),
               color=["#888"] + ["#3b75af"] * len(g2), capsize=3)
        ax.set(xlabel="configuration  P (processes) x T (threads)", ylabel="time (s)",
               title=f"{title}: execution time per configuration")
        plt.setp(ax.get_xticklabels(), rotation=45)
        fig.tight_layout()
        fig.savefig(f"{outdir}/{mode}_strong_times.png")
        plt.close(fig)

    weak = d[d.experiment == "weak"]
    if len(weak):
        w = weak.groupby(["procs", "threads", "workers", "trials"], as_index=False)["time_s"].mean()
        w = w.sort_values("workers")
        t1 = w[w.workers == 1]["time_s"].mean()
        w["weak_eff"] = t1 / w["time_s"]
        report.append(f"\n## {title} -- weak scaling\n")
        report.append("| P x T | trials | time (s) | weak efficiency |")
        report.append("|---|---|---|---|")
        for _, r in w.iterrows():
            report.append(f"| {int(r.procs)}x{int(r.threads)} | {int(r.trials):,} | {r.time_s:.3f} | {r.weak_eff * 100:.1f}% |")
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].plot(w.workers, w.time_s, "o-")
        ax[0].axhline(t1, color="k", ls="--", lw=1, label="ideal (constant time)")
        ax[0].set(xlabel="total workers P x T", ylabel="time (s)", title=f"{title}: weak scaling time",
                  ylim=(0, None))
        ax[0].legend(fontsize=8)
        ax[1].plot(w.workers, w.weak_eff * 100, "o-")
        ax[1].axhline(100, color="k", ls="--", lw=1)
        ax[1].set(xlabel="total workers P x T", ylabel="weak efficiency (%)",
                  title=f"{title}: weak efficiency", ylim=(0, 115))
        fig.tight_layout()
        fig.savefig(f"{outdir}/{mode}_weak_scaling.png")
        plt.close(fig)

    size = d[d.experiment == "size"]
    if len(size):
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for prog, s in size.groupby("program"):
            s = s.sort_values("trials")
            lab = "sequential" if prog == "seq" else f"hybrid {s.procs.iloc[0]}x{s.threads.iloc[0]}"
            ax[0].loglog(s.trials, s.time_s, "o-", label=lab)
            ax[1].loglog(s.trials, s.abs_error, "o-", label=f"|error| {lab}")
        s = size[size.program == "hybrid"].sort_values("trials")
        ax[1].loglog(s.trials, s.std_error, "k--", lw=1, label="std. error ~ 1/sqrt(N)")
        ax[0].set(xlabel="trials N", ylabel="time (s)", title=f"{title}: time vs problem size")
        ax[1].set(xlabel="trials N", ylabel="absolute error",
                  title=f"{title}: convergence to the true value")
        for a in ax:
            a.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{outdir}/{mode}_size_and_convergence.png")
        plt.close(fig)

        s = s.copy()
        report.append(f"\n## {title} -- convergence (hybrid)\n")
        report.append("| trials | estimate | reference | abs error | std error |")
        report.append("|---|---|---|---|---|")
        for _, r in s.iterrows():
            report.append(f"| {int(r.trials):,} | {r.estimate:.8f} | {r.reference:.8f} | "
                          f"{r.abs_error:.2e} | {r.std_error:.2e} |")

text = "# Benchmark summary\n" + "\n".join(report) + "\n"
with open(os.path.join(outdir, "summary.md"), "w") as f:
    f.write(text)
print(text)
