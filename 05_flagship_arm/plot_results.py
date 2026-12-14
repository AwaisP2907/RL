"""
Plots of the comparison, from the files evaluate.py and train_ppo.py wrote.

    python plot_results.py

figs/results_comparison.png   the main plot: final error and success rate, every condition
figs/error_vs_time.png        distance to target against time on the nominal arm
figs/training_curves.png      how the PPO policies improved during training
"""
import csv
import glob
import json
import os

import numpy as np

from armsim import plotstyle, tasks
from armsim.params import ROOT

plt = plotstyle.apply()
FIGS = os.path.join(ROOT, "figs")
RESULTS = os.path.join(ROOT, "results")

# (key in results, legend label, colour, marker)
SERIES = [
    ("ik_pd", "IK + PD baseline", plotstyle.GREY, "s"),
    ("ppo_nominal", "PPO, trained on the nominal arm", plotstyle.LIGHT_BLUE, "o"),
    ("ppo_dr", "PPO, trained with mass and friction randomised", plotstyle.BLUE, "o"),
]
SHORT = {"nominal": "nominal", "mass -40 %": "mass\n−40 %", "mass +15 %": "mass\n+15 %",
         "friction x0.25": "friction\n×0.25", "friction x2": "friction\n×2",
         "mass -40 %, friction x0.25": "mass −40 %\nfriction ×0.25",
         "mass +15 %, friction x2": "mass +15 %\nfriction ×2"}


def members(res, key):
    """The controllers behind one series: the baseline itself, or all seeds of a PPO kind."""
    if key == "ik_pd":
        return ["ik_pd"]
    return res["groups"].get(key, {}).get("seeds", [])


def final_errors(traces, dt, names, cond):
    n = max(1, int(round(tasks.FINAL_WINDOW / dt)))
    return [traces[f"{nm}|{cond}"][:, -n:].mean(axis=1) * 1000 for nm in names]


def comparison(res, traces, dt):
    conds = [c for c, _, _ in tasks.CONDITIONS]
    series = [s for s in SERIES if members(res, s[0])]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.6, 6.6), sharex=True, gridspec_kw={"height_ratios": [1.25, 1]})
    width = 0.8 / len(series)
    for i, (key, label, colour, marker) in enumerate(series):
        names = members(res, key)
        x = np.arange(len(conds)) + (i - (len(series) - 1) / 2) * width
        med, lo, hi, rate, rate_each = [], [], [], [], []
        for c in conds:
            per_seed = final_errors(traces, dt, names, c)
            pooled = np.concatenate(per_seed)
            med.append(np.median(pooled))
            lo.append(np.percentile(pooled, 5))
            hi.append(np.percentile(pooled, 95))
            each = [100 * res["controllers"][nm][c]["success_rate"] for nm in names]
            rate.append(np.mean(each))
            rate_each.append(each)
        med, lo, hi = map(np.array, (med, lo, hi))
        a1.errorbar(x, med, yerr=[med - lo, hi - med], fmt=marker, color=colour, ms=7, lw=1.6, capsize=3, label=label)
        a2.bar(x, rate, width * 0.86, color=colour)
        if len(names) > 1:                       # one small dot per training seed
            for xi, each in zip(x, rate_each):
                a2.plot([xi] * len(each), each, ".", color=plotstyle.DARK, ms=4.5, zorder=3)
    a1.axhline(tasks.SUCCESS_TOL * 1000, color=plotstyle.DARK, lw=0.9, ls="--")
    a1.text(-0.62, tasks.SUCCESS_TOL * 1000 * 1.08, "10 mm = success", ha="left", va="bottom", fontsize=11)
    a1.set_xlim(-0.66, len(conds) - 0.34)
    a1.set_yscale("log")
    a1.set_ylabel("final fork-tip error (mm)")
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    a1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, handletextpad=0.4)
    a2.set_ylabel("successful reaches (%)")
    a2.set_ylim(0, 105)
    a2.set_xticks(np.arange(len(conds)))
    a2.set_xticklabels([SHORT.get(c, c) for c in conds])
    a2.set_xlabel("arm the controllers were tested on (200 held-out reaches each)")
    fig.tight_layout()
    path = os.path.join(FIGS, "results_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


def error_vs_time(res, traces, dt):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for key, label, colour, _ in SERIES:
        names = members(res, key)
        if not names:
            continue
        d = np.concatenate([traces[f"{nm}|nominal"] for nm in names]) * 1000
        t = np.arange(d.shape[1]) * dt
        ax.fill_between(t, np.percentile(d, 10, axis=0), np.percentile(d, 90, axis=0), color=colour, alpha=0.18, lw=0)
        ax.plot(t, np.median(d, axis=0), color=colour, lw=2.2, label=label)
    ax.axhline(tasks.SUCCESS_TOL * 1000, color=plotstyle.DARK, lw=0.9, ls="--")
    ax.text(t[-1], tasks.SUCCESS_TOL * 1000 * 1.1, "10 mm", ha="right", va="bottom", fontsize=11)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("time since the target was given (s)")
    ax.set_ylabel("distance from fork tip to target (mm)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    path = os.path.join(FIGS, "error_vs_time.png")
    fig.savefig(path)
    plt.close(fig)
    print("saved", path, "(line = median reach, band = middle 80 % of reaches)")


def training_curves():
    files = sorted(glob.glob(os.path.join(RESULTS, "training", "ppo_*.csv")))
    if not files:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    seen = set()
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        rows = list(csv.DictReader(open(f)))
        steps = np.array([float(r["timesteps"]) for r in rows]) / 1e6
        med = np.array([float(r["median_final_mm"]) for r in rows])
        k = 15                                             # smooth over 15 updates
        if len(med) > k:
            med = np.convolve(med, np.ones(k) / k, mode="valid")
            steps = steps[k - 1:]
        dr = "_dr_" in name
        colour = plotstyle.BLUE if dr else plotstyle.LIGHT_BLUE
        label = None if dr in seen else ("with mass and friction randomised" if dr else "nominal arm only")
        seen.add(dr)
        ax.plot(steps, med, color=colour, lw=1.6, label=label)
    ax.axhline(tasks.SUCCESS_TOL * 1000, color=plotstyle.DARK, lw=0.9, ls="--")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("training experience (million 50 ms steps)")
    ax.set_ylabel("median final error while training (mm)")
    ax.legend(loc="upper right", title="PPO trained on (3 random seeds each)")
    fig.tight_layout()
    path = os.path.join(FIGS, "training_curves.png")
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)


def main():
    os.makedirs(FIGS, exist_ok=True)
    res = json.load(open(os.path.join(RESULTS, "results.json")))
    z = np.load(os.path.join(RESULTS, "traces.npz"))
    dt = float(z["dt"])
    comparison(res, z, dt)
    error_vs_time(res, z, dt)
    training_curves()


if __name__ == "__main__":
    main()
