"""
Real step response against the simulated one.

    python plot_step_overlay.py      ->  figs/step_overlay.png

Left:  the 0.1-turn (7.3 deg) step at position gain 180 from the Nov 29 bench session,
       the same log as the blue curve in the portfolio plot.
Right: the same step at position gain 20. This log was NOT used to fit anything.

Each panel shows the logged encoder angle, the simulation with the numbers guessed
before looking at any log, and the simulation after friction and rotor inertia were
fitted (sysid_bench.py). Bench set-up: one actuator, gearbox on, nothing on the output.
"""
import json
import os

import numpy as np

from armsim import plotstyle
from armsim.params import ROOT, load_params
from sysid_bench import BENCH_VEL_GAIN, load_step, simulate_bench_step

FIGS = os.path.join(ROOT, "figs")


def main():
    plt = plotstyle.apply()
    P = load_params()
    with open(os.path.join(ROOT, "results", "bench_fit.json")) as fh:
        fit = json.load(fh)
    delay = fit["inertia"]["log_delay_s"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    panels = [("tune_pos_180.csv", 180.0, 40, "position gain 180 (used for the fit)"),
              ("tune_pos_20.csv", 20.0, 600, "position gain 20 (not used for the fit)")]
    for ax, (name, pg, win_ms, title) in zip(axes, panels):
        t_r, q_r, _ = load_step(name)
        T = win_ms / 1000 + 0.02
        t_p, q_p = simulate_bench_step(P, pg, BENCH_VEL_GAIN, 0.0, T=T, **fit["first_guess"])
        t_f, q_f = simulate_bench_step(P, pg, BENCH_VEL_GAIN, 0.0, T=T, **fit["fitted"])
        ax.axhline(36.0 / P["actuator"]["gear_ratio"]["value"], color=plotstyle.DARK, lw=0.9, ls="--")
        ax.plot((t_p + delay) * 1e3, q_p, color=plotstyle.GREY, lw=1.8, ls=(0, (4, 2)), label="sim, first guesses")
        ax.plot((t_f + delay) * 1e3, q_f, color=plotstyle.BLUE, lw=2.2, label="sim, fitted to bench logs")
        ax.plot(t_r * 1e3, q_r, "o", ms=3.2, color=plotstyle.DARK, mfc="white", mew=0.9, label="real actuator (logged)")
        ax.set_xlim(-0.05 * win_ms, win_ms)
        ax.set_ylim(-0.5, 8.6)
        ax.set_xlabel("time after step (ms)")
        ax.set_title(title, fontsize=12)
    axes[0].set_ylabel("joint angle (deg)")
    axes[0].text(axes[0].get_xlim()[1], 7.33 + 0.18, "commanded 7.3°", ha="right", va="bottom", fontsize=11)
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    os.makedirs(FIGS, exist_ok=True)
    out = os.path.join(FIGS, "step_overlay.png")
    fig.savefig(out)
    print("saved", out)
    for label, c in fit["checks"].items():
        print(f"  {label}: rms {c['rms_deg_first_guess']:.2f} deg with first guesses, {c['rms_deg_fitted']:.2f} deg fitted")


if __name__ == "__main__":
    main()
