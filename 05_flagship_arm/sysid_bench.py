"""
Fit the actuator's friction and rotor inertia to the real bench logs.

    python sysid_bench.py

Reads (never writes) the Nov 29 bring-up logs of actuator #1 on the bench, gearbox
attached, nothing on the output:

  1. Friction from the slow trapezoid moves (g4b, g4c, g5_final). While the motor
     turns at a steady speed, all of its current goes into friction, so
         current = Coulomb x sign(speed) + viscous x speed
     is a straight-line fit.
  2. Rotor inertia from one step response (tune_pos_180.csv, the "up" step). During a
     0.1-turn step the drive sits at its current limit, so the motor accelerates as
     fast as its inertia allows: the rise time measures the inertia directly. The
     bench model is simulated for a range of inertias and the best match is kept.
  3. A check on a log that was NOT used for fitting (tune_pos_20.csv).

Results go to results/bench_fit.json. Copy them into params/arm_params.yaml by hand
(that file stays the single place a number is defined).
"""
import json
import os

import mujoco
import numpy as np
import pandas as pd

from armsim.build_model import bench_xml
from armsim.drive import OdriveAxis
from armsim.params import ROOT, load_params, val

LOGS = r"C:\Users\awais\Downloads\Food\FIRMWARE\odrive_bringup\logs"
RESULTS = os.path.join(ROOT, "results")
BENCH_CURRENT_LIMIT = 10.0     # A, config.py at the time of the bench tests
BENCH_VEL_GAIN = 0.075


# ------------------------------------------------------------------ the bench sim
def simulate_bench_step(P, pos_gain, vel_gain, int_gain, step_turns=0.1, T=0.8,
                        rotor_inertia=None, friction_coulomb=None, friction_viscous=None,
                        backlash_deg=None, delay=0.0):
    """Step the bench actuator's setpoint by `step_turns` motor turns at t = delay.

    Returns time (s) and the angle the encoder would report, converted to joint degrees.
    """
    xml = bench_xml(P, rotor_inertia=rotor_inertia, friction_coulomb=friction_coulomb,
                    friction_viscous=friction_viscous, backlash_deg=backlash_deg)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    N = val(P, "actuator.gear_ratio")
    ax = OdriveAxis(N, val(P, "actuator.torque_constant"), pos_gain, vel_gain, int_gain,
                    BENCH_CURRENT_LIMIT, val(P, "actuator.vel_limit"),
                    val(P, "actuator.current_loop_bandwidth"), m.opt.timestep)
    step_joint = step_turns * 2 * np.pi / N
    n = int(round(T / m.opt.timestep))
    t = np.zeros(n)
    q = np.zeros(n)
    for i in range(n):
        sp = step_joint if d.time >= delay else 0.0
        d.ctrl[0] = ax.update(sp, d.qpos[0], d.qvel[0])
        mujoco.mj_step(m, d)
        t[i] = d.time
        q[i] = d.qpos[0]
    return t, np.degrees(q)


# ------------------------------------------------------------------ reading logs
def load_step(name, phase="up"):
    """One step from a tune_*.csv log -> time after the command (s), joint angle (deg), current (A)."""
    P = load_params()
    N = val(P, "actuator.gear_ratio")
    d = pd.read_csv(os.path.join(LOGS, name))
    still = d[d.phase == "still"]
    seg = d[d.phase == phase]
    base = still.pos.iloc[-200:].mean()
    t0 = seg.t.iloc[0]
    # a few samples before the step, for the plot
    pre = still.iloc[-15:]
    t = np.concatenate([pre.t.values - t0, seg.t.values - t0])
    pos = np.concatenate([pre.pos.values, seg.pos.values]) - base
    iq = np.concatenate([pre.Iq.values, seg.Iq.values])
    sign = 1.0 if phase == "up" else -1.0
    return t, sign * pos * 360.0 / N, iq


def fit_friction(P):
    """Coulomb and viscous friction from the steady-speed parts of the trapezoid moves."""
    kt = val(P, "actuator.torque_constant")
    N = val(P, "actuator.gear_ratio")
    V, I = [], []
    files = sorted(f for f in os.listdir(LOGS) if f.startswith(("g4b_", "g4c_", "g5_final_")))
    for f in files:
        d = pd.read_csv(os.path.join(LOGS, f))
        tu = np.arange(d.t.iloc[0], d.t.iloc[-1], 0.002)                 # even 2 ms grid
        pos = np.interp(tu, d.t, d.pos_estimate)
        iq = np.interp(tu, d.t, d.Iq)
        k = np.ones(25) / 25                                              # 50 ms average
        pos_s, iq_s = np.convolve(pos, k, "same"), np.convolve(iq, k, "same")
        vel = np.gradient(pos_s, tu)
        acc = np.gradient(vel, tu)
        ok = (np.abs(vel) > 0.5) & (np.abs(acc) < 0.5)
        ok[:30] = ok[-30:] = False
        V.append(vel[ok])
        I.append(iq_s[ok])
    V, I = np.concatenate(V), np.concatenate(I)
    A = np.column_stack([np.sign(V), V, np.ones_like(V)])
    (ic, b, off), *_ = np.linalg.lstsq(A, I, rcond=None)
    slope_raw = float(b)
    if b < 0:
        # Current did not rise with speed over this range (it fell slightly). A negative
        # viscous term would add energy in the sim, so fit dry friction on its own.
        (ic, off), *_ = np.linalg.lstsq(A[:, [0, 2]], I, rcond=None)
        b = 0.0
    resid = I - A @ np.array([ic, b, off])
    return {
        "files": files, "samples": int(len(V)),
        "coulomb_current_A": float(ic), "viscous_A_per_turn_s": float(b), "offset_A": float(off),
        "raw_slope_A_per_turn_s": slope_raw,
        "residual_rms_A": float(resid.std()),
        "speeds_turn_s": [float(np.abs(V).min()), float(np.abs(V).max())],
        # convert to the joint: torque x N, speed / N
        "friction_coulomb_joint_Nm": float(ic * kt * N),
        "friction_viscous_joint_Nms_rad": float(b * kt * N * N / (2 * np.pi)),
    }


def step_error(P, name, pos_gain, vel_gain, int_gain, window, **kw):
    """RMS difference (joint deg) between a logged step and the bench sim over `window` seconds."""
    delay = kw.pop("delay", 0.0)
    t_r, q_r, _ = load_step(name)
    t_s, q_s = simulate_bench_step(P, pos_gain, vel_gain, int_gain, T=window + 0.02, **kw)
    sel = (t_r >= 0) & (t_r <= window)
    # `delay` shifts the log's clock: the command reaches the drive a little before the
    # first sample is stamped, and each sample is read a little after its stamp.
    return float(np.sqrt(np.mean((np.interp(t_r[sel] - delay, t_s, q_s, left=0.0) - q_r[sel]) ** 2)))


def fit_inertia(P, friction):
    """Rotor inertia (and the log's timing offset) that best reproduce the pos_gain 180 step."""
    best = None
    grid = []
    t_r, q_r, _ = load_step("tune_pos_180.csv")
    sel = (t_r >= 0) & (t_r <= 0.04)
    for Jr in np.arange(0.6e-5, 4.01e-5, 0.05e-5):
        t_s, q_s = simulate_bench_step(P, 180.0, BENCH_VEL_GAIN, 0.0, T=0.06, rotor_inertia=Jr,
                                       friction_coulomb=friction["friction_coulomb_joint_Nm"],
                                       friction_viscous=friction["friction_viscous_joint_Nms_rad"])
        for delay in np.arange(-0.004, 0.00201, 0.00025):
            e = float(np.sqrt(np.mean((np.interp(t_r[sel] - delay, t_s, q_s, left=0.0) - q_r[sel]) ** 2)))
            grid.append((Jr, delay, e))
            if best is None or e < best[2]:
                best = (Jr, delay, e)
    # how sharp is the minimum: inertias whose best error is within 10 % of the optimum
    near = sorted({g[0] for g in grid if g[2] < 1.1 * best[2]})
    return {"rotor_inertia_kgm2": float(best[0]), "log_delay_s": float(best[1]), "rms_deg": float(best[2]),
            "inertia_range_within_10pct_kgm2": [float(near[0]), float(near[-1])]}


def main():
    P = load_params()
    os.makedirs(RESULTS, exist_ok=True)
    fr = fit_friction(P)
    print(f"friction, from {fr['samples']} steady-speed samples in {len(fr['files'])} logs "
          f"({fr['speeds_turn_s'][0]:.1f}-{fr['speeds_turn_s'][1]:.1f} motor turn/s):")
    print(f"  Coulomb {fr['coulomb_current_A']:.3f} A  ->  {fr['friction_coulomb_joint_Nm']:.4f} N.m at the joint")
    print(f"  viscous {fr['viscous_A_per_turn_s']:.4f} A per turn/s  ->  {fr['friction_viscous_joint_Nms_rad']:.5f} N.m.s/rad at the joint")
    print(f"  fit residual {fr['residual_rms_A']:.3f} A rms")
    inn = fit_inertia(P, fr)
    print(f"rotor inertia, from tune_pos_180.csv: {inn['rotor_inertia_kgm2']:.2e} kg.m2 "
          f"(within 10 % of best fit: {inn['inertia_range_within_10pct_kgm2'][0]:.1e} to {inn['inertia_range_within_10pct_kgm2'][1]:.1e}), "
          f"rms {inn['rms_deg']:.3f} deg, log timing offset {inn['log_delay_s'] * 1000:.1f} ms")

    prior = {k: P["actuator"][k]["prior"]["value"] for k in ("rotor_inertia", "friction_coulomb", "friction_viscous")}
    fitted = dict(rotor_inertia=inn["rotor_inertia_kgm2"], friction_coulomb=fr["friction_coulomb_joint_Nm"],
                  friction_viscous=fr["friction_viscous_joint_Nms_rad"])
    checks = {}
    for label, name, pg, window in [("fit log: pos_gain 180", "tune_pos_180.csv", 180.0, 0.04),
                                    ("held-out log: pos_gain 20", "tune_pos_20.csv", 20.0, 0.6),
                                    ("held-out log: pos_gain 65", "tune_pos_65.csv", 65.0, 0.3)]:
        e_prior = step_error(P, name, pg, BENCH_VEL_GAIN, 0.0, window, delay=inn["log_delay_s"], **prior)
        e_fit = step_error(P, name, pg, BENCH_VEL_GAIN, 0.0, window, delay=inn["log_delay_s"], **fitted)
        checks[label] = {"log": name, "window_s": window, "rms_deg_first_guess": e_prior, "rms_deg_fitted": e_fit}
        print(f"{label:28s} rms error over {window * 1000:.0f} ms: first guess {e_prior:.3f} deg, fitted {e_fit:.3f} deg (step is 7.33 deg)")

    out = {"friction": fr, "inertia": inn, "first_guess": prior, "fitted": fitted, "checks": checks,
           "note": "Bench actuator #1 (shoulder), gearbox attached, no arm load, Nov 29 2026 logs."}
    with open(os.path.join(RESULTS, "bench_fit.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote results/bench_fit.json")


if __name__ == "__main__":
    main()
