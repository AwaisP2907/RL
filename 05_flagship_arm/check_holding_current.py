"""
Does the model need the same motor current as the real arm to hold itself up and to move?

    python check_holding_current.py

It repeats, inside the simulation, the two slow sweeps that were run on the built arm on
Dec 14 (bench_logs/friction_sh_*.csv and friction_el_*.csv): one joint driven up and back
down through the same angles at 3 and 8 deg/s with the other joint parked, wrist folded,
fork on. The simulated currents are then processed exactly like the real ones:

    friction         = (current going up - current coming down) / 2
    gravity + spring = (current going up + current coming down) / 2      ("holding current")

and printed next to the real numbers, angle by angle.

It also prints the holding current over the whole range the reaching task uses, where
nothing has been measured yet.

Writes results/holding_current.json.
"""
import json
import os

import mujoco
import numpy as np
import pandas as pd

from armsim.params import ROOT
from armsim.sim import ArmSim
from armsim.params import load_params, val
from fit_arm_logs import (ELBOW_OFFSET, EL_SWEEP_SHOULDER, SH_SWEEP_ELBOW_READ, TOOL_DEG, WRIST_DEG, GravityModel,
                          sweep_table)

SH_EDGES = np.arange(10.5, 35.6, 3.0)
EL_EDGES = np.arange(-84.0, -45.9, 4.0)


def replay(sim, joint, lo, hi, parked, speeds=(3.0, 8.0)):
    """Run the sweep in the simulator and return it in the same shape as the real log.
    Angles are TRUE joint angles here."""
    idx = {"shoulder": 1, "elbow": 2}[joint]
    rows = []
    for speed in speeds:
        q = [0.0, 0.0, 0.0, np.radians(WRIST_DEG), np.radians(TOOL_DEG)]
        q[idx] = np.radians(lo)
        q[3 - idx] = np.radians(parked)
        sim.reset(q, settle=1.0)
        old = sim.speed[idx]
        sim.speed[idx] = np.radians(speed)
        for phase, goal in (("up", hi), ("down", lo)):
            tgt = sim.target.copy()
            tgt[idx] = np.radians(goal)
            sim.set_targets(tgt)
            for _ in range(int((hi - lo) / speed / sim.ctrl_dt) + 10):
                sim.step()
                rows.append({"speed_dps": speed, "phase": phase,
                             "meas_deg": np.degrees(sim.sensed_q()[idx]), "iq_A": sim.iq_mean[joint]})
        sim.speed[idx] = old
    return pd.DataFrame(rows)


def bin_like_the_log(df, edges, reading_offset=0.0):
    df = df.copy()
    df["meas_deg"] = df.meas_deg - reading_offset      # true angle -> what the real encoder showed
    rows = []
    for speed in sorted(df.speed_dps.unique()):
        up = df[(df.speed_dps == speed) & (df.phase == "up")]
        dn = df[(df.speed_dps == speed) & (df.phase == "down")]
        for a, b in zip(edges[:-1], edges[1:]):
            u = up[(up.meas_deg >= a) & (up.meas_deg < b)].iq_A
            d = dn[(dn.meas_deg >= a) & (dn.meas_deg < b)].iq_A
            rows.append({"speed": speed, "bin": (a + b) / 2, "friction": (u.mean() - d.mean()) / 2, "hold": (u.mean() + d.mean()) / 2})
    return pd.DataFrame(rows)


def before_model(joint, angles):
    """Holding current of the FIRST model (CAD masses, the fork's guessed mass, the plain
    catalogue spring) at the same poses, for the before/after comparison."""
    P = load_params()
    G = GravityModel(P)
    fork = [p for p in P["masses"]["tool"] if p["name"] == "fork"][0]
    p = [1.0, 1.0, fork.get("prior_mass", fork["mass"]), val(P, "spring.rate"), val(P, "spring.free_length"), val(P, "spring.initial_tension")]
    if joint == "shoulder":
        return [G.currents(G.terms(a, SH_SWEEP_ELBOW_READ + ELBOW_OFFSET), p, G.amp_to_nm)[0] for a in angles]
    return [G.currents(G.terms(EL_SWEEP_SHOULDER, a + ELBOW_OFFSET), p, G.amp_to_nm)[1] for a in angles]


def compare(name, joint, real, sim_t):
    r = real.groupby("bin")[["friction", "hold"]].mean()
    s = sim_t.groupby("bin")[["friction", "hold"]].mean()
    before = dict(zip(r.index, before_model(joint, r.index)))
    print(f"\n{name}   (3 and 8 deg/s averaged; currents in A)")
    print("  angle | holding: real   sim before   sim now   miss now | friction: real   sim now   miss")
    out = []
    for b in r.index:
        print(f"  {b:5.0f} | {r.hold[b]:13.2f} {before[b]:12.2f} {s.hold[b]:9.2f} {s.hold[b] - r.hold[b]:+10.2f} |"
              f" {r.friction[b]:14.2f} {s.friction[b]:9.2f} {s.friction[b] - r.friction[b]:+6.2f}")
        out.append({"angle_deg": float(b), "hold_real_A": round(float(r.hold[b]), 2), "hold_sim_before_A": round(float(before[b]), 2),
                    "hold_sim_A": round(float(s.hold[b]), 2),
                    "friction_real_A": round(float(r.friction[b]), 2), "friction_sim_A": round(float(s.friction[b]), 2)})
    eh, ef = s.hold - r.hold, s.friction - r.friction
    eb = pd.Series(before) - r.hold
    summary = {"hold_rms_before_A": round(float(np.sqrt((eb ** 2).mean())), 2), "hold_worst_before_A": round(float(eb.abs().max()), 2),
               "hold_rms_A": round(float(np.sqrt((eh ** 2).mean())), 2), "hold_worst_A": round(float(eh.abs().max()), 2),
               "hold_worst_at_deg": float(eh.abs().idxmax()),
               "friction_rms_A": round(float(np.sqrt((ef ** 2).mean())), 2), "friction_worst_A": round(float(ef.abs().max()), 2)}
    print(f"  holding current: rms miss {summary['hold_rms_A']:.2f} A (before: {summary['hold_rms_before_A']:.2f} A), worst {summary['hold_worst_A']:.2f} A at {summary['hold_worst_at_deg']:.0f} deg"
          f"      friction: rms miss {summary['friction_rms_A']:.2f} A, worst {summary['friction_worst_A']:.2f} A")
    return {"by_angle": out, "summary": summary}


def workspace_table(sim):
    """Holding current with the fork level, as in the reaching task (static, from the model)."""
    m, d = sim.model, sim.data
    amps = {j: 1.0 / (sim.axes[j].kt * sim.axes[j].N * sim.axes[j].eff) for j in ("shoulder", "elbow")}
    shoulders, elbows = (5, 20, 35, 50, 60, 70), (-95, -60, -30, 0)
    out = {}
    print("\nWhole working range, fork held level (model only: nothing measured above 33 deg yet)")
    print("shoulder holding current (A)")
    print("  elbow  | " + " | ".join(f"shoulder {a:>2d}" for a in shoulders))
    worst = 0.0
    for el in elbows:
        row = []
        for sh in shoulders:
            mujoco.mj_resetData(m, d)
            wrist = float(np.clip(-(sh + el), -60, 95))
            for j, a in zip(("shoulder", "elbow", "wrist"), (sh, el, wrist)):
                d.qpos[sim.qadr[j]] = np.radians(a)
            mujoco.mj_forward(m, d)
            cur = {j: sim.holding_torque(j) * amps[j] for j in ("shoulder", "elbow")}
            row.append(cur["shoulder"])
            worst = max(worst, abs(cur["shoulder"]), abs(cur["elbow"]))
            out[f"shoulder {sh}, elbow {el}"] = {"shoulder_A": round(cur["shoulder"], 2), "elbow_A": round(cur["elbow"], 2)}
        print(f"  {el:>4d}   | " + " | ".join(f"{a:>9.1f}  " for a in row))
    print(f"largest holding current on this grid: {worst:.1f} A of the {sim.axes['shoulder'].current_limit:g} A limit")
    return out, worst


def main():
    sim = ArmSim(rebuild=True)
    real_sh = sweep_table("friction_sh", +1, SH_EDGES)
    real_el = sweep_table("friction_el", -1, EL_EDGES)
    # true elbow angle = reading + ELBOW_OFFSET (see fit_arm_logs.py)
    sim_sh = bin_like_the_log(replay(sim, "shoulder", 10.0, 35.0, SH_SWEEP_ELBOW_READ + ELBOW_OFFSET), SH_EDGES)
    sim_el = bin_like_the_log(replay(sim, "elbow", -85.0 + ELBOW_OFFSET, -45.0 + ELBOW_OFFSET, EL_SWEEP_SHOULDER),
                              EL_EDGES, reading_offset=ELBOW_OFFSET)
    out = {"note": "Simulated sweeps processed like the real Dec 14 logs. Elbow readings taken as %.1f deg high." % -ELBOW_OFFSET}
    out["shoulder_sweep"] = compare("SHOULDER sweep, elbow folded", "shoulder", real_sh, sim_sh)
    out["elbow_sweep"] = compare("ELBOW sweep, shoulder at 10 deg", "elbow", real_el, sim_el)
    out["workspace_model_only"], out["workspace_largest_A"] = workspace_table(sim)
    out["earlier_notes"] = ("HANDOFF.md recorded about 2.8 A at a shoulder angle of 20 deg and the 8 A limit near 75 deg. "
                            "Both were taken before the shoulder encoder was re-aligned on Dec 14 and without the elbow pose written down. "
                            "The Dec 14 sweep gives 2.5 A at 20 deg with the elbow folded.")
    print("\n" + out["earlier_notes"])
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "holding_current.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote results/holding_current.json")


if __name__ == "__main__":
    main()
