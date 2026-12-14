"""
How much shoulder motor current does the model say it takes to hold the arm still,
and how does that compare with the two values measured on the real arm?

    python check_holding_current.py

Measured (HANDOFF.md): about 2.8 A at a shoulder angle of 20 deg, rising to the 8 A
limit near 75 deg. The elbow and wrist angles during that measurement were not
recorded, so the model is shown for a range of elbow angles.

Writes results/holding_current.json.
"""
import json
import os

import mujoco
import numpy as np

from armsim.params import ROOT
from armsim.sim import ArmSim

SHOULDER = (5, 20, 40, 60, 75)
ELBOW = (-95, -60, -30, 0)
MEASURED = {20: 2.8, 75: 8.0}


def main():
    s = ArmSim()
    m, d = s.model, s.data
    ax = s.axes["shoulder"]
    amps_per_nm = 1.0 / (ax.kt * ax.N * ax.eff)
    v = s.vadr["shoulder"]
    out = {"measured_A": MEASURED, "current_limit_A": ax.current_limit, "model_A": {}}
    print("shoulder holding current from the model (A). Fork in line with the forearm.")
    print("elbow angle | " + " | ".join(f"shoulder {a:>2d} deg" for a in SHOULDER))
    for el in ELBOW:
        row = []
        for sh in SHOULDER:
            mujoco.mj_resetData(m, d)
            d.qpos[s.qadr["shoulder"]] = np.radians(sh)
            d.qpos[s.qadr["elbow"]] = np.radians(el)
            mujoco.mj_forward(m, d)
            gravity, spring = d.qfrc_bias[v], d.qfrc_passive[v]
            row.append((gravity - spring) * amps_per_nm)
            out["model_A"][f"elbow {el}, shoulder {sh}"] = {
                "current_A": round(row[-1], 2), "gravity_Nm": round(float(gravity), 3), "spring_Nm": round(float(spring), 3)}
        print(f"   {el:>4d} deg  | " + " | ".join(f"{a:>12.1f} A " for a in row))
    print("measured    | " + " | ".join(f"{MEASURED[a]:>12.1f} A " if a in MEASURED else " " * 15 for a in SHOULDER))
    print(f"current limit {ax.current_limit:g} A")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "holding_current.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote results/holding_current.json")


if __name__ == "__main__":
    main()
