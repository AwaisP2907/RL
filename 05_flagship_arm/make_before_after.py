"""
Before / after table: what the Dec 14 measurements on the built arm changed.

    python make_before_after.py      ->  results/before_after.md

"Before" is the first version of the model (results/v1_cad_estimates/): link masses from
CAD, a 30 g fork guess, the catalogue spring, one friction value from the bare actuator
and 0.6 deg of play in both gearboxes. "After" is the model in params/arm_params.yaml now.
Same 200 held-out reaches, same success rule, same seven test arms, all six PPO policies
retrained from scratch on the updated model.
"""
import json
import os

from armsim import tasks
from armsim.params import ROOT

R = os.path.join(ROOT, "results")


def load(*parts):
    with open(os.path.join(R, *parts)) as fh:
        return json.load(fh)


def cell(res, name, cond):
    if name in res["controllers"]:
        r = res["controllers"][name][cond]
        return f"{r['success_rate'] * 100:.0f} %, {r['final_error_mm']['median']:.1f} mm"
    g = res["groups"][name][cond]
    return f"{g['success_rate']['mean'] * 100:.0f} %, {g['final_error_median_mm']['mean']:.1f} mm"


def wobble(res, name, cond):
    if name in res["controllers"]:
        return f"{res['controllers'][name][cond]['still_wobbling']['reaches_over_2mm']}"
    return f"{res['groups'][name][cond]['still_wobbling_reaches']['mean']:.0f}"


def main():
    before, after = load("v1_cad_estimates", "results.json"), load("results.json")
    cols = [("ik_pd", "IK + PD"), ("ik_pd_offset", "IK + PD + sag offset"),
            ("ppo_nominal", "PPO, nominal training"), ("ppo_dr", "PPO, randomised training")]
    L = ["Success rate and median final error over 200 held-out reaches, before -> after the Dec 14 measurements.",
         "PPO cells are the mean of three training seeds. All of it is simulation.", "",
         "| Arm tested | " + " | ".join(label for _, label in cols) + " |",
         "| --- | " + " | ".join("---" for _ in cols) + " |"]
    for c, _, _ in tasks.CONDITIONS:
        L.append(f"| {c} | " + " | ".join(f"{cell(before, n, c)} -> {cell(after, n, c)}" for n, _ in cols) + " |")
    L += ["", "Reaches (of 200) still wobbling by more than 2 mm in the last second, before -> after.", "",
          "| Arm tested | " + " | ".join(label for _, label in cols) + " |",
          "| --- | " + " | ".join("---" for _ in cols) + " |"]
    for c, _, _ in tasks.CONDITIONS:
        L.append(f"| {c} | " + " | ".join(f"{wobble(before, n, c)} -> {wobble(after, n, c)}" for n, _ in cols) + " |")
    L += ["", "How hard the motors work on the 200 test targets (level-fork pose), before -> after.", "",
          "| Arm tested | Targets the motors cannot hold | Targets they cannot lift into against friction | Worst holding torque, % of the limit |",
          "| --- | --- | --- | --- |"]
    for c, _, _ in tasks.CONDITIONS:
        b, a = before["conditions"][c], after["conditions"][c]
        pct = lambda x: f"{x['worst_holding_torque_Nm'] / x['torque_limit_Nm'] * 100:.0f} %"
        L.append(f"| {c} | {b['targets_motors_cannot_hold']} -> {a['targets_motors_cannot_hold']} | "
                 f"{b['targets_motors_cannot_lift_into']} -> {a['targets_motors_cannot_lift_into']} | {pct(b)} -> {pct(a)} |")
    path = os.path.join(R, "before_after.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print("\nwrote", path)


if __name__ == "__main__":
    main()
