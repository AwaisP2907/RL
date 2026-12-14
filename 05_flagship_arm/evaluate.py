"""
The comparison: IK + PD baseline against the PPO policies.

    python evaluate.py

Every controller runs the same 200 held-out (start, target) reaches, first on the
nominal arm, then on arms with link mass and joint friction changed to values that
were never used in training (the list is tasks.CONDITIONS). For each reach it records
the final distance from fork tip to target, the fork's final tilt, whether the reach
counts as a success (within 10 mm and within 10 degrees of level), how much the tip is
still wobbling at the end, and how long it took to get within 10 mm and stay there.

Nothing here is tuned after the fact: the test set, the tolerances and the conditions
are fixed in armsim/tasks.py.

Writes results/results.json and results/summary.md (summary), results/episodes.csv (every
single reach) and results/traces.npz (distance against time, for the plots).
"""
import csv
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

from armsim import tasks
from armsim.params import ROOT, val

MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")


def controller_names():
    names = ["ik_pd", "ik_pd_offset"]
    for kind in ("ppo_nominal", "ppo_dr"):
        names += sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(MODELS, kind + "_s*.zip")))
    return names


def run_job(job):
    """One controller on one condition, all test reaches. Runs in its own process."""
    name, (cond, mass, fric) = job
    from armsim.env import IKController, IKOffsetController, PPOController, ReachEnv, run_episode
    env = ReachEnv()
    if name == "ik_pd":
        ctrl = IKController()
    elif name == "ik_pd_offset":
        ctrl = IKOffsetController()
    else:
        from stable_baselines3 import PPO
        import torch
        torch.set_num_threads(1)
        ctrl = PPOController(PPO.load(os.path.join(MODELS, name), device="cpu"), name)
    test = tasks.test_set(env.kin)
    runs = [run_episode(env, ctrl, task, (mass, fric)) for task in test]
    dist = np.array([r[0] for r in runs], dtype=np.float32)
    tilt = np.array([r[1] for r in runs], dtype=np.float32)
    return name, cond, dist, tilt


def holding_check(mass, fric):
    """How many test targets are beyond the motors at this mass and friction (level-fork pose):
    cannot be held still at all, and cannot be lifted into (holding torque + friction > limit)."""
    from armsim.env import ReachEnv
    import mujoco
    env = ReachEnv()
    s = env.sim
    s.set_dynamics(mass, 1.0)
    over, stuck, worst = 0, 0, 0.0
    friction = fric * (val(s.P, "actuator.friction_coulomb") + val(s.P, "actuator.output_friction"))
    for _, goal in tasks.test_set(env.kin):
        q, _ = env.kin.ik(goal)
        mujoco.mj_resetData(s.model, s.data)
        for i, j in enumerate(["yaw", "shoulder", "elbow", "wrist"]):
            s.data.qpos[s.qadr[j]] = q[i]
        mujoco.mj_forward(s.model, s.data)
        need = max(abs(s.data.qfrc_bias[s.vadr[j]] - s.data.qfrc_passive[s.vadr[j]]) for j in ("shoulder", "elbow"))
        worst = max(worst, need)
        over += need > s.D["tau_max"]
        stuck += need + friction > s.D["tau_max"]
    return int(over), int(stuck), float(worst), float(s.D["tau_max"])


def summarise(traces, tilts, dt):
    from armsim.env import score
    out = {}
    per = [score(tr, tl, dt) for tr, tl in zip(traces, tilts)]
    fe = np.array([p["final_error"] for p in per]) * 1000
    ttr = np.array([p["time_to_reach"] for p in per if p["success"] and p["time_to_reach"] is not None])
    out["success_rate"] = float(np.mean([p["success"] for p in per]))
    for tol in tasks.OTHER_TOLS:
        out[f"success_rate_{int(tol * 1000)}mm"] = float(np.mean([score(tr, tl, dt, tol)["success"] for tr, tl in zip(traces, tilts)]))
    out["final_error_mm"] = {"mean": float(fe.mean()), "median": float(np.median(fe)),
                             "p95": float(np.percentile(fe, 95)), "max": float(fe.max())}
    tilt = np.array([p["final_tilt_deg"] for p in per])
    wob = np.array([p["wobble"] for p in per]) * 1000
    out["final_tilt_deg"] = {"mean": float(tilt.mean()), "max": float(tilt.max())}
    out["still_wobbling"] = {"reaches_over_2mm": int(np.sum(wob > 2.0)), "worst_mm": float(wob.max())}
    out["time_to_reach_s"] = {"median": float(np.median(ttr)) if len(ttr) else None,
                              "mean": float(ttr.mean()) if len(ttr) else None, "n": int(len(ttr))}
    return out, per


def write_summary_md(results, path):
    """The same numbers as results.json, as tables a person can read."""
    R, G = results["controllers"], results["groups"]
    conds = [c for c, _, _ in tasks.CONDITIONS]

    def cell(name, c):
        if name in R:
            r = R[name][c]
            return f"{r['success_rate'] * 100:.0f} %, {r['final_error_mm']['median']:.1f} mm"
        if name not in G:
            return "not trained"
        g = G[name][c]
        sr, md = g["success_rate"], g["final_error_median_mm"]
        return (f"{sr['mean'] * 100:.0f} % ({sr['min'] * 100:.0f}-{sr['max'] * 100:.0f}), "
                f"{md['mean']:.1f} mm ({md['min']:.1f}-{md['max']:.1f})")

    cols = [("ik_pd", "IK + PD"), ("ik_pd_offset", "IK + PD + sag offset"),
            ("ppo_nominal", "PPO, nominal training"), ("ppo_dr", "PPO, randomised training")]
    lines = ["Success rate and median final error, 200 held-out reaches per cell.",
             "PPO cells: mean of the training seeds, with the lowest and highest seed in brackets.", "",
             "| Arm tested | Targets the motors cannot hold | " + " | ".join(label for _, label in cols) + " |",
             "| --- | --- | " + " | ".join("---" for _ in cols) + " |"]
    for c in conds:
        lines.append(f"| {c} | {results['conditions'][c]['targets_motors_cannot_hold']} of {tasks.N_TEST} | "
                     + " | ".join(cell(n, c) for n, _ in cols) + " |")
    lines += ["", "Each controller on its own (PPO seeds listed separately).", "",
              "| Controller | Arm tested | Success | within 5 mm | within 20 mm | Final error median / mean / worst (mm) | "
              "Fork tilt mean (deg) | Median time to reach (s) | Reaches still wobbling |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for n in R:
        for c in conds:
            r = R[n][c]
            fe, t = r["final_error_mm"], r["time_to_reach_s"]["median"]
            lines.append(f"| {n} | {c} | {r['success_rate'] * 100:.1f} % | {r['success_rate_5mm'] * 100:.1f} % | "
                         f"{r['success_rate_20mm'] * 100:.1f} % | {fe['median']:.1f} / {fe['mean']:.1f} / {fe['max']:.1f} | "
                         f"{r['final_tilt_deg']['mean']:.1f} | {'-' if t is None else f'{t:.1f}'} | "
                         f"{r['still_wobbling']['reaches_over_2mm']} |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    names = controller_names()
    jobs = [(n, c) for n in names for c in tasks.CONDITIONS]
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 4) - 2)
    print(f"{len(names)} controllers x {len(tasks.CONDITIONS)} conditions x {tasks.N_TEST} reaches, {workers} processes")
    with Pool(workers) as pool:
        done = []
        for i, r in enumerate(pool.imap_unordered(run_job, jobs)):
            done.append(r)
            print(f"  {i + 1}/{len(jobs)}  {r[0]:<18s} {r[1]}", flush=True)
    from armsim.env import ReachEnv
    dt = ReachEnv().sim.ctrl_dt

    os.makedirs(RESULTS, exist_ok=True)
    results = {
        "task": {
            "n_test": tasks.N_TEST, "test_seed": tasks.TEST_SEED, "success_tolerance_mm": tasks.SUCCESS_TOL * 1000,
            "level_tolerance_deg": tasks.LEVEL_TOL_DEG,
            "episode_seconds": tasks.EPISODE_SECONDS, "final_error": f"mean over the last {tasks.FINAL_WINDOW} s",
            "training_mass_range": tasks.TRAIN_MASS_RANGE, "training_friction_range": tasks.TRAIN_FRICTION_RANGE,
            "note": "success = within the tolerance AND fork within the level tolerance. time_to_reach is over successful reaches only. still_wobbling = tip distance changing by more than 2 mm during the last second.",
        },
        "conditions": {c: {"mass_scale": m, "friction_scale": f} for c, m, f in tasks.CONDITIONS},
        "controllers": {}, "groups": {},
    }
    for c, m, f in tasks.CONDITIONS:
        over, stuck, worst, lim = holding_check(m, f)
        results["conditions"][c]["targets_motors_cannot_hold"] = over
        results["conditions"][c]["targets_motors_cannot_lift_into"] = stuck
        results["conditions"][c]["worst_holding_torque_Nm"] = round(worst, 3)
        results["conditions"][c]["torque_limit_Nm"] = round(lim, 3)

    trace_store, rows = {}, []
    for name, cond, traces, tilts in done:
        summ, per = summarise(traces, tilts, dt)
        results["controllers"].setdefault(name, {})[cond] = summ
        trace_store[f"{name}|{cond}"] = traces
        trace_store[f"tilt|{name}|{cond}"] = tilts
        for i, p in enumerate(per):
            rows.append([name, cond, i, round(p["final_error"] * 1000, 3), round(p["final_tilt_deg"], 2), int(p["success"]),
                         round(p["wobble"] * 1000, 2), "" if p["time_to_reach"] is None else round(p["time_to_reach"], 2)])

    # average the PPO training seeds, and keep the spread between them
    for group in ("ppo_nominal", "ppo_dr"):
        seeds = [n for n in names if n.startswith(group + "_s")]
        if not seeds:
            continue
        results["groups"][group] = {"seeds": seeds}
        for c, _, _ in tasks.CONDITIONS:
            sr = [results["controllers"][s][c]["success_rate"] for s in seeds]
            fe = [results["controllers"][s][c]["final_error_mm"]["mean"] for s in seeds]
            md = [results["controllers"][s][c]["final_error_mm"]["median"] for s in seeds]
            tt = [results["controllers"][s][c]["time_to_reach_s"]["median"] for s in seeds]
            tt = [t for t in tt if t is not None]
            wb = [results["controllers"][s][c]["still_wobbling"]["reaches_over_2mm"] for s in seeds]
            tl = [results["controllers"][s][c]["final_tilt_deg"]["mean"] for s in seeds]
            results["groups"][group][c] = {
                "success_rate": {"mean": float(np.mean(sr)), "min": float(min(sr)), "max": float(max(sr))},
                "final_error_mean_mm": {"mean": float(np.mean(fe)), "min": float(min(fe)), "max": float(max(fe))},
                "final_error_median_mm": {"mean": float(np.mean(md)), "min": float(min(md)), "max": float(max(md))},
                "time_to_reach_median_s": {"mean": float(np.mean(tt)) if tt else None},
                "final_tilt_mean_deg": {"mean": float(np.mean(tl)), "max": float(max(tl))},
                "still_wobbling_reaches": {"mean": float(np.mean(wb)), "min": int(min(wb)), "max": int(max(wb))},
            }

    with open(os.path.join(RESULTS, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    with open(os.path.join(RESULTS, "episodes.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["controller", "condition", "reach", "final_error_mm", "final_tilt_deg", "success", "wobble_last_second_mm", "time_to_reach_s"])
        w.writerows(sorted(rows))
    np.savez_compressed(os.path.join(RESULTS, "traces.npz"), dt=dt, **trace_store)
    write_summary_md(results, os.path.join(RESULTS, "summary.md"))

    print("\nsuccess (%) / median final error (mm) / median time to reach (s) / reaches still wobbling")
    print(f"{'':<20s}" + "".join(f"{c:>30s}" for c, _, _ in tasks.CONDITIONS))
    for n in names:
        line = f"{n:<20s}"
        for c, _, _ in tasks.CONDITIONS:
            r = results["controllers"][n][c]
            t = r["time_to_reach_s"]["median"]
            line += f"{r['success_rate'] * 100:>10.1f} {r['final_error_mm']['median']:>6.1f} {('%.1f' % t) if t is not None else '  - ':>5s} {r['still_wobbling']['reaches_over_2mm']:>4d}  "
        print(line)
    print("wrote results/results.json, results/summary.md, results/episodes.csv, results/traces.npz")


if __name__ == "__main__":
    main()
