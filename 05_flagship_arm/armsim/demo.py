"""Shared by run_baseline.py and run_ppo.py: run a controller on test reaches and print what happened."""
import time

import numpy as np

from . import tasks
from .env import ReachEnv, run_episode, score


def run_demo(controller, n=10, view=False, mass=1.0, friction=1.0):
    env = ReachEnv()
    test = tasks.test_set(env.kin)[:n]
    dt = env.sim.ctrl_dt
    viewer = None
    record = None
    if view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.sim.model, env.sim.data)

        def record(e):
            viewer.sync()
            time.sleep(dt)          # real-time playback

    print(f"{controller.name}: {len(test)} held-out reaches, link mass x{mass:g}, friction x{friction:g}")
    print("  reach   start error   final error   fork tilt   time to get within 10 mm")
    finals, times, wins = [], [], 0
    for i, task in enumerate(test):
        if viewer is not None and not viewer.is_running():
            break
        dist, tilt = run_episode(env, controller, task, (mass, friction), record)
        s = score(dist, tilt, dt)
        finals.append(s["final_error"] * 1000)
        wins += s["success"]
        ttr = s["time_to_reach"]
        if ttr is not None:
            times.append(ttr)
        print(f"  {i + 1:>4d}   {dist[0] * 1000:8.0f} mm   {finals[-1]:8.1f} mm   {s['final_tilt_deg']:5.1f} deg   " + (f"{ttr:5.1f} s" if ttr is not None else "  never"))
    finals = np.array(finals)
    print(f"within 10 mm and level: {wins}/{len(finals)}    final error: mean {finals.mean():.1f} mm, worst {finals.max():.1f} mm"
          + (f"    median time to reach {np.median(times):.1f} s" if times else ""))
    if viewer is not None:
        viewer.close()
