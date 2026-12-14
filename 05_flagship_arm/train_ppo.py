"""
Train a PPO reaching policy.

    python train_ppo.py                 nominal physics only          -> models/ppo_nominal_s0.zip
    python train_ppo.py --dr            mass and friction randomised  -> models/ppo_dr_s0.zip
    python train_ppo.py --dr --seed 1   same again from a different random start

PPO (Proximal Policy Optimisation) learns by trial and error. Several copies of the
simulated arm run at once. Each tries reaches with a bit of random wobble added to its
actions, gets a score for every 50 ms (the reward in armsim/env.py), and after each
batch the network is nudged toward the actions that scored better than expected.
"Proximal" means each nudge is kept small so one bad batch cannot wreck the policy.

With --dr ("domain randomisation") every episode gets a different link mass (0.8-1.2x)
and joint friction (0.5-1.5x), so the policy cannot rely on one exact arm.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from armsim.env import ReachEnv
from armsim.params import ROOT


def make_env(randomize, seed):
    def _make():
        return ReachEnv(randomize=randomize, seed=seed)
    return _make


class CurveLogger(BaseCallback):
    """Every update, note how far from the target the training episodes ended."""

    def __init__(self, path):
        super().__init__()
        self.path, self.final, self.rows = path, [], []

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.final.append(info["distance"])
        return True

    def _on_rollout_end(self):
        if self.final:
            f = np.array(self.final) * 1000
            self.rows.append((self.num_timesteps, len(f), f.mean(), np.median(f), (f <= 10).mean()))
            self.final = []
            with open(self.path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["timesteps", "episodes", "mean_final_mm", "median_final_mm", "within_10mm"])
                w.writerows(self.rows)
            s = self.rows[-1]
            print(f"{s[0]:>9d} steps   final error mean {s[2]:6.1f} mm  median {s[3]:6.1f} mm   within 10 mm {s[4]*100:5.1f} %", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dr", action="store_true", help="randomise mass and friction every episode")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_500_000)
    ap.add_argument("--envs", type=int, default=2)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    name = args.name or f"ppo_{'dr' if args.dr else 'nominal'}_s{args.seed}"
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results", "training"), exist_ok=True)

    torch.set_num_threads(2)      # the network is tiny; more threads only get in the simulators' way
    env = VecMonitor(SubprocVecEnv([make_env(args.dr, 1000 * (args.seed + 1) + i) for i in range(args.envs)]))
    n_steps = max(280, 2240 // args.envs)           # about 2,240 steps (8 reaches) of experience per update
    total_updates = args.steps // (n_steps * args.envs)
    model = PPO(
        "MlpPolicy", env, seed=args.seed, device="cpu", verbose=0,
        n_steps=n_steps, batch_size=280, n_epochs=10,
        learning_rate=lambda left: 3e-4 * max(left, 0.1),      # start at 3e-4, ease down to 3e-5
        gamma=0.995, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
        policy_kwargs=dict(net_arch=[128, 128], log_std_init=-0.7),
    )
    print(f"training {name}: {args.steps:,} steps, {args.envs} arms in parallel, about {total_updates} updates", flush=True)
    t0 = time.time()
    model.learn(args.steps, callback=CurveLogger(os.path.join(ROOT, "results", "training", name + ".csv")))
    model.save(os.path.join(ROOT, "models", name))
    print(f"saved models/{name}.zip after {(time.time() - t0) / 60:.1f} min", flush=True)
    env.close()


if __name__ == "__main__":
    main()
