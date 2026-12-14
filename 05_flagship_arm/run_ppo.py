"""
Run a trained PPO policy on the same held-out reaches as run_baseline.py.

    python run_ppo.py                              the domain-randomised policy, 10 reaches
    python run_ppo.py --view                       same, in a 3D window
    python run_ppo.py --model ppo_nominal_s0       the policy trained on nominal physics only
    python run_ppo.py --mass 1.3 --friction 2      a heavier, stickier arm

The policy is a small neural network (two layers of 128 units). Every 50 ms it reads
the 18 numbers described in armsim/env.py and outputs a speed for each of the four
joints, as a fraction of that joint's speed cap.
"""
import argparse
import os

from stable_baselines3 import PPO

from armsim.demo import run_demo
from armsim.env import PPOController
from armsim.params import ROOT

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ppo_dr_s0")
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--mass", type=float, default=1.0)
    ap.add_argument("--friction", type=float, default=1.0)
    a = ap.parse_args()
    model = PPO.load(os.path.join(ROOT, "models", a.model), device="cpu")
    run_demo(PPOController(model, f"PPO ({a.model})"), a.n, a.view, a.mass, a.friction)
