"""
Run the IK + PD baseline on held-out reaches.

    python run_baseline.py              10 reaches, numbers only
    python run_baseline.py --view       same, in a 3D window you can watch
    python run_baseline.py -n 200       the whole test set
    python run_baseline.py --mass 1.3 --friction 2     a heavier, stickier arm

What it does: for each target it solves the arm's inverse kinematics once (which joint
angles put the fork tip there, fork level), sends those four angles, and lets the
firmware layer walk the joints there at 10 deg/s while the drive loops hold them.
"""
import argparse

from armsim.demo import run_demo
from armsim.env import IKController

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--mass", type=float, default=1.0)
    ap.add_argument("--friction", type=float, default=1.0)
    a = ap.parse_args()
    run_demo(IKController(), a.n, a.view, a.mass, a.friction)
