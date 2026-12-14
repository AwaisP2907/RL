"""
The reaching task: where the fork starts, where it has to go, and what counts as success.

Everything that defines the comparison lives here, in one place, and was fixed before
any PPO policy was scored:

  * A target is a point for the fork tip, drawn evenly from a box in front of the arm
    and kept only if the real arm's inverse kinematics (level fork) can reach it. So
    every target is one the baseline is able to solve.
  * The arm starts at another such point, so an episode is "move the fork from one
    reachable point to another".
  * The test set is 200 (start, target) pairs drawn from a random seed that training
    never uses. Both controllers are scored on exactly these 200.
  * Success = the fork tip ends within 10 mm of the target with the fork within 10
    degrees of level (5 mm and 20 mm are also reported, so the choice of threshold
    cannot hide anything).
"""
import numpy as np

# Box the targets are drawn from (metres). x forward, y left, z up from the shoulder datum.
WORKSPACE = {"x": (0.20, 0.70), "y": (-0.40, 0.50), "z": (-0.04, 0.50)}

EPISODE_SECONDS = 14.0      # long enough for the slowest move at the 10 deg/s speed cap
SUCCESS_TOL = 0.010         # m
LEVEL_TOL_DEG = 10.0        # the fork must also end within this of level
OTHER_TOLS = (0.005, 0.020)
FINAL_WINDOW = 0.5          # s. "Final error" = average over the last half second.
MIN_MOVE = 0.05             # m. Start and target at least this far apart.

TEST_SEED = 20270101        # reserved: never used for training
N_TEST = 200

# Domain randomisation: what the "randomised" PPO policy sees during training.
# The mass range stops at +5 % because the simulated arm has almost no torque to
# spare: at +10 % the shoulder motor can no longer hold 60 of the 200 test targets.
TRAIN_MASS_RANGE = (0.75, 1.05)
TRAIN_FRICTION_RANGE = (0.5, 1.5)

# Changed-physics conditions for the robustness test. Every value that is not 1.0
# lies OUTSIDE the training ranges above, so it is new to both PPO policies.
CONDITIONS = [
    ("nominal",                      1.00, 1.00),
    ("mass -40 %",                   0.60, 1.00),
    ("mass +15 %",                   1.15, 1.00),
    ("friction x0.25",               1.00, 0.25),
    ("friction x2",                  1.00, 2.00),
    ("mass -40 %, friction x0.25",   0.60, 0.25),
    ("mass +15 %, friction x2",      1.15, 2.00),
]


def sample_point(rng, kin):
    """A random fork-tip point the level-fork IK can reach. Returns (xyz, joint angles)."""
    while True:
        p = np.array([rng.uniform(*WORKSPACE[a]) for a in "xyz"])
        q, ok = kin.ik(p)
        if ok:
            return p, q


def sample_task(rng, kin):
    """One episode: (start joint angles, target point)."""
    while True:
        p0, q0 = sample_point(rng, kin)
        p1, _ = sample_point(rng, kin)
        if np.linalg.norm(p1 - p0) >= MIN_MOVE:
            return q0, p1


def test_set(kin, n=N_TEST, seed=TEST_SEED):
    rng = np.random.default_rng(seed)
    return [sample_task(rng, kin) for _ in range(n)]
