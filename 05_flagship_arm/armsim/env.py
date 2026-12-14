"""
The reaching task as a Gymnasium environment, plus the two controllers.

The task, for both: put the fork tip on the target point with the fork level.

Both controllers do the job through the same door: every 50 ms they hand the firmware
four joint targets [yaw, shoulder, elbow, wrist]. Everything after that (speed cap,
soft limits, drive loops, current limit, friction, backlash) is shared.

  IKController    solves the inverse kinematics once and sends that pose. The firmware
                  walks the joints there at the speed cap and the drives hold it. This
                  is what the real arm does today.
  PPOController   a small neural network. Each 50 ms it looks at the observation and
                  outputs, for each joint, how fast to move as a fraction of that
                  joint's speed cap (-1 .. +1). That is turned into a joint target a
                  little ahead of the current setpoint.

What the policy is allowed to see is only what the real arm could give it:
  the setpoints it has sent (4), the shoulder and elbow encoder angles (2), the
  target point (3), where the tip should be according to those angles (3), the
  difference between the two (3 + 3 at a finer scale), and the fork's tilt according
  to those angles (1).
It never sees the true tip position, the backlash, the friction or the link masses.
The true tip position and tilt are used only to score it (the reward) during training.
"""
import gymnasium as gym
import numpy as np

from . import tasks
from .sim import ArmSim


class ReachEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, randomize=False, seed=None):
        self.sim = ArmSim()
        self.kin = self.sim.kin
        self.randomize = randomize
        self.rng = np.random.default_rng(seed)
        self.max_steps = int(round(tasks.EPISODE_SECONDS / self.sim.ctrl_dt))
        self.action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (19,), np.float32)
        lim = self.sim.lim[:4]
        self._mid = lim.mean(axis=1)
        self._half = (lim[:, 1] - lim[:, 0]) / 2
        self.goal = np.zeros(3)
        self.t = 0

    # ---------------------------------------------------------------- observation
    def _obs(self):
        s = self.sim
        sensed = s.sensed_q()                                # yaw*, shoulder, elbow, wrist*  (* = setpoint)
        est_tip = self.kin.fk(sensed)                        # where the controller thinks the tip is
        err = self.goal - est_tip
        return np.concatenate([
            (s.cmd[:4] - self._mid) / self._half,            # setpoints, each scaled to -1..1
            (sensed[1:3] - self._mid[1:3]) / self._half[1:3],  # encoder angles
            self.goal * 2.0,
            est_tip * 2.0,
            err * 5.0,                                       # coarse: metres x 5
            np.tanh(err * 50.0),                             # fine: saturates beyond ~4 cm
            [sensed[1] + sensed[2] + sensed[3]],             # fork tilt it believes it has (rad)
        ]).astype(np.float32)

    def distance(self):
        """True distance from fork tip to target (m). For scoring only."""
        return float(np.linalg.norm(self.sim.tip() - self.goal))

    def fork_tilt(self):
        """True tilt of the fork from level (rad, + = tip up). For scoring only."""
        q = self.sim.true_q()
        return float(q[1] + q[2] + q[3])

    # --------------------------------------------------------------------- reset
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        if "dynamics" in options:
            mass, fric = options["dynamics"]
        elif self.randomize:
            mass = self.rng.uniform(*tasks.TRAIN_MASS_RANGE)
            fric = self.rng.uniform(*tasks.TRAIN_FRICTION_RANGE)
        else:
            mass, fric = 1.0, 1.0
        self.sim.set_dynamics(mass, fric)
        q0, goal = options.get("task") or tasks.sample_task(self.rng, self.kin)
        self.goal = np.asarray(goal, dtype=float)
        self.sim.reset(q0)
        self.sim.set_target_marker(self.goal)
        self.t = 0
        return self._obs(), {"distance": self.distance()}

    def set_goal(self, goal):
        """Give the arm a new target without moving it back to a start pose (used for videos)."""
        self.goal = np.asarray(goal, dtype=float)
        self.sim.set_target_marker(self.goal)
        self.t = 0
        return self._obs()

    # ---------------------------------------------------------------------- step
    def action_to_targets(self, action):
        """Policy output (-1..1 per joint) -> joint targets a little ahead of the setpoints."""
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        return self.sim.cmd[:4] + a * self.sim.speed[:4] * self.sim.ctrl_dt

    def step_targets(self, q_targets):
        """Send four joint targets, run 50 ms, report. Used by both controllers."""
        self.sim.set_targets(q_targets)
        self.sim.step()
        self.t += 1
        d = self.distance()
        return self._obs(), d, self.t >= self.max_steps

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        obs, d, timeout = self.step_targets(self.action_to_targets(a))
        # Reward: closer is better; a bonus that only switches on within about 2 cm;
        # a cost for tilting the fork; and a small cost on speed so it learns to stop
        # instead of jittering.
        reward = -5.0 * d + np.exp(-(d / 0.02) ** 2) - 1.0 * abs(self.fork_tilt()) - 0.01 * float(a @ a)
        return obs, float(reward), False, timeout, {"distance": d}


# ------------------------------------------------------------------ controllers
class IKController:
    """The baseline: closed-form IK once, then let the firmware and the drives do the rest."""
    name = "IK + PD"

    def reset(self, env):
        self.q, self.ok = env.kin.ik(env.goal)

    def targets(self, env, obs):
        return self.q


class IKOffsetController(IKController):
    """The baseline plus one hand calibration: gravity makes each gearbox rest at the low
    side of its backlash, so ask the shoulder and elbow each for half of its own backlash more.

    This is what an engineer would do after measuring the sag once. It assumes gravity
    always wins against the spring, which is true for the nominal arm.
    """
    name = "IK + PD + sag offset"

    def reset(self, env):
        super().reset(env)
        B = env.sim.P["actuator"]["backlash"]
        half = [np.radians(B[j]["value"]) / 2 for j in ("shoulder", "elbow")]
        self.q = self.q + np.array([0.0, half[0], half[1], 0.0])


class PPOController:
    """A trained policy. deterministic=True: it uses its best guess, no exploration noise."""

    def __init__(self, model, name="PPO"):
        self.model, self.name = model, name

    def reset(self, env):
        pass

    def targets(self, env, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return env.action_to_targets(action)


def run_episode(env, controller, task, dynamics=(1.0, 1.0), record=None):
    """Run one reach. Returns, for every 50 ms step, the true tip-to-target distance (m)
    and the true fork tilt (rad).

    record, if given, is called as record(env) after every step (used to make videos).
    """
    obs, info = env.reset(options={"task": task, "dynamics": dynamics})
    controller.reset(env)
    dist, tilt = [info["distance"]], [env.fork_tilt()]
    if record:
        record(env)
    done = False
    while not done:
        obs, d, done = env.step_targets(controller.targets(env, obs))
        dist.append(d)
        tilt.append(env.fork_tilt())
        if record:
            record(env)
    return np.array(dist), np.array(tilt)


def score(dist, tilt, dt, tol=tasks.SUCCESS_TOL):
    """Final error, tilt, success, wobble and time to reach for one episode."""
    n_final = max(1, int(round(tasks.FINAL_WINDOW / dt)))
    final = float(dist[-n_final:].mean())
    final_tilt = float(np.degrees(np.abs(tilt[-n_final:]).mean()))
    n_wob = int(round(1.0 / dt))
    out = {
        "final_error": final,
        "final_tilt_deg": final_tilt,
        "success": bool(final <= tol and final_tilt <= tasks.LEVEL_TOL_DEG),
        # how much the tip is still moving in the last second (0 = holding still)
        "wobble": float(dist[-n_wob:].max() - dist[-n_wob:].min()),
    }
    # time to reach = the moment the error drops inside the tolerance and stays there
    outside = np.nonzero(dist > tol)[0]
    if len(outside) == 0:
        out["time_to_reach"] = 0.0
    elif outside[-1] == len(dist) - 1:
        out["time_to_reach"] = None
    else:
        out["time_to_reach"] = float((outside[-1] + 1) * dt)
    return out
