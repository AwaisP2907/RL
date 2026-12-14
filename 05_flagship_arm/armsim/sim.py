"""
ArmSim: the MuJoCo arm plus everything between a joint command and a motor torque.

It copies the real arm's three layers:

  controller (laptop)   IK or the PPO policy. Sees the arm and sends joint targets
                        every 50 ms (20 Hz, the rate the ESP32 reads feedback).
  firmware (ESP32)      Clamps targets to the soft limits and walks each setpoint
                        toward its target at the speed cap, every 10 ms (100 Hz).
  drives / servos       Shoulder and elbow: the ODrive loops in drive.py, every
                        physics step (1 kHz here, 8 kHz on the real board).
                        Yaw, wrist, tool: hobby servos, a position loop inside the servo.

Both controllers go through exactly this code, so they have the same torque limits,
the same speed limits and the same information.
"""
import os

import mujoco
import numpy as np

from .build_model import ARM_XML, write_models
from .drive import OdriveAxis, slew
from .kinematics import Kinematics
from .params import JOINTS, derived, load_params, val

SCALED_BODIES = ["upper_arm", "forearm", "wrist_link", "tool"]   # what "mass x 1.1" scales


class ArmSim:
    def __init__(self, params=None, rebuild=False):
        self.P = params or load_params()
        if rebuild or not os.path.exists(ARM_XML):
            write_models()
        self.model = mujoco.MjModel.from_xml_path(ARM_XML)
        self.data = mujoco.MjData(self.model)
        self.D = derived(self.P)
        self.kin = Kinematics(self.P)
        m = self.model

        self.dt = m.opt.timestep
        self.fw_dt = 1.0 / val(self.P, "limits.setpoint_rate")       # 10 ms
        self.ctrl_dt = 1.0 / val(self.P, "limits.feedback_rate")     # 50 ms
        self.n_phys = int(round(self.fw_dt / self.dt))
        self.n_fw = int(round(self.ctrl_dt / self.fw_dt))

        self.qadr = {j: m.joint(j).qposadr[0] for j in JOINTS}
        self.vadr = {j: m.joint(j).dofadr[0] for j in JOINTS}
        self.bl_qadr = {j: m.joint(j + "_backlash").qposadr[0] for j in ("shoulder", "elbow")}
        self.aid = {j: m.actuator(j).id for j in JOINTS}
        self.tip_id = m.site("tip").id
        self.mocap_id = m.body("target").mocapid[0]

        self.lim = np.array([self.D["limits_rad"][j] for j in JOINTS])
        self.speed = np.array([self.D["speed_rad"][j] for j in JOINTS])
        A = self.P["actuator"]
        self.axes = {
            j: OdriveAxis(
                gear_ratio=val(self.P, "actuator.gear_ratio"),
                torque_constant=val(self.P, "actuator.torque_constant"),
                pos_gain=val(self.P, "actuator.pos_gain"),
                vel_gain=A["vel_gain"][j],
                vel_integrator_gain=val(self.P, "actuator.vel_integrator_gain"),
                current_limit=val(self.P, "actuator.current_limit"),
                vel_limit=val(self.P, "actuator.vel_limit"),
                current_loop_bandwidth=val(self.P, "actuator.current_loop_bandwidth"),
                dt=self.dt,
                efficiency=val(self.P, "actuator.gear_efficiency"),
            )
            for j in ("shoulder", "elbow")
        }
        # friction of the two drive joints grows with the load they hold (measured Dec 14):
        # friction = base + coefficient x |holding torque|, held flat outside the measured loads
        F = self.P["actuator"]["friction_on_arm"]
        self.fric = {j: (F[j]["base"]["value"], F[j]["load_coefficient"]["value"], *F[j]["load_range"]["value"])
                     for j in ("shoulder", "elbow")}
        self._iq_sum = np.zeros(2)
        self.iq_mean = {"shoulder": 0.0, "elbow": 0.0}
        self.target = np.zeros(5)     # where the controller wants each joint (rad)
        self.cmd = np.zeros(5)        # the firmware's slewed setpoint (rad)

        # untouched copies, so mass and friction can be scaled and put back
        self._body_ids = [m.body(b).id for b in SCALED_BODIES]
        self._mass0 = m.body_mass.copy()
        self._inertia0 = m.body_inertia.copy()
        self._fric0 = m.dof_frictionloss.copy()
        self._damp0 = m.dof_damping.copy()
        self.mass_scale = 1.0
        self.friction_scale = 1.0

    # ------------------------------------------------------------ what-if physics
    def set_dynamics(self, mass_scale=1.0, friction_scale=1.0):
        """Make every moving link heavier/lighter and every joint stickier/freer."""
        m = self.model
        m.body_mass[:] = self._mass0
        m.body_inertia[:] = self._inertia0
        for b in self._body_ids:
            m.body_mass[b] = self._mass0[b] * mass_scale
            m.body_inertia[b] = self._inertia0[b] * mass_scale
        m.dof_frictionloss[:] = self._fric0 * friction_scale
        m.dof_damping[:] = self._damp0 * friction_scale
        mujoco.mj_setConst(m, self.data)
        self.mass_scale, self.friction_scale = mass_scale, friction_scale

    def holding_torque(self, joint):
        """Torque this joint must supply to hold the arm still where it is now: gravity minus spring (N.m)."""
        v = self.vadr[joint]
        return float(self.data.qfrc_bias[v] - self.data.qfrc_passive[v])

    def friction_at(self, joint, load):
        """Total friction (N.m) of a drive joint while it holds `load` N.m, at the current friction scale."""
        base, coef, lo, hi = self.fric[joint]
        return self.friction_scale * (base + coef * min(max(abs(load), lo), hi))

    def _update_friction(self):
        """Set each drive joint's friction for the load it is carrying right now."""
        for j in ("shoulder", "elbow"):
            self.model.dof_frictionloss[self.vadr[j]] = self.friction_at(j, self.holding_torque(j))

    # ---------------------------------------------------------------- stepping
    def reset(self, q, settle=0.4):
        """Put the arm at joint angles q = [yaw, shoulder, elbow, wrist, (tool)] and let it settle."""
        q5 = np.zeros(5)
        q5[: len(q)] = q
        q5 = np.clip(q5, self.lim[:, 0], self.lim[:, 1])
        d = self.data
        mujoco.mj_resetData(self.model, d)
        for i, j in enumerate(JOINTS):
            d.qpos[self.qadr[j]] = q5[i]
        self.target[:] = q5
        self.cmd[:] = q5
        mujoco.mj_forward(self.model, d)
        # Start as if the arm had been holding this pose for a while: each drive's
        # integrator already carries the holding torque, and each gear train is already
        # resting against the side of its backlash that the load pushes it to.
        for j, ax in self.axes.items():
            half_bl = self.model.jnt_range[self.model.joint(j + "_backlash").id][1]
            hold = float(np.clip(self.holding_torque(j), -self.D["tau_max"], self.D["tau_max"]))
            ax.reset(iq=hold / (ax.kt * ax.N * ax.eff))
            d.qpos[self.bl_qadr[j]] = -np.sign(hold) * half_bl
            d.qpos[self.qadr[j]] += np.sign(hold) * half_bl      # keep the link itself where it was asked to be
        mujoco.mj_forward(self.model, d)
        self._update_friction()
        self.cmd[1] = self.target[1] = d.qpos[self.qadr["shoulder"]]
        self.cmd[2] = self.target[2] = d.qpos[self.qadr["elbow"]]
        for _ in range(int(round(settle / self.fw_dt))):
            self._firmware_tick()

    def set_targets(self, q):
        """Controller -> firmware: new joint targets, clamped to the soft limits (like 'J')."""
        q = np.asarray(q, dtype=float)
        n = len(q)
        self.target[:n] = np.clip(q, self.lim[:n, 0], self.lim[:n, 1])

    def _firmware_tick(self):
        d = self.data
        self._update_friction()
        for i in range(5):
            self.cmd[i] = slew(self.cmd[i], self.target[i], self.speed[i], self.fw_dt)
        d.ctrl[self.aid["yaw"]] = self.cmd[0]
        d.ctrl[self.aid["wrist"]] = self.cmd[3]
        d.ctrl[self.aid["tool"]] = self.cmd[4]
        sh, el = self.axes["shoulder"], self.axes["elbow"]
        qs, qe = self.qadr["shoulder"], self.qadr["elbow"]
        vs, ve = self.vadr["shoulder"], self.vadr["elbow"]
        a_s, a_e = self.aid["shoulder"], self.aid["elbow"]
        c_s, c_e = self.cmd[1], self.cmd[2]
        for _ in range(self.n_phys):
            d.ctrl[a_s] = sh.update(c_s, d.qpos[qs], d.qvel[vs])
            d.ctrl[a_e] = el.update(c_e, d.qpos[qe], d.qvel[ve])
            mujoco.mj_step(self.model, d)
            self._iq_sum[0] += sh.iq
            self._iq_sum[1] += el.iq

    def step(self):
        """Advance one controller period (50 ms)."""
        self._iq_sum[:] = 0.0
        for _ in range(self.n_fw):
            self._firmware_tick()
        # Average motor current over the period. The setpoint arrives in 10 ms stair-steps, so
        # the current ripples inside every step; a single sample would depend on where in the
        # ripple it was taken.
        self.iq_mean = dict(zip(("shoulder", "elbow"), self._iq_sum / (self.n_fw * self.n_phys)))

    # --------------------------------------------------------------- read-outs
    def tip(self):
        """True fork-tip position (m). The real arm has no sensor for this."""
        return self.data.site_xpos[self.tip_id].copy()

    def sensed_q(self):
        """Joint angles as the real controller knows them: [yaw, shoulder, elbow, wrist].

        Shoulder and elbow come from the motor encoders (so they do not see backlash).
        Yaw and wrist are hobby servos with no feedback wire: all the controller has is
        the setpoint it last sent.
        """
        d = self.data
        return np.array([self.cmd[0], d.qpos[self.qadr["shoulder"]], d.qpos[self.qadr["elbow"]], self.cmd[3]])

    def true_q(self):
        """Where the links really are, backlash included: [yaw, shoulder, elbow, wrist, tool]."""
        d = self.data
        q = np.array([d.qpos[self.qadr[j]] for j in JOINTS])
        q[1] += d.qpos[self.bl_qadr["shoulder"]]
        q[2] += d.qpos[self.bl_qadr["elbow"]]
        return q

    def joint_torques(self):
        """Torque each actuator is applying right now (N.m), in JOINTS order."""
        return np.array([self.data.actuator_force[self.aid[j]] for j in JOINTS])

    def set_target_marker(self, xyz):
        self.data.mocap_pos[self.mocap_id] = xyz

    def table_z(self):
        return -val(self.P, "geometry.base_stack_height")
