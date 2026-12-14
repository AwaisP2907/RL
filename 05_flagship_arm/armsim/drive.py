"""
The control law that runs inside each MKS ODrive Mini (firmware 0.5.1), in plain Python.

It is the same three nested loops as the real drive, in the drive's own units (motor
turns), so the gains in the parameters file are the numbers typed into the real board:

    1. position loop   velocity demand = pos_gain x (setpoint - position)
                       (clipped to vel_limit)
    2. velocity loop   torque demand   = vel_gain x (velocity demand - velocity)
                                         + integrator
                       integrator     += vel_integrator_gain x velocity error x dt
    3. current loop    the motor current follows the torque demand with a short lag,
                       and can never exceed current_lim

With the integrator off, loops 1 and 2 together are exactly a PD controller:
    torque = (pos_gain x vel_gain) x position error  -  vel_gain x velocity
which is why the baseline is called "IK + PD".
"""
import math

TWO_PI = 2.0 * math.pi


class OdriveAxis:
    def __init__(self, gear_ratio, torque_constant, pos_gain, vel_gain, vel_integrator_gain,
                 current_limit, vel_limit, current_loop_bandwidth, dt, efficiency=1.0):
        self.N = gear_ratio
        self.kt = torque_constant
        self.pos_gain = pos_gain
        self.vel_gain = vel_gain
        self.int_gain = vel_integrator_gain
        self.current_limit = current_limit
        self.vel_limit = vel_limit
        self.dt = dt
        self.eff = efficiency
        # first-order lag of the current loop: fraction of the gap closed each step
        self.alpha = 1.0 - math.exp(-current_loop_bandwidth * dt)
        self.integrator = 0.0      # N.m, motor side
        self.iq = 0.0              # A, the current actually flowing
        self.iq_demand = 0.0

    def reset(self, iq=0.0):
        self.integrator = iq * self.kt
        self.iq = iq
        self.iq_demand = iq

    def update(self, setpoint_joint_rad, pos_joint_rad, vel_joint_rad_s):
        """One control step. Angles are joint-side radians as read through the motor encoder.

        Returns the torque at the joint (N.m).
        """
        to_turns = self.N / TWO_PI                      # joint rad -> motor turns
        pos_err = (setpoint_joint_rad - pos_joint_rad) * to_turns
        vel = vel_joint_rad_s * to_turns

        vel_des = self.pos_gain * pos_err
        vel_des = max(-self.vel_limit, min(self.vel_limit, vel_des))
        vel_err = vel_des - vel

        torque = self.vel_gain * vel_err + self.integrator
        torque_max = self.kt * self.current_limit
        limited = abs(torque) > torque_max
        torque = max(-torque_max, min(torque_max, torque))
        if limited:
            self.integrator *= 0.99                      # the firmware's anti-windup
        else:
            self.integrator += self.int_gain * self.dt * vel_err

        self.iq_demand = torque / self.kt
        self.iq += self.alpha * (self.iq_demand - self.iq)
        return self.iq * self.kt * self.N * self.eff


def slew(current, target, max_speed, dt):
    """The ESP32's speed cap: walk `current` toward `target` no faster than max_speed."""
    step = max_speed * dt
    if target > current + step:
        return current + step
    if target < current - step:
        return current - step
    return target
