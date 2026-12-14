"""
Forward and inverse kinematics of the feeding arm.

The inverse kinematics is the same method the real arm uses in
Downloads/Food/CV/feeding_vision.py: a closed-form two-link solution in the arm's
vertical plane, elbow folding down, with the wrist turned so the fork stays level.

One thing is added. On the built arm the fork does not sit in the plane through the
yaw axis: the links are stacked sideways, so the fork's centreline is about 11 cm to
the left (geometry.tool_lateral_offset). The real script ignores that. Here the yaw
angle is corrected for it, otherwise the baseline would miss every target sideways.

Angles: radians. yaw + = turn left. shoulder 0 = level, + = up. elbow 0 = straight,
- = folded down. wrist 0 = fork in line with the forearm, + = tip up.
"""
import math

import numpy as np

from .params import derived, val


class Kinematics:
    def __init__(self, P):
        g = lambda k: val(P, "geometry." + k)
        self.H = g("shoulder_height")
        self.L1 = g("upper_arm_length")
        self.L2 = g("forearm_length")
        self.L3 = g("wrist_to_tip")
        self.d = g("tool_lateral_offset")
        lim = derived(P)["limits_rad"]
        self.limits = np.array([lim[j] for j in ("yaw", "shoulder", "elbow", "wrist")])

    def fk(self, q):
        """Joint angles [yaw, shoulder, elbow, wrist] -> fork tip [x, y, z] (m)."""
        yaw, s, e, w = q[0], q[1], q[2], q[3]
        r = self.L1 * math.cos(s) + self.L2 * math.cos(s + e) + self.L3 * math.cos(s + e + w)
        z = self.H + self.L1 * math.sin(s) + self.L2 * math.sin(s + e) + self.L3 * math.sin(s + e + w)
        cy, sy = math.cos(yaw), math.sin(yaw)
        return np.array([r * cy - self.d * sy, r * sy + self.d * cy, z])

    def ik(self, target):
        """Fork-tip goal [x, y, z] -> ([yaw, shoulder, elbow, wrist], ok).

        ok is False if the point is out of reach or needs a joint past its limit; the
        angles are then the closest the method can offer (clamped), as in the real script.
        """
        x, y, z = float(target[0]), float(target[1]), float(target[2])
        ok = True
        rho2 = x * x + y * y - self.d * self.d
        if rho2 <= 1e-9:
            return np.array([0.0, self.limits[1, 0], self.limits[2, 0], 0.0]), False
        r = math.sqrt(rho2)                               # reach measured in the arm's own plane
        yaw = math.atan2(y, x) - math.atan2(self.d, r)
        # fork level and pointing away from the base: the wrist axle is L3 behind the tip
        rw, zw = r - self.L3, z - self.H
        dist = math.hypot(rw, zw)
        reach = self.L1 + self.L2
        if dist > reach - 1e-6:
            rw, zw = rw * (reach - 1e-3) / dist, zw * (reach - 1e-3) / dist
            dist, ok = reach - 1e-3, False
        if dist < abs(self.L1 - self.L2) + 1e-6:
            dist, ok = abs(self.L1 - self.L2) + 1e-3, False
        cos_e = (dist * dist - self.L1 ** 2 - self.L2 ** 2) / (2 * self.L1 * self.L2)
        elbow = -math.acos(max(-1.0, min(1.0, cos_e)))
        shoulder = math.atan2(zw, rw) - math.atan2(self.L2 * math.sin(elbow), self.L1 + self.L2 * math.cos(elbow))
        wrist = -(shoulder + elbow)
        q = np.array([yaw, shoulder, elbow, wrist])
        clipped = np.clip(q, self.limits[:, 0], self.limits[:, 1])
        if np.any(np.abs(clipped - q) > 1e-9):
            ok = False
        return clipped, ok
