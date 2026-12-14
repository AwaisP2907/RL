"""Load params/arm_params.yaml and work out the numbers that follow from it."""
import math
import os

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PARAMS_FILE = os.path.join(ROOT, "params", "arm_params.yaml")
CAD_FILE = os.path.join(ROOT, "params", "cad_parts.json")

JOINTS = ["yaw", "shoulder", "elbow", "wrist", "tool"]     # same order as the firmware's J command
REACH_JOINTS = ["yaw", "shoulder", "elbow", "wrist"]       # the four that move the fork tip
TWO_PI = 2.0 * math.pi


def load_params(path=PARAMS_FILE):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def val(P, dotted):
    """val(P, 'geometry.shoulder_height') -> 0.1791"""
    node = P
    for key in dotted.split("."):
        node = node[key]
    return node["value"] if isinstance(node, dict) and "value" in node else node


def derived(P):
    """Quantities computed from the parameters (nothing here is a new assumption)."""
    N = val(P, "actuator.gear_ratio")
    kt = val(P, "actuator.torque_constant")
    out = {
        "N": N,
        # the most torque a joint can make: current limit x torque constant x gear ratio
        "tau_max": N * kt * val(P, "actuator.current_limit") * val(P, "actuator.gear_efficiency"),
        # rotor inertia as the joint feels it: it spins N times faster, so it counts N^2 times
        "armature": N * N * val(P, "actuator.rotor_inertia"),
        "limits_rad": {j: [math.radians(a) for a in val(P, f"limits.{j}")] for j in JOINTS},
        "speed_rad": {
            "yaw": math.radians(val(P, "limits.servo_speed")),
            "shoulder": math.radians(val(P, "limits.drive_speed")),
            "elbow": math.radians(val(P, "limits.drive_speed")),
            "wrist": math.radians(val(P, "limits.servo_speed")),
            "tool": math.radians(val(P, "limits.servo_speed")),
        },
    }
    # The drive's two nested loops, written as the PD controller they are equivalent to.
    #   velocity demand = pos_gain x position error
    #   torque          = vel_gain x (velocity demand - velocity)   [+ integrator]
    # => torque = (pos_gain x vel_gain) x position error - vel_gain x velocity
    # Gains are stored motor-side per turn; x N^2 / 2 pi moves them to the joint in radians.
    for j in ("shoulder", "elbow"):
        kv_joint = P["actuator"]["vel_gain"][j] * N * N / TWO_PI
        out[f"kd_{j}"] = kv_joint                                  # N.m.s/rad
        out[f"kp_{j}"] = kv_joint * val(P, "actuator.pos_gain")    # N.m/rad
    return out


def status_table(P):
    """Flat list of (name, value, unit, status, source) for the README and for checks."""
    rows = []

    def walk(node, prefix):
        if isinstance(node, dict):
            if "status" in node and ("value" in node or "shoulder" in node):
                v = node.get("value", {k: node[k] for k in ("shoulder", "elbow") if k in node})
                rows.append((prefix, v, node.get("unit", ""), node["status"], node.get("source", "")))
                return
            for k, v in node.items():
                if k in ("masses", "measured_link_mass"):
                    continue
                walk(v, f"{prefix}.{k}" if prefix else k)

    walk(P, "")
    for body, parts in P["masses"].items():
        for p in parts:
            rows.append((f"masses.{body}.{p['name']}", p["mass"], "kg", p["status"], p["source"]))
    return rows
