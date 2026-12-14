"""
Turn params/arm_params.yaml (+ the CAD geometry in params/cad_parts.json) into MuJoCo models.

    python -m armsim.build_model        writes feeding_arm.xml and bench_actuator.xml
                                        and prints the mass of every link

How the arm is put together in the model
----------------------------------------
world
 └ tower            turns on the YAW servo. Carries the tower and the shoulder actuator's body.
    └ shoulder_rotor  the SHOULDER motor side: this is the angle the encoder reads.
       └ upper_arm    hangs off the rotor through a tiny free-play joint (the gear backlash).
          └ elbow_rotor  the ELBOW motor side.
             └ forearm   again through a backlash joint.
                └ wrist_link   WRIST servo.
                   └ tool      TOOL roll servo, fork, and the tip the task is about.

A spring (a MuJoCo "tendon") runs from the tower to the post behind the shoulder.
Link frames: x along the link from its joint, y along the joint axes (left), z up.
"""
import json
import math
import os

import numpy as np

from .params import CAD_FILE, ROOT, derived, load_params, val

ARM_XML = os.path.join(ROOT, "feeding_arm.xml")
BENCH_XML = os.path.join(ROOT, "bench_actuator.xml")

AXES = {"x": 0, "y": 1, "z": 2}


# ----------------------------------------------------------------- mass bookkeeping
def _shape_inertia(p):
    """Inertia tensor (3x3, about the part's own centre) of one simple shape."""
    m = p["mass"]
    s = p["shape"]
    if s == "box":
        a, b, c = p["size"]
        return np.diag([m * (b * b + c * c) / 12, m * (a * a + c * c) / 12, m * (a * a + b * b) / 12])
    k = AXES[p["axis"]]
    if s == "cylinder":
        along, across = 0.5 * m * p["r"] ** 2, m * (3 * p["r"] ** 2 + p["h"] ** 2) / 12
    elif s == "ring":
        rr = p["r_in"] ** 2 + p["r_out"] ** 2
        along, across = 0.5 * m * rr, m * (3 * rr + p["h"] ** 2) / 12
    elif s == "rod":
        along, across = 0.0, m * p["h"] ** 2 / 12
    else:
        raise ValueError(s)
    d = [across] * 3
    d[k] = along
    return np.diag(d)


def link_inertials(P, cad):
    """For each link: total mass (kg), centre of mass (m) and inertia about it (kg.m2)."""
    g = P["geometry"]
    act_origin = {   # where each actuator's axis sits in the frame of the link a part belongs to
        ("tower", "J2"): np.array([0, val(P, "geometry.j2_actuator_y0"), val(P, "geometry.shoulder_height")]),
        ("upper_arm", "J2"): np.array([0, val(P, "geometry.j2_actuator_y0"), 0]),
        ("upper_arm", "J3"): np.array([val(P, "geometry.upper_arm_length"), val(P, "geometry.j3_actuator_y0"), 0]),
        ("forearm", "J3"): np.array([0, val(P, "geometry.j3_actuator_y0"), 0]),
    }
    out = {}
    for body, parts in P["masses"].items():
        items = []
        for p in parts:
            m = p["mass"]
            if p["shape"] == "cad":
                c = cad["parts"][p["name"]]
                com = np.array(c["com_mm"]) * 1e-3
                I = np.array(c["inertia_unit_mm5"]) * (m / c["volume_mm3"]) * 1e-6
            else:
                I = _shape_inertia(p)
                if "act" in p:
                    com = act_origin[(body, p["act"]["joint"])] + np.array([0, p["act"]["z"], 0])
                else:
                    com = np.array(p["pos"], dtype=float)
            items.append((m, com, I))
        M = sum(m for m, _, _ in items)
        com = sum(m * c for m, c, _ in items) / M
        I = np.zeros((3, 3))
        for m, c, Ic in items:
            d = c - com
            I += Ic + m * (d @ d * np.eye(3) - np.outer(d, d))     # parallel-axis theorem
        scale = 1.0
        measured = P["measured_link_mass"].get(body)
        if measured:
            scale = measured / M
        out[body] = {"mass": M * scale, "com": com, "inertia": I * scale, "estimated_mass": M}
    return out


def _inertial_xml(b):
    c, I = b["com"], b["inertia"]
    return (f'<inertial pos="{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}" mass="{b["mass"]:.6f}" '
            f'fullinertia="{I[0,0]:.8e} {I[1,1]:.8e} {I[2,2]:.8e} {I[0,1]:.8e} {I[0,2]:.8e} {I[1,2]:.8e}"/>')


# ----------------------------------------------------------------------- arm model
def arm_xml(P=None, timestep=0.0005):
    P = P or load_params()
    D = derived(P)
    with open(CAD_FILE) as fh:
        cad = json.load(fh)
    L = link_inertials(P, cad)
    G = lambda k: val(P, "geometry." + k)
    H, L1, L2, L3 = G("shoulder_height"), G("upper_arm_length"), G("forearm_length"), G("wrist_to_tip")
    d_tool, z_table = G("tool_lateral_offset"), -G("base_stack_height")
    y_spr = G("spring_plane_y")
    lim = D["limits_rad"]
    half_bl = {j: math.radians(val(P, f"actuator.backlash.{j}")) / 2 for j in ("shoulder", "elbow")}
    fv, f_out = val(P, "actuator.friction_viscous"), val(P, "actuator.output_friction")
    # Motor-side friction written into the file is each joint's zero-load value. ArmSim
    # raises it with the load the joint is holding while the simulation runs (sim.py).
    fc = {j: val(P, f"actuator.friction_on_arm.{j}.base") for j in ("shoulder", "elbow")}
    ds, sg = P["servo"]["ds3218"], P["servo"]["sg90"]
    sv = lambda s, k: s[k]["value"]
    # extension spring: force = initial tension + rate x (length - free length), written as rate x (length - L0')
    # rate = the catalogue rate + the fitted extra pull (see spring.extra_rate in the parameters file)
    k_spr = val(P, "spring.rate") + val(P, "spring.extra_rate")
    L0_eff = val(P, "spring.free_length") - val(P, "spring.initial_tension") / k_spr

    mesh_names = ["tower_v19", "upper_arm_v10", "forearm_v6", "servo_base_v5", "yaw_hub_v12",
                  "wrist_link_v4", "tool_adapter_v4", "fork_tool_v2"]
    for j in ("J2", "J3"):
        mesh_names += [f"{j}_{p}" for p in ("housing", "cover", "flange", "base", "rear_cap", "flare_ring", "board")]
    meshes = "\n".join(f'    <mesh name="{n}" file="{n}.stl"/>' for n in mesh_names)

    def vis(mesh, mat, extra=""):
        return f'<geom type="mesh" mesh="{mesh}" material="{mat}" class="visual" {extra}/>'

    def actuator_vis(j):
        return "\n        ".join([vis(f"{j}_housing", "grey"), vis(f"{j}_cover", "grey"), vis(f"{j}_base", "grey"),
                                  vis(f"{j}_rear_cap", "orange"), vis(f"{j}_flare_ring", "orange"),
                                  vis(f"{j}_board", "board")])

    # horn parts were saved in their own frame: x along the tool, z = distance off the forearm
    # plate's inner face. Turn them a quarter turn about x and slide them out to the tool axis.
    y_face = d_tool - 0.0515
    horn = f'pos="0 {y_face:.4f} 0" quat="0.70710678 -0.70710678 0 0"'

    # a simple fork so the picture reads as a fork: handle, shoulder, four tines
    fork = []
    fork.append(f'<geom type="box" class="visual" material="steel" pos="{(0.075+0.215)/2:.4f} {d_tool} 0" size="{(0.215-0.075)/2:.4f} 0.0045 0.001"/>')
    fork.append(f'<geom type="box" class="visual" material="steel" pos="0.2275 {d_tool} 0" size="0.0125 0.011 0.001"/>')
    for i in range(4):
        yy = d_tool + (i - 1.5) * 0.0062
        fork.append(f'<geom type="box" class="visual" material="steel" pos="{(0.24+L3)/2:.4f} {yy:.4f} 0" size="{(L3-0.24)/2:.4f} 0.0012 0.001"/>')
    fork_xml = "\n              ".join(fork)

    xml = f"""<!-- Generated by armsim/build_model.py from params/arm_params.yaml. Do not edit by hand:
     change the parameters file and rebuild. -->
<mujoco model="feeding_arm">
  <compiler angle="radian" meshdir="assets" autolimits="true"/>
  <option timestep="{timestep}" integrator="implicitfast" gravity="0 0 -9.81"/>
  <size memory="20M"/>
  <visual>
    <global offwidth="2560" offheight="1920" azimuth="90" elevation="-10"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1"/>
    <rgba haze="1 1 1 1"/>
    <map znear="0.01"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="64" height="64"/>
    <material name="table" rgba="0.93 0.92 0.90 1" specular="0" shininess="0" reflectance="0"/>
    <material name="grey" rgba="0.47 0.48 0.50 1" specular="0.15" shininess="0.2"/>
    <material name="orange" rgba="0.93 0.42 0.10 1" specular="0.15" shininess="0.2"/>
    <material name="board" rgba="0.10 0.25 0.16 1" specular="0.1"/>
    <material name="black" rgba="0.12 0.12 0.13 1" specular="0.2"/>
    <material name="blue" rgba="0.20 0.30 0.75 0.9" specular="0.2"/>
    <material name="steel" rgba="0.75 0.76 0.78 1" specular="0.6" shininess="0.6"/>
{meshes}
  </asset>
  <default>
    <default class="visual"><geom contype="0" conaffinity="0" group="1" mass="0"/></default>
    <default class="collision"><geom contype="1" conaffinity="0" group="3" mass="0" rgba="1 0 0 0.3"/></default>
    <default class="drive">   <!-- shoulder / elbow, motor side: what the encoder reads -->
      <joint type="hinge" axis="0 -1 0" armature="{D['armature']:.6e}" damping="{fv}"
             solreffriction="0.002 1" solimpfriction="0.995 0.9995 0.001"/>
    </default>
    <default class="backlash">   <!-- free play between the gear train and the link -->
      <joint type="hinge" axis="0 -1 0" frictionloss="{f_out}" damping="0.02"
             solreflimit="0.002 1" solimplimit="0.95 0.99 0.0005"/>
    </default>
  </default>

  <worldbody>
    <light name="key" pos="0.4 1.2 1.6" dir="-0.2 -0.6 -0.8" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1" castshadow="true"/>
    <light name="fill" pos="-0.8 0.6 1.0" dir="0.5 -0.4 -0.6" diffuse="0.2 0.2 0.2" specular="0 0 0" castshadow="false"/>
    <geom name="table" type="plane" pos="0 0 {z_table}" size="3 3 0.01" material="table" contype="1" conaffinity="1"/>
    <!-- fixed base: servo base and the bottom half of the lazy susan (drawn only) -->
    <geom type="mesh" mesh="servo_base_v5" material="grey" class="visual" pos="0 0 {z_table + 0.016:.4f}"/>
    <geom type="cylinder" class="visual" material="steel" pos="0 0 {z_table + 0.049:.4f}" size="0.051 0.0045"/>
    <camera name="side" pos="0.18 1.35 0.13" xyaxes="-1 0 0 0 0 1" fovy="32"/>
    <camera name="photo" pos="0.62 1.02 0.30" xyaxes="-0.86 0.51 0 -0.07 -0.12 0.99" fovy="34"/>
    <camera name="three_quarter" pos="1.05 0.95 0.62" xyaxes="-0.67 0.74 0 -0.28 -0.25 0.93" fovy="34"/>

    <body name="tower" pos="0 0 0">
      <joint name="yaw" type="hinge" axis="0 0 1" range="{lim['yaw'][0]:.5f} {lim['yaw'][1]:.5f}"
             armature="{sv(ds,'armature')}" frictionloss="{sv(ds,'friction')}"/>
      {_inertial_xml(L['tower'])}
      {vis('tower_v19', 'grey')}
      <geom type="mesh" mesh="yaw_hub_v12" material="orange" class="visual" pos="0 0 -0.010"/>
      {actuator_vis('J2')}
      <geom type="cylinder" class="visual" material="grey" pos="0 {y_spr - 0.008:.4f} {H - G('spring_tower_anchor_below_axis'):.4f}" quat="0.70710678 0.70710678 0 0" size="0.006 0.012"/>
      <site name="spring_tower" pos="0 {y_spr} {H - G('spring_tower_anchor_below_axis'):.4f}" size="0.004" rgba="0.3 0.3 0.3 1"/>

      <body name="shoulder_rotor" pos="0 0 {H}">
        <joint name="shoulder" class="drive" frictionloss="{fc['shoulder']:.5f}" range="-0.8727 4.0143"/>   <!-- CAD clears -50..230 deg; the firmware limits are applied to the commands -->
        <inertial pos="0 0 0" mass="1e-5" diaginertia="1e-8 1e-8 1e-8"/>
        <body name="upper_arm">
          <joint name="shoulder_backlash" class="backlash" range="{-half_bl['shoulder']:.6f} {half_bl['shoulder']:.6f}"/>
          {_inertial_xml(L['upper_arm'])}
          {vis('upper_arm_v10', 'orange')}
          {vis('J2_flange', 'grey')}
          {actuator_vis('J3')}
          <site name="spring_arm" pos="{-G('spring_arm_anchor_behind_axis')} {y_spr} 0" size="0.004" rgba="0.3 0.3 0.3 1"/>

          <body name="elbow_rotor" pos="{L1} 0 0">
            <joint name="elbow" class="drive" frictionloss="{fc['elbow']:.5f}" range="-2.2689 2.2689"/>   <!-- CAD clears +-130 deg -->
            <inertial pos="0 0 0" mass="1e-5" diaginertia="1e-8 1e-8 1e-8"/>
            <body name="forearm">
              <joint name="elbow_backlash" class="backlash" range="{-half_bl['elbow']:.6f} {half_bl['elbow']:.6f}"/>
              {_inertial_xml(L['forearm'])}
              {vis('forearm_v6', 'orange')}
              {vis('J3_flange', 'grey')}
              <geom type="box" class="visual" material="black" pos="0.171 0.080 0" size="0.020 0.020 0.010"/>   <!-- DS3218 -->
              <geom type="capsule" class="collision" fromto="0.03 0.065 0 {L2} 0.065 0" size="0.02"/>

              <body name="wrist_link" pos="{L2} 0 0">
                <joint name="wrist" type="hinge" axis="0 -1 0" range="{lim['wrist'][0]:.5f} {lim['wrist'][1]:.5f}"
                       armature="{sv(ds,'armature')}" frictionloss="{sv(ds,'friction')}"/>
                {_inertial_xml(L['wrist'])}
                <geom type="mesh" mesh="wrist_link_v4" material="orange" class="visual" {horn}/>
                <geom type="box" class="visual" material="blue" pos="0.020 {d_tool} 0" size="0.0135 0.0115 0.006"/>   <!-- SG90 -->
                <geom type="sphere" class="collision" pos="0 {d_tool} 0" size="0.025"/>

                <body name="tool">
                  <joint name="tool" type="hinge" axis="1 0 0" pos="0 {d_tool} 0" range="{lim['tool'][0]:.5f} {lim['tool'][1]:.5f}"
                         armature="{sv(sg,'armature')}" frictionloss="{sv(sg,'friction')}"/>
                  {_inertial_xml(L['tool'])}
                  <geom type="mesh" mesh="tool_adapter_v4" material="orange" class="visual" {horn}/>
                  <geom type="mesh" mesh="fork_tool_v2" material="orange" class="visual" {horn}/>
                  {fork_xml}
                  <geom type="capsule" class="collision" fromto="0.04 {d_tool} 0 {L3 - 0.004:.4f} {d_tool} 0" size="0.004"/>
                  <site name="tip" pos="{L3} {d_tool} 0" size="0.004" rgba="0.1 0.1 0.1 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- where the task wants the fork tip: moved by code, touches nothing -->
    <body name="target" mocap="true" pos="0.5 0.1 0.2">
      <geom name="target" type="sphere" size="0.010" rgba="0.12 0.37 0.72 1" contype="0" conaffinity="0" group="1"/>
    </body>
  </worldbody>

  <tendon>
    <spatial name="spring" stiffness="{k_spr}" springlength="{L0_eff:.5f}" width="0.0075" rgba="0.72 0.73 0.75 1">
      <site site="spring_tower"/>
      <site site="spring_arm"/>
    </spatial>
  </tendon>

  <actuator>
    <!-- hobby servos: a position loop inside the servo, limited to its stall torque -->
    <position name="yaw" joint="yaw" kp="{sv(ds,'stiffness')}" kv="{sv(ds,'damping')}" forcerange="{-sv(ds,'stall_torque')} {sv(ds,'stall_torque')}" ctrlrange="{lim['yaw'][0]:.5f} {lim['yaw'][1]:.5f}"/>
    <!-- brushless joints: torque comes from the drive model in armsim/drive.py, capped at the current limit -->
    <motor name="shoulder" joint="shoulder" ctrlrange="{-D['tau_max']:.5f} {D['tau_max']:.5f}"/>
    <motor name="elbow" joint="elbow" ctrlrange="{-D['tau_max']:.5f} {D['tau_max']:.5f}"/>
    <position name="wrist" joint="wrist" kp="{sv(ds,'stiffness')}" kv="{sv(ds,'damping')}" forcerange="{-sv(ds,'stall_torque')} {sv(ds,'stall_torque')}" ctrlrange="{lim['wrist'][0]:.5f} {lim['wrist'][1]:.5f}"/>
    <position name="tool" joint="tool" kp="{sv(sg,'stiffness')}" kv="{sv(sg,'damping')}" forcerange="{-sv(sg,'stall_torque')} {sv(sg,'stall_torque')}" ctrlrange="{lim['tool'][0]:.5f} {lim['tool'][1]:.5f}"/>
  </actuator>
</mujoco>
"""
    return xml, L


# --------------------------------------------------------------------- bench model
def bench_xml(P=None, timestep=0.000125, rotor_inertia=None, friction_coulomb=None, friction_viscous=None,
              backlash_deg=None):
    """One actuator on the bench with its gearbox and nothing bolted to the output.

    This is the set-up the Nov 29 bring-up logs were recorded on, so it is what the
    real step response gets compared against. Timestep 0.125 ms = the drive's 8 kHz loop.
    """
    P = P or load_params()
    N = val(P, "actuator.gear_ratio")
    Jr = rotor_inertia if rotor_inertia is not None else val(P, "actuator.rotor_inertia")
    fc = friction_coulomb if friction_coulomb is not None else val(P, "actuator.friction_coulomb")
    fv = friction_viscous if friction_viscous is not None else val(P, "actuator.friction_viscous")
    bl = backlash_deg if backlash_deg is not None else val(P, "actuator.backlash.bench")
    half_bl = math.radians(bl) / 2
    # what turns with the output on the bench: carriers, planets, bearings, dowels, flange, screws
    out_parts = [p for p in P["masses"]["upper_arm"] if p["name"] in
                 ("J2_carrier", "J2_planet_set", "J2_output_screws")]
    I_out = sum(_shape_inertia(p)[1, 1] for p in out_parts) + 0.015 * 0.5 * 0.027 ** 2   # + flange as a disc
    m_out = sum(p["mass"] for p in out_parts) + 0.015
    tau_max = N * val(P, "actuator.torque_constant") * 10.0     # bench current limit was 10 A
    return f"""<!-- Generated by armsim/build_model.py: one actuator on the bench, gearbox on, no arm. -->
<mujoco model="bench_actuator">
  <compiler angle="radian"/>
  <option timestep="{timestep}" integrator="implicitfast" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="rotor">
      <joint name="motor" type="hinge" axis="0 -1 0" armature="{N * N * Jr:.6e}" frictionloss="{fc}" damping="{fv}"
             solreffriction="0.0005 1" solimpfriction="0.995 0.9995 0.001"/>
      <inertial pos="0 0 0" mass="1e-5" diaginertia="1e-8 1e-8 1e-8"/>
      <body name="output">
        <joint name="backlash" type="hinge" axis="0 -1 0" range="{-half_bl:.6f} {half_bl:.6f}" limited="true"
               frictionloss="{val(P, 'actuator.output_friction')}" damping="0.02" solreflimit="0.0005 1" solimplimit="0.95 0.99 0.0005"/>
        <inertial pos="0 0 0" mass="{m_out:.4f}" diaginertia="{I_out:.6e} {I_out:.6e} {I_out:.6e}"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="motor" joint="motor" ctrlrange="{-tau_max:.5f} {tau_max:.5f}" ctrllimited="true"/>
  </actuator>
</mujoco>
"""


def write_models():
    P = load_params()
    xml, links = arm_xml(P)
    with open(ARM_XML, "w", encoding="utf-8") as fh:
        fh.write(xml)
    with open(BENCH_XML, "w", encoding="utf-8") as fh:
        fh.write(bench_xml(P))
    return P, links


if __name__ == "__main__":
    import mujoco

    P, links = write_models()
    D = derived(P)
    print(f"wrote {ARM_XML}\nwrote {BENCH_XML}\n")
    print(f"{'link':12s} {'mass (g)':>9s}   centre of mass in the link frame (mm)")
    for name, b in links.items():
        print(f"{name:12s} {b['mass'] * 1000:9.1f}   {np.round(b['com'] * 1000, 1)}")
    moving = sum(links[k]["mass"] for k in ("upper_arm", "forearm", "wrist", "tool"))
    print(f"\nmoving mass past the shoulder: {moving * 1000:.0f} g")
    print(f"joint torque limit: {D['tau_max']:.3f} N.m   reflected rotor inertia: {D['armature']:.2e} kg.m2")
    print(f"equivalent PD gains at the joint: shoulder kp {D['kp_shoulder']:.1f} N.m/rad, kd {D['kd_shoulder']:.3f} N.m.s/rad;"
          f" elbow kp {D['kp_elbow']:.1f}, kd {D['kd_elbow']:.3f}")
    m = mujoco.MjModel.from_xml_path(ARM_XML)
    print(f"model loads: {m.nq} joint coordinates, {m.nu} actuators, {m.nbody} bodies, {m.nmesh} meshes")
