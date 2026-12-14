"""
Pull geometry out of the feeding arm's CAD so the MuJoCo model can use it.

This is a one-off tool. It needs CadQuery, which is NOT in the main RL environment
(it is a big install). The results it wrote are already saved in:

    params/cad_parts.json     volume, surface area, centre of mass, inertia per part
    assets/*.stl              one mesh per part, already in its link's frame (metres)

so nothing else in this folder needs CadQuery. Re-run it only if the CAD changes:

    <python with cadquery> tools/cad_extract.py

What it does
------------
1. Opens full_arm_v19_assembly.step (read only) and finds the shoulder and elbow
   axes from the round faces of the two output flanges.
2. Re-expresses every part in the frame of the link it is bolted to:
       x = along the link, y = along the joint axes, z = up when the link is level.
3. Measures volume, area and the inertia tensor of each solid, and estimates the
   plastic actually printed (shell + sparse infill), because a printed part is
   mostly air. Print settings are read from the saved Bambu Studio projects.
4. Does the same for the parts that are not in the assembly file (gear train,
   wrist link, tool adapter, fork, yaw hub, servo base).
"""
import json
import math
import os
import struct
import sys

import numpy as np
import cadquery as cq
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_LabelSequence, TDF_Label
from OCP.TDataStd import TDataStd_Name
from OCP.IFSelect import IFSelect_RetDone
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, "assets")
PARAMS = os.path.join(ROOT, "params")
FOOD = r"C:\Users\awais\Downloads\Food\CAD"
ASM = os.path.join(FOOD, "v13_xdrive_can", "full_arm_v19_assembly.step")

L_UPPER_MM = 200.0  # shoulder axis -> elbow axis, used to place the forearm frame

# ---- print settings, read from the Bambu Studio projects in CAD/v13_xdrive_can/print ----
LINE_W = 0.44        # mm, average of 0.42 outer and 0.45 inner wall lines
TOP_BOTTOM = 0.8     # mm, average of 5 top layers (1.0 mm) and 3 bottom layers (0.6 mm)
PETG_DENSITY = 1.25  # g/cm3, "Bambu PETG Basic" filament profile

# walls, infill fraction, print axis ("y" = flat on the bed with the joint axis vertical,
# "z" = standing up as in the assembly). Source: CHECKLIST.txt and the per-object
# overrides inside upper_arm_v10.3mf / shoulder.3mf / "print roud2.3mf".
PRINT = {
    "tower_v19":     dict(walls=4, infill=0.30, axis="z"),
    "upper_arm_v10": dict(walls=4, infill=0.20, axis="y"),
    "forearm_v6":    dict(walls=4, infill=0.20, axis="y"),
    "housing":       dict(walls=4, infill=0.20, axis="y"),
    "cover":         dict(walls=4, infill=0.20, axis="y"),
    "flange":        dict(walls=5, infill=0.30, axis="y"),
    "base":          dict(walls=3, infill=0.15, axis="y"),
    "rear_cap":      dict(walls=3, infill=0.15, axis="y"),
    "flare_ring":    dict(walls=3, infill=0.15, axis="y"),
    "gear":          dict(walls=5, infill=0.20, axis="y"),
    "carrier":       dict(walls=5, infill=0.30, axis="y"),
    "small":         dict(walls=4, infill=0.20, axis="y"),
}

# which link each assembly part is bolted to
BODY_OF = {
    "tower_v19": "tower",
    "J2_housing": "tower", "J2_cover": "tower", "J2_base": "tower",
    "J2_rear_cap": "tower", "J2_flare_ring": "tower", "J2_board": "tower",
    "J2_flange": "upper_arm", "upper_arm_v10": "upper_arm",
    "J3_housing": "upper_arm", "J3_cover": "upper_arm", "J3_base": "upper_arm",
    "J3_rear_cap": "upper_arm", "J3_flare_ring": "upper_arm", "J3_board": "upper_arm",
    "J3_flange": "forearm", "forearm_v6": "forearm",
}


def print_key(name):
    if name in PRINT:
        return name
    for k in ("housing", "cover", "flange", "base", "rear_cap", "flare_ring"):
        if name.endswith(k):
            return k
    return "small"


# ------------------------------------------------------------------ STEP reading
def read_assembly(path):
    """Return {part name: OCC shape placed in the assembly}."""
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    r = STEPCAFControl_Reader()
    r.SetNameMode(True)
    assert r.ReadFile(path) == IFSelect_RetDone, path
    r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name(lab):
        n = TDataStd_Name()
        return n.Get().ToExtString() if lab.FindAttribute(TDataStd_Name.GetID_s(), n) else "?"

    parts = {}
    free = TDF_LabelSequence()
    st.GetFreeShapes(free)
    top = free.Value(1)
    comps = TDF_LabelSequence()
    st.GetComponents_s(top, comps)
    for i in range(1, comps.Length() + 1):
        lab = comps.Value(i)
        parts[name(lab)] = st.GetShape_s(lab)
    return parts


def read_single(path):
    return cq.importers.importStep(path).val().wrapped


def cylinder_axes(shape, min_radius=10.0):
    """All cylindrical faces: (radius, point on axis, direction)."""
    out = []
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        s = BRepAdaptor_Surface(TopoDS.Face_s(ex.Current()))
        if s.GetType() == GeomAbs_Cylinder:
            c = s.Cylinder()
            if c.Radius() >= min_radius:
                p, d = c.Axis().Location(), c.Axis().Direction()
                out.append((c.Radius(), np.array([p.X(), p.Y(), p.Z()]), np.array([d.X(), d.Y(), d.Z()])))
        ex.Next()
    return out


def mass_props(shape):
    """Volume (mm3), centre of mass (mm), inertia about the COM for density 1 (mm5)."""
    g = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, g)
    c = g.CentreOfMass()
    m = g.MatrixOfInertia()
    I = np.array([[m.Value(i, j) for j in (1, 2, 3)] for i in (1, 2, 3)])
    return g.Mass(), np.array([c.X(), c.Y(), c.Z()]), I


def tessellate(shape, tol=0.15):
    verts, tris = cq.Shape.cast(shape).tessellate(tol, 0.3)
    v = np.array([[p.x, p.y, p.z] for p in verts])
    return v, np.array(tris, dtype=np.int64)


def write_stl(path, v, f):
    """Binary STL, vertices in metres."""
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(ln == 0, 1, ln)
    with open(path, "wb") as fh:
        fh.write(b"feeding arm part".ljust(80, b" "))
        fh.write(struct.pack("<I", len(f)))
        rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"], rec["v"] = n, tri
        fh.write(rec.tobytes())


def printed_volume(v_mm, f, volume, walls, infill, axis_vec):
    """Plastic volume of a printed part: solid skin + sparse infill inside.

    Skin = side walls (walls x line width) on faces that stand up from the bed, and
    top/bottom layers on faces that lie flat. Returns (plastic mm3, fill fraction).
    """
    tri = v_mm[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    nz = np.abs(n @ axis_vec) / np.maximum(2 * area, 1e-12)
    flat = nz > 0.7
    skin = area[flat].sum() * TOP_BOTTOM + area[~flat].sum() * walls * LINE_W
    skin = min(skin, volume)
    plastic = skin + infill * (volume - skin)
    return plastic, plastic / volume, float(area.sum())


def main():
    os.makedirs(ASSETS, exist_ok=True)
    os.makedirs(PARAMS, exist_ok=True)
    parts = read_assembly(ASM)

    # --- joint axes from the flange bores -------------------------------------
    def joint_axis(flange):
        cyl = cylinder_axes(parts[flange], 10.0)
        big = max(cyl, key=lambda c: c[0])
        return big[1], big[2] / np.linalg.norm(big[2])

    p2, d2 = joint_axis("J2_flange")
    p3, d3 = joint_axis("J3_flange")
    # joint axis direction s points from the housing (back) to the flange (output side)
    c_house = mass_props(parts["J2_housing"])[1]
    c_fl = mass_props(parts["J2_flange"])[1]
    s = d2 if d2 @ (c_fl - c_house) > 0 else -d2
    zc = np.array([0.0, 0.0, 1.0])
    assert abs(s @ zc) < 1e-3, "shoulder axis should be horizontal in the assembly"
    # sim frame: y = joint axis (output side), z = up, x = y cross z = arm forward.
    # The built arm points so that the output flanges are on its LEFT (see the photo),
    # which is the opposite way to the pose saved in the CAD file, so the arm links
    # are turned half a turn about the shoulder axis when they go into their frames.
    xs = np.cross(s, zc)
    R_ws = np.vstack([xs, s, zc])           # rows: sim axes written in CAD coordinates

    def on_axis(p, d, origin_xy=(0.0, 0.0)):
        """Point of the axis closest to the vertical line through the yaw axis."""
        t = -((p[:2] - origin_xy) @ d[:2]) / (d[:2] @ d[:2])
        return p + t * d

    sh_c = on_axis(p2, d2)                   # shoulder axis point above the yaw axis
    el_c = on_axis(p3, d3)
    arm_dir = el_c - sh_c
    L_cad = float(np.linalg.norm(arm_dir - (arm_dir @ s) * s))
    print(f"shoulder axis point (CAD mm): {sh_c.round(2)}  height {sh_c[2]:.2f}")
    print(f"axis direction s: {s.round(4)}   J2/J3 parallel: {abs(d2 @ d3):.6f}")
    print(f"upper arm length from CAD: {L_cad:.2f} mm, elbow z {el_c[2]:.2f}")
    print(f"yaw axis miss distance of shoulder axis: {np.linalg.norm(sh_c[:2]):.2f} mm")

    FLIP = np.diag([-1.0, 1.0, -1.0])        # half turn about y

    def to_body(body):
        """Return (R, t) with p_body_mm = R @ p_cad + t."""
        if body == "tower":
            return R_ws, np.zeros(3)
        o = R_ws @ sh_c
        o[1] = 0.0                            # link frames sit on the plane through the yaw axis
        R = FLIP @ R_ws
        t = -FLIP @ o
        if body == "forearm":
            t = t - np.array([L_UPPER_MM, 0.0, 0.0])
        return R, t

    out = {"_note": "Generated by tools/cad_extract.py from the CAD. Do not edit by hand.",
           "units": "mm, mm2, mm3; inertia_unit is for density 1 (multiply by mass/volume)",
           "petg_density_g_cm3": PETG_DENSITY,
           "frames": {"shoulder_height_mm": float(sh_c[2]), "upper_arm_length_cad_mm": L_cad},
           "parts": {}}

    def add(name, shape, body, R, t, pk, mesh=True, printed=True, group=None):
        vol, com, I = mass_props(shape)
        v, f = tessellate(shape)
        vb = v @ R.T + t
        cfg = PRINT[pk]
        axis = {"y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0]), "x": np.array([1.0, 0, 0])}[cfg["axis"]]
        plastic, fill, area = printed_volume(vb, f, vol, cfg["walls"], cfg["infill"], axis)
        rec = {
            "body": body, "group": group or name,
            "volume_mm3": vol, "area_mm2": area,
            "com_mm": (R @ com + t).tolist(),
            "inertia_unit_mm5": (R @ I @ R.T).tolist(),
            "bbox_mm": [vb.min(0).tolist(), vb.max(0).tolist()],
        }
        if printed:
            rec.update(walls=cfg["walls"], infill=cfg["infill"], fill_fraction=fill,
                       printed_mass_g=plastic * 1e-3 * PETG_DENSITY,
                       solid_mass_g=vol * 1e-3 * PETG_DENSITY)
        if mesh:
            fn = name + ".stl"
            write_stl(os.path.join(ASSETS, fn), vb * 1e-3, f)
            rec["mesh"] = fn
            rec["faces"] = int(len(f))
        out["parts"][name] = rec
        pm = rec.get("printed_mass_g", float("nan"))
        print(f"{name:28s} {body:10s} vol {vol/1000:7.1f} cm3  fill {rec.get('fill_fraction', float('nan')):.2f}"
              f"  printed {pm:6.1f} g  com {np.round(rec['com_mm'], 1)}  faces {len(f)}")

    for name, shape in parts.items():
        body = BODY_OF[name]
        R, t = to_body(body)
        add(name, shape, body, R, t, print_key(name), printed=not name.endswith("board"))

    # --- actuator internals (not in the arm assembly). Actuator frame: z = joint axis,
    # z = 0 at the motor's bottom face, output toward +z. Kept in that frame; the model
    # builder places them. Print axis is z here, mapped to "y" by the rotation below.
    A1 = os.path.join(FOOD, "updated cad 11-21", "1 to print")
    R_act = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])   # act z -> body y
    internals = {
        "act_sun_22T": ("actuator2_sun_22T_v1.1.step", "gear"),
        "act_ring_86T": ("actuator2_ring_86T.step", "gear"),
        "act_bearing_retainer": ("actuator2_bearing_retainer.step", "small"),
    }
    for name, (fn, pk) in internals.items():
        add(name, read_single(os.path.join(A1, fn)), "actuator_frame", R_act, np.zeros(3), pk, mesh=False)
    # parts saved in print orientation: only their mass and their inertia about their own axis are used
    for name, fn, pk in [
        ("act_carrier_front", "actuator2_carrier_front_v1.2_dowel5.2_boss50.2_PRINT-ORIENTED.step", "carrier"),
        ("act_carrier_rear", "actuator2_carrier_rear_v1.2_dowel5.15_PRINT-ORIENTED.step", "carrier"),
        ("act_planets_x3", "actuator2_planet_32T_print_x3.step", "gear"),
    ]:
        add(name, read_single(os.path.join(A1, fn)), "print_orientation", R_act, np.zeros(3), pk, mesh=False)

    # --- tool-end and base parts, saved in print orientation (pocket face on the bed, z up)
    D = os.path.join(FOOD, "v13_xdrive_can", "print", "D_horn_parts")
    for name, path in [
        ("wrist_link_v4", os.path.join(D, "wrist_link_v4.step")),
        ("tool_adapter_v4", os.path.join(D, "tool_adapter_v4.step")),
        ("fork_tool_v2", os.path.join(D, "fork_tool_v2.step")),
        ("yaw_hub_v12", os.path.join(D, "yaw_hub_v12.step")),
        ("servo_base_v5", os.path.join(FOOD, "updated cad 11-21", "2 already printed", "Servo_Base_v5.step")),
    ]:
        shape = read_single(path)
        PRINT["small"]["axis"] = "z"
        add(name, shape, "print_orientation", np.eye(3), np.zeros(3), "small", mesh=True)
        PRINT["small"]["axis"] = "y"

    with open(os.path.join(PARAMS, "cad_parts.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", os.path.join(PARAMS, "cad_parts.json"))


if __name__ == "__main__":
    main()
