"""
Clean pictures of the model on a plain white background.

    python make_render.py

figs/render_rest.png    the arm folded at rest: same pose and side as the photo of the built arm
figs/render_reach.png   the arm reaching to a target (blue ball), three-quarter view
"""
import os

import imageio.v2 as imageio
import mujoco
import numpy as np

from armsim.params import ROOT
from armsim.sim import ArmSim

FIGS = os.path.join(ROOT, "figs")


def hide(model, names):
    for n in names:
        model.geom(n).rgba[3] = 0.0


def crop_white(img, pad=60):
    """Trim the empty white border, leaving a small margin."""
    ink = np.argwhere(img.min(axis=2) < 250)
    (r0, c0), (r1, c1) = ink.min(axis=0), ink.max(axis=0)
    r0, c0 = max(r0 - pad, 0), max(c0 - pad, 0)
    return img[r0:r1 + pad, c0:c1 + pad]


def shot(sim, camera, path, width=2560, height=1920):
    r = mujoco.Renderer(sim.model, height, width)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = opt.geomgroup[1] = 1          # visuals only, no collision shapes
    r.update_scene(sim.data, camera, opt)
    img = crop_white(r.render())
    imageio.imwrite(path, img)
    r.close()
    print("saved", path, img.shape[1], "x", img.shape[0])


def main():
    os.makedirs(FIGS, exist_ok=True)
    d2r = np.radians
    sim = ArmSim()
    hide(sim.model, ["table", "target"])

    # Same pose as the photo of the built arm: shoulder 5 deg, elbow -95 deg, wrist straight.
    # The photo was taken with only the printed stub fitted, so the steel fork is hidden
    # here too (at this pose it would poke through the table).
    m = sim.model
    steel = m.material("steel").id
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == m.body("tool").id and m.geom_matid[g] == steel:
            m.geom_rgba[g, 3] = 0.0
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    sim.reset([0.0, d2r(5), d2r(-95), 0.0], settle=1.0)
    shot(sim, "photo", os.path.join(FIGS, "render_rest.png"))

    sim2 = ArmSim()
    hide(sim2.model, ["table"])
    goal = np.array([0.52, 0.16, 0.22])
    q, ok = sim2.kin.ik(goal)
    sim2.reset(q, settle=1.0)
    sim2.set_target_marker(goal)
    mujoco.mj_forward(sim2.model, sim2.data)
    shot(sim2, "three_quarter", os.path.join(FIGS, "render_reach.png"))


if __name__ == "__main__":
    main()
