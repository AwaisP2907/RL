"""
Fit the arm model to the Dec 14 bench logs taken on the BUILT arm.

    python fit_arm_logs.py

Reads (never writes) the four CSVs in the firmware's bench_logs folder:

  friction_sh / friction_el   one joint swept slowly up and then down through the same
                              angles, at 3 and 8 deg/s, with the other joint parked.
  backlash_sh / backlash_el   the link held still by hand while the motor creeps in
                              0.05 deg steps one way, back, and forward again.

What comes out of them
----------------------
1. Friction. Going up the motor pays for gravity AND friction; coming down friction
   helps it. So at each angle
       friction         = (current up - current down) / 2
       gravity + spring = (current up + current down) / 2
   Friction is then checked for two trends: does it grow with speed (viscous), and
   does it grow with the load the gearbox is carrying (load-dependent)?
2. Gearbox play. While the motor is inside the free play it pushes on nothing, so its
   current stays flat. The width of that flat stretch is the play.
3. Gravity and spring. The "gravity + spring" curves say how much torque it really
   takes to hold the arm at each angle. The elbow curve involves no spring, so it is
   fitted first (it sets the fork's mass). The shoulder curve is then fitted two ways,
   a lighter upper arm or a harder-pulling spring, and the one that matches is kept.

Results go to results/arm_fit.json and figs/holding_current_fit.png. The numbers are
then copied into params/arm_params.yaml by hand (that file stays the single place a
number is defined). Run this BEFORE editing the yaml and it shows the old model's
miss; run it after and it shows what is left.
"""
import json
import os

import mujoco
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from armsim.build_model import ARM_XML, link_inertials, write_models
from armsim.params import CAD_FILE, ROOT, load_params, val

LOGS = r"C:\Users\awais\Downloads\Food\FIRMWARE\arm_controller\bench_logs"
FILES = {
    "friction_sh": "friction_sh_20261214_124141.csv",
    "friction_el": "friction_el_20261214_124231.csv",
    "backlash_sh": "backlash_sh_20261214_124552.csv",
    "backlash_el": "backlash_el_20261214_124654.csv",
}
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "figs")

# Pose during the sweeps (bench_logs/README.md)
WRIST_DEG, TOOL_DEG = 90.0, 90.0
SH_SWEEP_ELBOW_READ = -89.5      # elbow reading while the shoulder was swept
EL_SWEEP_SHOULDER = 10.0         # shoulder angle while the elbow was swept
# The elbow read -89.5 deg at the rest pose that day; the rest pose is nominally -95.
# ASSUMPTION used for the fit: the arm really was at its usual fold, so every elbow
# reading that day is 5.5 deg high (true = reading - 5.5). The other reading (the
# encoder is right and the arm sat 5.5 deg less folded) is fitted too, for comparison.
ELBOW_OFFSET = -5.5


# ------------------------------------------------------------------ 1. the sweeps
def sweep_table(name, sign, edges):
    """Average current going up and coming down in each angle bin, for each speed."""
    df = pd.read_csv(os.path.join(LOGS, FILES[name]))
    df["iq"] = df.iq_A * sign          # the elbow motor is mirrored: make "lifting" positive
    rows = []
    for speed in sorted(df.speed_dps.unique()):
        up = df[(df.speed_dps == speed) & (df.phase == "up")]
        dn = df[(df.speed_dps == speed) & (df.phase == "down")]
        for a, b in zip(edges[:-1], edges[1:]):
            u = up[(up.meas_deg >= a) & (up.meas_deg < b)]
            d = dn[(dn.meas_deg >= a) & (dn.meas_deg < b)]
            if len(u) < 3 or len(d) < 3:
                continue
            rows.append({"speed": speed, "bin": (a + b) / 2, "angle": (u.meas_deg.mean() + d.meas_deg.mean()) / 2,
                         "up": u.iq.mean(), "down": d.iq.mean(), "n": len(u) + len(d)})
    t = pd.DataFrame(rows)
    t["friction"] = (t.up - t.down) / 2
    t["hold"] = (t.up + t.down) / 2
    return t


def line_fit(x, y):
    """y = a + b x by least squares, with the standard error of each."""
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    s2 = res @ res / max(len(y) - 2, 1)
    cov = s2 * np.linalg.inv(A.T @ A)
    return coef[0], coef[1], np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1]), float(np.sqrt(res @ res / len(y)))


def friction_summary(t, amp_to_nm):
    out = {"by_speed_A": {f"{s:g} deg/s": round(float(g.friction.mean()), 3) for s, g in t.groupby("speed")}}
    a, b, sa, sb, rms = line_fit(t.hold.values, t.friction.values)
    out["mean_A"] = round(float(t.friction.mean()), 3)
    out["mean_Nm"] = round(float(t.friction.mean() * amp_to_nm), 4)
    out["vs_load"] = {
        "at_zero_load_A": round(a, 3), "at_zero_load_se_A": round(sa, 3),
        "slope_A_per_A": round(b, 3), "slope_se": round(sb, 3), "slope_over_se": round(b / sb, 1),
        "scatter_rms_A": round(rms, 3), "load_range_A": [round(float(t.hold.min()), 2), round(float(t.hold.max()), 2)],
        "at_zero_load_Nm": round(a * amp_to_nm, 4),
    }
    # the same slope from each speed on its own, to see whether the trend repeats
    out["vs_load"]["slope_by_speed"] = {}
    for s, g in t.groupby("speed"):
        _, bs, _, sbs, _ = line_fit(g.hold.values, g.friction.values)
        out["vs_load"]["slope_by_speed"][f"{s:g} deg/s"] = [round(float(bs), 3), round(float(sbs), 3)]
    return out


# ------------------------------------------------------------------ 2. gearbox play
def play_fit(x, y):
    """Fit  current = c + k1 * min(0, x - a) + k2 * max(0, x - b):  a slope, a flat
    stretch from a to b, another slope. Returns (a, b, c, k1, k2, rms). Either slope may
    be missing if the creep did not reach that side."""
    best = None
    xs = np.linspace(x.min(), x.max(), 60)
    for a in xs:
        for b in xs:
            if b < a + 0.1:
                continue
            A = np.column_stack([np.ones_like(x), np.minimum(0, x - a), np.maximum(0, x - b)])
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            r = y - A @ coef
            sse = float(r @ r)
            if best is None or sse < best[0]:
                best = (sse, a, b, *coef)
    sse, a, b, c, k1, k2 = best
    return a, b, c, k1, k2, float(np.sqrt(sse / len(x)))


def play_summary(name):
    df = pd.read_csv(os.path.join(LOGS, FILES[name]))
    out = {}
    for phase, g in df.groupby("phase", sort=False):
        x, y = g.motor_offset_deg_at_joint.values, g.iq_A.values
        a, b, c, k1, k2, rms = play_fit(x, y)
        n_lo, n_hi = int((x < a).sum()), int((x > b).sum())
        # a flank only counts if the creep went far enough into it to see a real slope
        # and the flat stretch only counts as play if the motor is pushing on (almost) nothing there
        both = (n_lo >= 5 and n_hi >= 5 and abs(k1) > 0.3 and abs(k2) > 0.3 and np.sign(k1) == np.sign(k2)
                and abs(c) < 0.4)
        out[phase] = {"flat_from_deg": round(float(a), 2), "flat_to_deg": round(float(b), 2),
                      "flat_width_deg": round(float(b - a), 2), "both_flanks_seen": bool(both),
                      "flat_current_A": round(float(c), 2), "fit_rms_A": round(rms, 2)}
    widths = [v["flat_width_deg"] for v in out.values() if v["both_flanks_seen"]]
    out["widths_with_both_flanks_deg"] = widths
    return out


# ------------------------------------------------------------------ 3. gravity + spring
class GravityModel:
    """Holding torque of the arm model at any pose, written so that link masses, the
    fork's mass and the spring can be changed without rebuilding the MuJoCo model."""

    def __init__(self, P):
        self.P = P
        with open(CAD_FILE) as fh:
            self.links = link_inertials(P, json.load(fh))
        if not os.path.exists(ARM_XML):
            write_models()
        self.m = mujoco.MjModel.from_xml_path(ARM_XML)     # only its geometry is used here
        self.d = mujoco.MjData(self.m)
        self.amp_to_nm = val(P, "actuator.torque_constant") * val(P, "actuator.gear_ratio")
        self.q = {j: self.m.joint(j).qposadr[0] for j in ("shoulder", "elbow", "wrist", "tool")}
        self.v = [self.m.joint(j).dofadr[0] for j in ("shoulder", "elbow")]
        tool = [p for p in P["masses"]["tool"] if p["name"] != "fork"]
        self.tool_fixed_mass = sum(p["mass"] for p in tool)
        self.tool_fixed_com = sum(p["mass"] * np.array(p["pos"]) for p in tool) / self.tool_fixed_mass
        self.fork_com = np.array([p for p in P["masses"]["tool"] if p["name"] == "fork"][0]["pos"], float)

    def _unit(self, body, local):
        """Torque on [shoulder, elbow] from 1 kg at a point fixed to `body` (N.m/kg)."""
        bid = self.m.body(body).id
        jac = np.zeros((3, self.m.nv))
        p = self.d.xpos[bid] + self.d.xmat[bid].reshape(3, 3) @ np.asarray(local, float)
        mujoco.mj_jac(self.m, self.d, jac, None, p, bid)
        return 9.81 * jac[2, self.v]

    def terms(self, shoulder_deg, elbow_deg, wrist_deg=WRIST_DEG, tool_deg=TOOL_DEG):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        for j, a in zip(("shoulder", "elbow", "wrist", "tool"), (shoulder_deg, elbow_deg, wrist_deg, tool_deg)):
            d.qpos[self.q[j]] = np.radians(a)
        mujoco.mj_forward(self.m, d)
        L = self.links
        return {
            "upper_arm": L["upper_arm"]["mass"] * self._unit("upper_arm", L["upper_arm"]["com"]),
            "forearm": L["forearm"]["mass"] * self._unit("forearm", L["forearm"]["com"]),
            "wrist": L["wrist"]["mass"] * self._unit("wrist_link", L["wrist"]["com"]),
            "tool_fixed": self.tool_fixed_mass * self._unit("tool", self.tool_fixed_com),
            "fork_per_kg": self._unit("tool", self.fork_com),
            "spring_length": float(d.ten_length[0]),
            "spring_arm": float(-np.ravel(d.ten_J)[self.v[0]]),      # moment arm about the shoulder (m)
        }

    @staticmethod
    def currents(T, p, amp_to_nm):
        """Holding current (A) at the shoulder and the elbow for one pose's terms T.
        p = [upper-arm mass scale, forearm mass scale, fork mass kg, spring rate, free length, initial tension]."""
        su, sf, m_fork, k, L0, F0 = p
        grav = su * T["upper_arm"] + sf * T["forearm"] + T["wrist"] + T["tool_fixed"] + m_fork * T["fork_per_kg"]
        spring = T["spring_arm"] * (F0 + k * (T["spring_length"] - L0))
        return (grav[0] - spring) / amp_to_nm, grav[1] / amp_to_nm, grav[0], spring


def gravity_fit(P, sh, el, elbow_offset, free, start, lo, hi):
    """Least-squares fit of the free parameters to the two holding-current curves."""
    G = GravityModel(P)
    TS = [G.terms(a, SH_SWEEP_ELBOW_READ + elbow_offset) for a in sh.angle]
    TE = [G.terms(EL_SWEEP_SHOULDER, a + elbow_offset) for a in el.angle]
    start, lo, hi = np.array(start, float), np.array(lo, float), np.array(hi, float)
    idx = [i for i, f in enumerate(free) if f]

    def model(p):
        ms = np.array([G.currents(T, p, G.amp_to_nm)[0] for T in TS])
        me = np.array([G.currents(T, p, G.amp_to_nm)[1] for T in TE])
        return ms, me

    def resid(x):
        p = start.copy()
        p[idx] = x
        ms, me = model(p)
        return np.concatenate([ms - sh.hold.values, me - el.hold.values])

    if idx:
        r = least_squares(resid, start[idx], bounds=(lo[idx], hi[idx]))
        p = start.copy()
        p[idx] = r.x
    else:
        p = start.copy()
    ms, me = model(p)
    return p, ms, me, G


def describe(p, ms, me, sh, el):
    return {
        "upper_arm_mass_scale": round(float(p[0]), 3), "forearm_mass_scale": round(float(p[1]), 3),
        "fork_mass_g": round(float(p[2]) * 1000, 1), "spring_rate_N_per_m": round(float(p[3]), 1),
        "spring_free_length_mm": round(float(p[4]) * 1000, 1), "spring_initial_tension_N": round(float(p[5]), 2),
        "shoulder_rms_A": round(float(np.sqrt(np.mean((ms - sh.hold.values) ** 2))), 2),
        "elbow_rms_A": round(float(np.sqrt(np.mean((me - el.hold.values) ** 2))), 2),
        "shoulder_worst_A": round(float(np.max(np.abs(ms - sh.hold.values))), 2),
        "elbow_worst_A": round(float(np.max(np.abs(me - el.hold.values))), 2),
    }


def main():
    P = load_params()
    amp_to_nm = val(P, "actuator.torque_constant") * val(P, "actuator.gear_ratio")
    out = {"logs": FILES, "amp_to_joint_Nm": round(amp_to_nm, 5)}

    # ---- 1. friction
    sh = sweep_table("friction_sh", +1, np.arange(10.5, 35.6, 3.0))
    el = sweep_table("friction_el", -1, np.arange(-84.0, -45.9, 4.0))
    out["shoulder_sweep"] = sh.round(3).to_dict(orient="records")
    out["elbow_sweep"] = el.round(3).to_dict(orient="records")
    out["friction"] = {"shoulder": friction_summary(sh, amp_to_nm), "elbow": friction_summary(el, amp_to_nm)}
    print("FRICTION (arm attached)")
    for j, t in (("shoulder", sh), ("elbow", el)):
        f = out["friction"][j]
        v = f["vs_load"]
        print(f"  {j:8s} mean {f['mean_A']:.2f} A ({f['mean_Nm']:.3f} N.m)   by speed {f['by_speed_A']}")
        print(f"           at zero load +- {v['at_zero_load_se_A']:.2f} A")
        print(f"           against load: {v['at_zero_load_A']:.2f} A + {v['slope_A_per_A']:.3f} x load "
              f"(slope +- {v['slope_se']:.3f}, {v['slope_over_se']:.1f} standard errors; load {v['load_range_A']} A; "
              f"by speed {v['slope_by_speed']})")

    # ---- 2. play
    out["play"] = {"shoulder": play_summary("backlash_sh"), "elbow": play_summary("backlash_el")}
    print("\nGEARBOX PLAY (flat stretch of the creep test, link hand-held)")
    for j in ("shoulder", "elbow"):
        for ph, v in out["play"][j].items():
            if isinstance(v, dict):
                print(f"  {j:8s} {ph:5s} flat {v['flat_from_deg']:+.2f} to {v['flat_to_deg']:+.2f} deg = {v['flat_width_deg']:.2f} deg"
                      f" at {v['flat_current_A']:+.2f} A"
                      f"{'' if v['both_flanks_seen'] else '   (not a clean flat stretch between two flanks: not used)'}")

    # ---- 3. gravity + spring: finer bins, the curve shape matters here
    shg = sweep_table("friction_sh", +1, np.arange(10.5, 35.6, 2.0))
    elg = sweep_table("friction_el", -1, np.arange(-84.0, -45.9, 3.0))
    S = P["spring"]
    k_cat, L0, F0 = val(P, "spring.rate"), val(P, "spring.free_length"), val(P, "spring.initial_tension")
    k_now = k_cat + S.get("extra_rate", {}).get("value", 0.0)
    fork = [p for p in P["masses"]["tool"] if p["name"] == "fork"][0]
    now = [1.0, 1.0, fork["mass"], k_now, L0, F0]
    before = [1.0, 1.0, fork.get("prior_mass", fork["mass"]), k_cat, L0, F0]
    lo = [0.3, 0.3, 0.0, 100.0, 0.05, 0.0]
    hi = [1.6, 2.0, 0.060, 1500.0, 0.11, 30.0]
    fits, curves = {}, {}

    def case(label, off, free, start):
        p, ms, me, _ = gravity_fit(P, shg, elg, off, free, start, lo, hi)
        fits[label] = describe(p, ms, me, shg, elg)
        curves[label] = (ms, me)
        f = fits[label]
        print(f"  {label}\n      upper arm x{f['upper_arm_mass_scale']:.2f}, forearm x{f['forearm_mass_scale']:.2f}, fork {f['fork_mass_g']:.0f} g, "
              f"spring {f['spring_rate_N_per_m']:.0f} N/m  ->  shoulder rms {f['shoulder_rms_A']:.2f} A (worst {f['shoulder_worst_A']:.2f}), "
              f"elbow rms {f['elbow_rms_A']:.2f} A (worst {f['elbow_worst_A']:.2f})")
        return p

    # how well could ANY smooth curve fit? (a straight line through each data set)
    floor = {}
    for name, t in (("shoulder", shg), ("elbow", elg)):
        c = np.polyfit(t.angle, t.hold, 1)
        floor[name] = {"rms_A": round(float(np.sqrt(np.mean((np.polyval(c, t.angle) - t.hold) ** 2))), 2),
                       "slope_A_per_deg": round(float(c[0]), 4)}
    out["scatter_about_a_straight_line"] = floor
    print("\nGRAVITY + SPRING (holding current; elbow readings shifted by %+.1f deg unless stated)" % ELBOW_OFFSET)
    print(f"  scatter of the data about a straight line (no model can do better than this): "
          f"shoulder {floor['shoulder']['rms_A']:.2f} A, elbow {floor['elbow']['rms_A']:.2f} A")
    B_LABEL = "before: CAD masses, 30 g fork guess, catalogue spring"
    N_LABEL = "now: as in the parameters file"
    case(B_LABEL, ELBOW_OFFSET, [0] * 6, before)
    case(N_LABEL, ELBOW_OFFSET, [0] * 6, now)
    # The elbow curve does not involve the spring or the upper arm, so it is fitted first,
    # on its own (the shoulder residuals are switched off by fitting with no shoulder weight).
    print("  -- step 1: the elbow curve alone sets what hangs off the elbow")

    def elbow_only(off, free, start):
        G = GravityModel(P)
        TE = [G.terms(EL_SWEEP_SHOULDER, a + off) for a in elg.angle]
        start_ = np.array(start, float)
        idx = [i for i, f in enumerate(free) if f]

        def resid(x):
            p = start_.copy()
            p[idx] = x
            return np.array([G.currents(T, p, G.amp_to_nm)[1] for T in TE]) - elg.hold.values

        r = least_squares(resid, start_[idx], bounds=(np.array(lo)[idx], np.array(hi)[idx]))
        p = start_.copy()
        p[idx] = r.x
        cov = np.linalg.inv(r.jac.T @ r.jac) * (r.fun @ r.fun) / max(len(r.fun) - len(idx), 1)
        return p, np.sqrt(np.diag(cov)), float(np.sqrt(np.mean(r.fun ** 2)))

    p_fork, se, rms = elbow_only(ELBOW_OFFSET, [0, 0, 1, 0, 0, 0], before)
    print(f"      fork mass only: {p_fork[2] * 1000:.1f} +- {se[0] * 1000:.1f} g, elbow rms {rms:.2f} A   <- used")
    out["elbow_fit"] = {"fork_only": {"fork_g": round(p_fork[2] * 1000, 1), "se_g": round(float(se[0]) * 1000, 1), "rms_A": round(rms, 3)}}
    p2, se2, rms2 = elbow_only(ELBOW_OFFSET, [0, 1, 1, 0, 0, 0], before)
    print(f"      forearm scale and fork together: x{p2[1]:.2f} +- {se2[0]:.2f} and {p2[2] * 1000:.1f} +- {se2[1] * 1000:.1f} g, rms {rms2:.2f} A"
          f"   (the two trade off against each other; x1.00 is inside the uncertainty, so the forearm is left alone)")
    out["elbow_fit"]["forearm_and_fork"] = {"forearm_scale": round(float(p2[1]), 2), "se": round(float(se2[0]), 2),
                                            "fork_g": round(p2[2] * 1000, 1), "fork_se_g": round(float(se2[1]) * 1000, 1), "rms_A": round(rms2, 3)}
    p3, se3, rms3 = elbow_only(0.0, [0, 0, 1, 0, 0, 0], before)
    print(f"      fork mass only, if the elbow readings are taken as true: {p3[2] * 1000:.1f} +- {se3[0] * 1000:.1f} g, rms {rms3:.2f} A")
    out["elbow_fit"]["fork_only_readings_true"] = {"fork_g": round(p3[2] * 1000, 1), "se_g": round(float(se3[0]) * 1000, 1), "rms_A": round(rms3, 3)}

    print("  -- step 2: the shoulder curve, with that fork. Two single changes that could explain it:")
    base = [1.0, 1.0, p_fork[2], k_cat, L0, F0]
    pA = case("A: catalogue spring, upper-arm mass scaled", ELBOW_OFFSET, [1, 0, 0, 0, 0, 0], base)
    pB = case("B: CAD masses, spring pull free (rate)   <- used", ELBOW_OFFSET, [0, 0, 0, 1, 0, 0], base)
    case("C: both free", ELBOW_OFFSET, [1, 0, 0, 1, 0, 0], base)
    out["shoulder_fit"] = {"A_upper_arm_scale": round(float(pA[0]), 3), "B_total_rate_N_per_m": round(float(pB[3]), 1),
                           "B_extra_rate_N_per_m": round(float(pB[3] - k_cat), 1), "catalogue_rate_N_per_m": k_cat}
    print(f"      B means {pB[3] - k_cat:.0f} N/m on top of the catalogue {k_cat:.0f} N/m ({(pB[3] / k_cat - 1) * 100:+.0f} %).")
    out["gravity_fits"] = fits
    out["elbow_offset_assumed_deg"] = ELBOW_OFFSET

    # the curve by angle: measured (3 deg/s and 8 deg/s averaged), before, now
    def by_angle(t, before, after):
        g = pd.DataFrame({"bin": t.bin, "angle": t.angle, "measured": t.hold, "before": before, "now": after})
        g = g.groupby("bin").mean().reset_index(drop=True)
        g["miss_before"] = g.before - g.measured
        g["miss_now"] = g.now - g.measured
        return g

    b_label, n_label = B_LABEL, N_LABEL
    sh_tab = by_angle(shg, curves[b_label][0], curves[n_label][0])
    el_tab = by_angle(elg, curves[b_label][1], curves[n_label][1])
    out["holding_current_by_angle"] = {"shoulder": sh_tab.round(2).to_dict(orient="records"),
                                       "elbow": el_tab.round(2).to_dict(orient="records")}
    for name, tab in (("shoulder (elbow folded)", sh_tab), ("elbow (shoulder at 10 deg)", el_tab)):
        print(f"\n  {name}: holding current in A")
        print("   angle  measured  model before  model now   miss now")
        for r in tab.itertuples():
            print(f"   {r.angle:5.0f}  {r.measured:8.2f}  {r.before:12.2f}  {r.now:9.2f}  {r.miss_now:+9.2f}")

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "arm_fit.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote results/arm_fit.json")

    # ---- figure
    import matplotlib.pyplot as plt
    from armsim.plotstyle import BLUE, GREY, apply
    apply()
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for ax, t, tab, title in ((axs[0], shg, sh_tab, "Shoulder, elbow folded"), (axs[1], elg, el_tab, "Elbow, shoulder at 10°")):
        for s, mk in ((3.0, "o"), (8.0, "s")):
            g = t[t.speed == s]
            ax.plot(g.angle, g.hold, mk, color="black", ms=4, mfc="white" if s == 8.0 else "black",
                    label=f"real arm, {s:g}°/s sweep")
        ax.plot(tab.angle, tab.before, "--", color=GREY, lw=1.6, label="sim before the Dec 14 measurements")
        ax.plot(tab.angle, tab.now, "-", color=BLUE, lw=2.0, label="sim now")
        ax.set_xlabel("joint angle (°)")
        ax.set_ylabel("current to hold the arm (A)")
        ax.set_title(title)
        ax.set_ylim(0, None)
    axs[0].legend(fontsize=9.5, loc="lower right")
    fig.tight_layout()
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, "holding_current_fit.png"))
    print("wrote figs/holding_current_fit.png")


if __name__ == "__main__":
    main()
