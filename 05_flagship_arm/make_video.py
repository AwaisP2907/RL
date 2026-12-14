"""
Side-by-side video: the IK + PD baseline (left) and a PPO policy (right) reaching the
same sequence of targets, starting from the same pose.

    python make_video.py                       uses models/ppo_dr_s0.zip
    python make_video.py --model ppo_nominal_s0

Writes figs/reach_side_by_side.mp4 and a smaller figs/reach_side_by_side.gif.
The video plays at twice real speed. The number under each title is the true distance
from the fork tip to the blue target ball at that moment.
"""
import argparse
import os
import shutil
import subprocess

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO

from armsim import tasks
from armsim.env import IKController, PPOController, ReachEnv
from armsim.params import ROOT

FIGS = os.path.join(ROOT, "figs")
W, H = 640, 600                 # one panel
SECONDS_PER_TARGET = 7.0
N_TARGETS = 5
SPEED = 2                       # playback speed
BLUE, DARK, GREY = (31, 95, 180), (40, 40, 40), (120, 120, 120)


def font(size, bold=False):
    try:
        return ImageFont.truetype("timesbd.ttf" if bold else "times.ttf", size)
    except OSError:
        return ImageFont.load_default()


def pick_targets(kin):
    """The first few test targets that are a comfortable distance apart (so each move fits its slot)."""
    test = tasks.test_set(kin)
    start = test[0][0]
    goals, q_prev = [], start
    for _, goal in test:
        q, _ = kin.ik(goal)
        speed = np.radians([20, 10, 10, 20])
        need = np.max(np.abs(q - q_prev[:4]) / speed)
        if 1.5 < need < SECONDS_PER_TARGET - 2.5:
            goals.append(goal)
            q_prev = q
        if len(goals) == N_TARGETS:
            break
    return start, goals


def record(controller, start, goals):
    env = ReachEnv()
    env.sim.model.geom("table").rgba[3] = 0.0
    renderer = mujoco.Renderer(env.sim.model, H, W)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = opt.geomgroup[1] = 1
    cam = mujoco.MjvCamera()                      # a closer three-quarter view than the model's own cameras
    cam.lookat[:] = [0.34, 0.10, 0.21]
    cam.distance, cam.azimuth, cam.elevation = 0.93, 222, -20
    frames, dists = [], []
    obs, _ = env.reset(options={"task": (start, goals[0]), "dynamics": (1.0, 1.0)})
    n = int(round(SECONDS_PER_TARGET / env.sim.ctrl_dt))
    for k, goal in enumerate(goals):
        obs = env.set_goal(goal)
        controller.reset(env)
        for _ in range(n):
            obs, d, _ = env.step_targets(controller.targets(env, obs))
            renderer.update_scene(env.sim.data, cam, opt)
            frames.append(renderer.render().copy())
            dists.append((k, d))
    renderer.close()
    return frames, dists


def compose(left, right, dl, dr, names):
    out = []
    f_title, f_num, f_small = font(30, True), font(26), font(19)
    for a, b, (k, da), (_, db) in zip(left, right, dl, dr):
        img = Image.fromarray(np.concatenate([a, b], axis=1))
        draw = ImageDraw.Draw(img)
        for x0, name, d in ((0, names[0], da), (W, names[1], db)):
            draw.text((x0 + 24, 18), name, font=f_title, fill=DARK)
            ok = d <= tasks.SUCCESS_TOL
            draw.text((x0 + 24, 56), f"{d * 1000:5.1f} mm from target", font=f_num, fill=BLUE if ok else GREY)
        draw.line([(W, 20), (W, H - 20)], fill=(215, 215, 215), width=2)
        draw.text((24, H - 34), f"target {k + 1} of {N_TARGETS}", font=f_small, fill=GREY)
        note = f"simulation, {SPEED}x speed, same targets and same motor limits"
        draw.text((2 * W - 24 - draw.textlength(note, font=f_small), H - 34), note, font=f_small, fill=GREY)
        out.append(np.asarray(img))
    return out


def write_mp4(frames, path, fps):
    exe = shutil.which("ffmpeg")
    if exe is None:
        print("ffmpeg not found: skipping the mp4")
        return
    h, w = frames[0].shape[:2]
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()
    print("saved", path)


def write_gif(frames, mp4, path, fps):
    """A smaller GIF for web pages: 800 px wide, 13 frames a second, 64 colours."""
    exe = shutil.which("ffmpeg")
    if exe is not None and os.path.exists(mp4):
        vf = ("fps=40/3,scale=800:-1:flags=lanczos,split[a][b];"
              "[a]palettegen=max_colors=64:stats_mode=diff[p];[b][p]paletteuse=dither=none")
        subprocess.run([exe, "-y", "-loglevel", "error", "-i", mp4, "-vf", vf, "-loop", "0", path], check=True)
    else:
        small = [np.asarray(Image.fromarray(f).resize((800, 375), Image.LANCZOS)) for f in frames[::3]]
        imageio.mimsave(path, small, duration=3000 / fps, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ppo_dr_s0")
    args = ap.parse_args()
    os.makedirs(FIGS, exist_ok=True)
    probe = ReachEnv()
    start, goals = pick_targets(probe.kin)
    ppo = PPOController(PPO.load(os.path.join(ROOT, "models", args.model), device="cpu"))
    left, dl = record(IKController(), start, goals)
    right, dr = record(ppo, start, goals)
    frames = compose(left, right, dl, dr, ("IK + PD baseline", "PPO policy"))
    fps = int(round(SPEED / probe.sim.ctrl_dt))
    mp4 = os.path.join(FIGS, "reach_side_by_side.mp4")
    write_mp4(frames, mp4, fps)
    gif = os.path.join(FIGS, "reach_side_by_side.gif")
    write_gif(frames, mp4, gif, fps)
    print("saved", gif, f"({os.path.getsize(gif) / 1e6:.1f} MB)")
    for k in range(N_TARGETS):
        a = [d for kk, d in dl if kk == k][-1] * 1000
        b = [d for kk, d in dr if kk == k][-1] * 1000
        print(f"  target {k + 1}: baseline ends {a:.1f} mm away, PPO ends {b:.1f} mm away")


if __name__ == "__main__":
    main()
