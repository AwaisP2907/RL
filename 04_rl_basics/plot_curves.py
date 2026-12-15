import os, glob
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs", "ppo_pendulum")
OUT = os.path.join(HERE, "..", "figs", "ppo_pendulum_curves.png")

def load_curve(run_dir, tag="rollout/ep_rew_mean"):
    ea = EventAccumulator(run_dir)
    ea.Reload()
    events = ea.Scalars(tag)
    return np.array([e.step for e in events]), np.array([e.value for e in events])

groups = {
    "lr 1e-3":  sorted(glob.glob(os.path.join(RUNS, "seed*_*"))),
    "lr 3e-4":  sorted(glob.glob(os.path.join(RUNS, "lr0.0003_seed*_*"))),
}

fig, axes = plt.subplots(1, len(groups), figsize=(12, 4), sharey=True)
for ax, (name, dirs) in zip(axes, groups.items()):
    for d in dirs:
        steps, vals = load_curve(d)
        ax.plot(steps, vals, label=os.path.basename(d))
    ax.axhline(-200, ls="--", lw=0.8, color="gray")   # "solved" reference
    ax.set_title(f"PPO on Pendulum-v1, {name}")
    ax.set_xlabel("environment steps")
    ax.legend(fontsize=8)
axes[0].set_ylabel("episode return (ep_rew_mean)")
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150)
print("saved", os.path.abspath(OUT))
plt.show()