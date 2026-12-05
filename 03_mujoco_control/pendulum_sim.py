import os
import numpy as np
import matplotlib.pyplot as plt
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "pendulum.xml")

def simulate(damping, theta0_deg=60, T=5.0):
    model = mujoco.MjModel.from_xml_path(XML)
    data = mujoco.MjData(model)
    model.dof_damping[0] = damping
    data.qpos[0] = np.radians(theta0_deg)
    # 3. n_steps from T and model.opt.timestep
    n_steps = int(round(T / model.opt.timestep))
    # 4. loop: record data.time and data.qpos[0], then mj_step
    t = np.zeros(n_steps)
    theta = np.zeros(n_steps)
    
    for i in range(n_steps):
        t[i] = data.time
        theta[i] = data.qpos[0]
        mujoco.mj_step(model, data)
    # 5. return np arrays t, theta
    
    return t, theta

if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(8, 4))
    for b in [0.0, 0.5]:
        t, theta = simulate(b)
        ax.plot(t, np.rad2deg(theta), label=f"damping = {b}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("angle (deg)")
    ax.set_title("Pendulum: undamped vs damped")
    ax.axhline(0, color="gray", lw=0.5)
    ax.legend()
    fig.tight_layout()

    out = os.path.join(HERE, "..", "figs", "pendulum_damping.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", os.path.abspath(out))
    plt.show()