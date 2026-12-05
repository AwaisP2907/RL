import os
import numpy as np
import matplotlib.pyplot as plt
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "pendulum.xml")


def pd_torque(theta,theta_dot, target, kp, kd):
    return kp*(target - theta) - kd*theta_dot

def simulate_pd(kp, kd, target_deg, theta0_deg = 0, T = 5.0, damping = 0.0):
    model = mujoco.MjModel.from_xml_path(XML)
    data = mujoco.MjData(model)
    model.dof_damping[0] = damping
    data.qpos[0] = np.radians(theta0_deg)
    target = np.deg2rad(target_deg)

 
    n_steps = int(round(T / model.opt.timestep))
    
    t = np.zeros(n_steps)
    theta = np.zeros(n_steps)
    
    for i in range(n_steps):
        t[i] = data.time
        theta[i] = data.qpos[0]

        th = data.qpos[0]
        thd = data.qvel[0]
        tau = pd_torque(th, thd, target, kp, kd )
        data.qfrc_applied[0] = tau
        mujoco.mj_step(model, data)

    return t, theta

if __name__ == "__main__":
    # unit test pd_torque against the hand numbers
    tau = pd_torque(np.deg2rad(30), 2.0, 0.0, kp=20, kd=2)
    print(f"pd_torque test: {tau:.2f} (expect -14.47)")

    fig, ax = plt.subplots(figsize=(8, 4))
    for target in [45, 90]:
        t, theta = simulate_pd(kp=20, kd=2, target_deg=target)
        ax.plot(t, np.rad2deg(theta), label=f"target {target}°")
        ax.axhline(target, ls="--", lw=0.8, color="gray")
        print(f"target {target}°: final angle {np.rad2deg(theta[-1]):.1f}°")
    ax.set_xlabel("time (s)"); ax.set_ylabel("angle (deg)")
    ax.set_title("PD control, kp=20, kd=2"); ax.legend(); fig.tight_layout()

    out = os.path.join(HERE, "..", "figs", "pd_basic.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150); print("saved", os.path.abspath(out))
    plt.show()
