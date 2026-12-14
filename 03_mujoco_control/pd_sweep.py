import os
import numpy as np
import matplotlib.pyplot as plt
from pd_control import simulate_pd

HERE = os.path.dirname(os.path.abspath(__file__))
I_ROD = 1/3

def overshoot(theta, theta0):
    """% past the final value, relative to the size of the move."""
    final = theta[-1]        # last value of theta
    peak = np.max(theta)           # highest value of theta
    return (peak - final) / (final - theta0) * 100

def settling_time(t, theta, theta0, band=0.02):
    """Last time theta is outside ±band*move of the final value."""
    final = theta[-1]
    tol = band * abs(final - theta0)
    outside = np.where(np.abs(theta-final)> tol)[0]   # indices where |theta - final| > tol
    if len(outside) == 0:
        return 0.0
    return t[outside[-1]]                # t at the LAST outside index

    




if __name__ == "__main__":
    KPS = [10, 20, 50, 100]
    KDS = [0.5, 2, 5, 10]
    TARGET = 45

    fig, axes = plt.subplots(len(KPS), len(KDS), figsize=(14, 10),
                             sharex=True, sharey=True)

    for r, kp in enumerate(KPS):
        for c, kd in enumerate(KDS):
            # YOU: run simulate_pd, compute os_pct, ts, and zeta
            t, th = simulate_pd(kp, kd, TARGET)
            os_pct = overshoot(th, 0)
            ts = settling_time(t, th, 0)
            zeta = kd / (2 * np.sqrt(kp * I_ROD))  # damping ratio

            ax = axes[r, c]
            ax.plot(t, np.rad2deg(th))
            ax.axhline(TARGET, ls="--", lw=0.8, color="gray")
            ax.set_title(f"Kp={kp}, Kd={kd}\nOS={os_pct:.0f}%  ts={ts:.2f}s  ζ={zeta:.2f}",
                         fontsize=8)
            print(f"Kp={kp:>4} Kd={kd:>4}  OS={os_pct:5.1f}%  ts={ts:.2f}s  "
                  f"zeta={zeta:.2f}  final={np.rad2deg(th[-1]):.1f}°")

    for ax in axes[-1, :]: ax.set_xlabel("time (s)")
    for ax in axes[:, 0]:  ax.set_ylabel("angle (deg)")
    fig.suptitle(f"PD sweep on MuJoCo pendulum, target {TARGET}°")
    fig.tight_layout()

    out = os.path.join(HERE, "..", "figs", "pd_sweep.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", os.path.abspath(out))
    plt.show()