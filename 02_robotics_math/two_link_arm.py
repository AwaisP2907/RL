import os
HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
os.makedirs(FIGS, exist_ok=True)

import numpy as np

def fk_geometric(theta1, theta2, L1, L2):
    x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)
    y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)
    return x, y




from transforms import rot_z, make_T, transform_point

def fk_chain(theta1, theta2, L1, L2):
    T_01 = make_T(rot_z(theta1), [0,0,0])
    T_12 = make_T(rot_z(theta2), [L1, 0 ,0])
    T_2t = make_T(np.eye(3), [L2, 0, 0])

    T_0t = T_01 @ T_12 @ T_2t
    tip = transform_point(T_0t, [0,0,0])
    return tip[0], tip[1]



import matplotlib.pyplot as plt

def plot_arm(theta1, theta2, L1, L2):
    elbow = (L1*np.cos(theta1), L1*np.sin(theta1))
    tip = fk_geometric(theta1, theta2, L1, L2)
    plt.plot([0, elbow[0], tip[0]], [0, elbow[1], tip[1]], 'o-', lw=3)
    plt.axis('equal'); plt.grid(True)
    plt.title(f"θ1={np.rad2deg(theta1):.0f}°, θ2={np.rad2deg(theta2):.0f}°")
    plt.savefig(os.path.join(FIGS, "arm.png")); plt.show()



def plot_workspace(L1, L2, n=100):
    xs, ys = [], []
    for t1 in np.linspace( -np.pi, np.pi, n):
        for t2 in np.linspace(-np.pi, np.pi, n):
            x, y = (fk_geometric(t1, t2, L1, L2))

            xs.append(x)
            ys.append(y)
    plt.figure()
    plt.scatter(xs, ys, s=1)
    plt.axis('equal'); plt.grid(True); plt.title("Workspace")
    plt.savefig(os.path.join(FIGS, "workspace.png")); plt.show()




if __name__ == "__main__":
    print(np.round(fk_geometric(0, 0, 1, 1), 3))
    print(np.round(fk_geometric(np.deg2rad(90), 0, 1, 1), 3))
    print(np.round(fk_geometric(0, np.deg2rad(90), 1, 1), 3))


    for _ in range(5):
        t1, t2 = np.random.uniform(-np.pi, np.pi, 2)
        print(np.allclose(fk_geometric(t1, t2, 1, 0.7), fk_chain(t1, t2, 1, 0.7)))


    plot_arm(np.deg2rad(30), np.deg2rad(60), 1, 0.7)

    plot_workspace(1, 0.7)