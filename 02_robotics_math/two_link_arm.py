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



def jacobian(theta1, theta2, L1, L2):
    s1 = np.sin(theta1)
    c1 = np.cos(theta1)
    s12 =np.sin(theta1 + theta2)
    c12 = np.cos(theta1 + theta2)

    jac = np.array([
        [(-L1*s1 - L2*s12), (-L2*s12)],
        [(L1*c1 + L2*c12), (L2*c12)]
    ])

    return jac

def ik_closed_form(x, y, L1, L2, elbow_up = True):
    c2  = (x**2 +y**2 - L1**2 - L2**2)/(2*L1*L2)
    if abs(c2) > 1:
        raise ValueError(f"target ({x}, {y}) out of reach")
    theta2 = np.arccos(c2)

    if elbow_up:
        theta2 *=-1
    theta1 = np.arctan2(y,x) - np.arctan2(L2*np.sin(theta2), L1+ L2*np.cos(theta2))

    return theta1, theta2


def ik_numerical(x, y, L1, L2, theta0, tol = 1e-6, max_iter = 100, max_step = 0.2):
    theta = np.array(theta0, dtype=float)
    for i in range(max_iter):
        e = np.array([x,y]) - np.array(fk_geometric(theta[0], theta[1], L1, L2))
        if np.linalg.norm(e) < tol:
            theta = np.arctan2(np.sin(theta), np.cos(theta))   # wrap to (-π, π]
            return theta, i
        
        delta_theta = np.linalg.solve(jacobian(theta[0], theta[1], L1, L2), e)
        if np.linalg.norm(delta_theta) > max_step:
            delta_theta = delta_theta / np.linalg.norm(delta_theta) * max_step
        theta += delta_theta
        
    raise ValueError(f"did not converge after {max_iter} iterations")



if __name__ == "__main__":
    print(np.round(fk_geometric(0, 0, 1, 1), 3))
    print(np.round(fk_geometric(np.deg2rad(90), 0, 1, 1), 3))
    print(np.round(fk_geometric(0, np.deg2rad(90), 1, 1), 3))


    for _ in range(5):
        t1, t2 = np.random.uniform(-np.pi, np.pi, 2)
        print(np.allclose(fk_geometric(t1, t2, 1, 0.7), fk_chain(t1, t2, 1, 0.7)))


    plot_arm(np.deg2rad(30), np.deg2rad(60), 1, 0.7)

    plot_workspace(1, 0.7)

    # 1. straight arm → det should be 0
    print(np.round(np.linalg.det(jacobian(0, 0, 1, 0.7)), 6))

    # 2. det matches the formula L1·L2·sin θ2 on random angles
    for _ in range(5):
        t1, t2 = np.random.uniform(-np.pi, np.pi, 2)
        print(np.isclose(np.linalg.det(jacobian(t1, t2, 1, 0.7)), 1 * 0.7 * np.sin(t2)))

    # 3. J really predicts motion: tiny joint nudge vs actual FK change
    t1, t2 = 0.3, 0.8
    dq = np.array([1e-6, 2e-6])
    before = np.array(fk_geometric(t1, t2, 1, 0.7))
    after  = np.array(fk_geometric(t1 + dq[0], t2 + dq[1], 1, 0.7))
    print(np.allclose(after - before, jacobian(t1, t2, 1, 0.7) @ dq, atol=1e-10))


    target = np.array([1.2, 0.8])
    for up in [True, False]:
        t1, t2 = ik_closed_form(*target, 1.0, 0.7, elbow_up=up)
        tip = fk_geometric(t1,t2, 1, 0.7)                 # call your fk_geometric with t1, t2
        print(up, np.degrees([t1, t2]), tip, np.allclose(tip, target))


    targets = [(1.2, 0.8), (0.5, 1.0), (-1.0, 0.6), (1.5, 0.2), (0.3, -0.9)]
    for tx, ty in targets:
        th_num, iters = ik_numerical(tx, ty, 1.0, 0.7, theta0=(0, 0.5))
        th_cf = np.array(ik_closed_form(tx, ty, 1.0, 0.7, elbow_up=False))
        tip = np.array(fk_geometric(th_num[0], th_num[1], 1.0, 0.7))
        print((tx, ty), iters, np.degrees(th_num), np.degrees(th_cf),
            np.allclose(th_num, th_cf), np.allclose(tip, [tx, ty]))