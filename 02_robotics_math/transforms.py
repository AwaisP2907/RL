import numpy as np

def rot_z(theta):
    return np.array([[np.cos(theta), np.sin(theta)*-1, 0], [np.sin(theta), np.cos(theta), 0], [0,0,1]])



def rot_x(theta):
    return np.array(
        [
            [1, 0, 0],
            [0, np.cos(theta),-np.sin(theta) ],
            [0, np.sin(theta), np.cos(theta)]
        ]
    )




def rot_y(theta):
    return np.array(
        [
            [np.cos(theta), 0, np.sin(theta)],
            [0, 1, 0 ],
            [-np.sin(theta), 0, np.cos(theta)]
        ]
    )







def make_T(R,p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T



def transform_point (T,point):
    return (T @ np.append(point, 1))[:3]







def invert_T(T):
    R = T[:3, :3]
    p = T[:3,3]

    return make_T(R.T, -R.T@p)



if __name__ == "__main__":
    print(np.round(rot_z(np.deg2rad(90)), 3))
    print(np.round(rot_x(np.deg2rad(90)), 3))
    print(np.round(rot_y(np.deg2rad(90)), 3))

    t = np.deg2rad(90)
    A = rot_z(t) @ rot_x(t)
    B = rot_x(t) @ rot_z(t)
    print(np.round(A, 3))
    print(np.round(B, 3))
    print(np.allclose(A, B))   # should be False

    print (np.round((make_T(rot_z(np.deg2rad(90)), np.array([1, 2, 0]))), 3))

    T = make_T(rot_z(np.deg2rad(90)), np.array([1, 2, 0]))
    print(np.round(transform_point(T, np.array([1, 0, 0])), 3))

    # link 1 relative to base
    T_01 = make_T(rot_z(np.deg2rad(90)), np.array([1, 2, 0]))

    # tool relative to link 1: no rotation, 2 forward along link 1's x
    T_12 = make_T(np.eye(3), np.array([2, 0, 0]))

    # chain them: base → tool
    T_02 = T_01 @ T_12
    print(np.round(T_02, 3))

    # tool tip is the tool frame's own origin
    tip = transform_point(T_02, np.array([0, 0, 0]))
    print(np.round(tip, 3))   # expect [1, 4, 0]

    print(np.allclose(T_01 @ invert_T(T_01), np.eye(4)))           # True
    print(np.round(transform_point(invert_T(T_02), tip), 3))       # back to [0,0,0]