import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def q_normalize(q):
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / n


def q_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def q_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def axis_angle_to_q(axis, angle):
    axis_n = np.linalg.norm(axis)
    if axis_n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    axis = axis / axis_n
    half = 0.5 * angle
    return np.array(
        [np.cos(half), axis[0] * np.sin(half), axis[1] * np.sin(half), axis[2] * np.sin(half)],
        dtype=float,
    )


def q_from_two_vectors(a, b):
    a_n = np.linalg.norm(a)
    b_n = np.linalg.norm(b)
    if a_n < 1e-12 or b_n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    a = a / a_n
    b = b / b_n
    c = np.clip(np.dot(a, b), -1.0, 1.0)

    if c < -0.999999:
        axis = np.array([1.0, 0.0, 0.0], dtype=float)
        if abs(a[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0], dtype=float)
        axis = np.cross(a, axis)
        axis = axis / np.linalg.norm(axis)
        return axis_angle_to_q(axis, np.pi)

    v = np.cross(a, b)
    s = np.sqrt((1.0 + c) * 2.0)
    q = np.array([0.5 * s, v[0] / s, v[1] / s, v[2] / s], dtype=float)
    return q_normalize(q)


def rotate_vec_by_q(v, q):
    qv = np.array([0.0, v[0], v[1], v[2]], dtype=float)
    return q_mul(q_mul(q, qv), q_conj(q))[1:]


dt = 0.02
T = 20.0
t = np.arange(0.0, T, dt)


def lorenz_derivative(p, sigma=10.0, rho=28.0, beta_l=8.0 / 3.0):
    x, y, z = p
    return np.array(
        [
            sigma * (y - x),
            x * (rho - z) - y,
            x * y - beta_l * z,
        ],
        dtype=float,
    )


def lorenz_rk4_step(p, h):
    k1 = lorenz_derivative(p)
    k2 = lorenz_derivative(p + 0.5 * h * k1)
    k3 = lorenz_derivative(p + 0.5 * h * k2)
    k4 = lorenz_derivative(p + h * k3)
    return p + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


n_steps = len(t)
burn_in = 2500
lorenz_state = np.array([0.21, 0.19, 24.0], dtype=float)
lorenz_points = np.zeros((n_steps + burn_in, 3), dtype=float)

for i in range(n_steps + burn_in):
    lorenz_state = lorenz_rk4_step(lorenz_state, dt)
    lorenz_points[i] = lorenz_state

chaotic_xyz = lorenz_points[burn_in:]
chaotic_xyz = chaotic_xyz - np.mean(chaotic_xyz, axis=0, keepdims=True)

peak = np.max(np.abs(chaotic_xyz), axis=0)
peak[peak < 1e-12] = 1.0
chaotic_xyz = chaotic_xyz / peak

radius = 1.0 + 0.4 * np.sin(3.7 * t + 0.8 * np.sin(5.1 * t))
targets = 1.4 * chaotic_xyz * radius[:, None]

q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
w = np.zeros(3, dtype=float)

Kp = 12.0
Kd = 5.0

I = 1.0
b = 0.4

tau_max = 15.0

alpha = 0.6
beta = 0.2

fwd_body = np.array([1.0, 0.0, 0.0], dtype=float)

first_target = targets[0]
first_dir = first_target / np.linalg.norm(first_target)
d_hat = first_dir.copy()
w_hat = np.zeros(3, dtype=float)
w_hat_prev = w_hat.copy()

q_list = []
xt_list, yt_list, zt_list = [], [], []
pointing_error_list = []
w_norm_list = []
saturation_count = 0

for i in range(len(t)):
    target = targets[i]
    z = target / np.linalg.norm(target)

    d_pred = d_hat + w_hat * dt
    w_pred = w_hat
    r = z - d_pred

    d_hat = d_pred + alpha * r
    d_hat = d_hat / np.linalg.norm(d_hat)
    w_hat = w_pred + (beta / dt) * r

    alpha_hat = (w_hat - w_hat_prev) / dt
    w_hat_prev = w_hat.copy()

    tau_ff = I * alpha_hat + b * w_hat

    fwd_world = rotate_vec_by_q(fwd_body, q)
    q_err = q_from_two_vectors(fwd_world, d_hat)
    if q_err[0] < 0.0:
        q_err = -q_err
    eR = 2.0 * q_err[1:]

    tau_pd = Kp * eR - Kd * w
    tau = tau_pd + tau_ff

    tau_norm = np.linalg.norm(tau)
    if tau_norm > tau_max:
        tau = tau_max * tau / tau_norm
        saturation_count += 1

    w_dot = (tau - b * w) / I
    w = w + w_dot * dt

    w_quat = np.array([0.0, w[0], w[1], w[2]], dtype=float)
    q_dot = 0.5 * q_mul(w_quat, q)
    q = q + q_dot * dt
    q = q_normalize(q)

    fwd_after = rotate_vec_by_q(fwd_body, q)
    err_cos = np.clip(np.dot(fwd_after, z), -1.0, 1.0)
    err_angle = np.arccos(err_cos)

    q_list.append(q.copy())
    xt_list.append(target[0])
    yt_list.append(target[1])
    zt_list.append(target[2])
    pointing_error_list.append(err_angle)
    w_norm_list.append(np.linalg.norm(w))

rms_pointing_error = np.sqrt(np.mean(np.square(pointing_error_list)))
max_w = np.max(w_norm_list)

print(f"RMS pointing error (rad): {rms_pointing_error:.6f}")
print(f"Max |w| (rad/s): {max_w:.6f}")
print(f"Torque saturation events: {saturation_count}")

L = 1.5
tip_xyz = np.array([L * rotate_vec_by_q(fwd_body, qi) for qi in q_list], dtype=float)
tip_x = tip_xyz[:, 0]
tip_y = tip_xyz[:, 1]
tip_z = tip_xyz[:, 2]

fig = plt.figure(figsize=(7, 9))
ax = fig.add_subplot(211, projection="3d")
ax.set_title("3DOF Quaternion Turret Tracking (Inverse Dynamics Fast)")
ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)
ax.set_zlim(-2, 2)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

(target_pt,) = ax.plot([], [], [], "ro", ms=6, label="Target")
(turret_ray,) = ax.plot([], [], [], "g-", lw=2, label="Turret forward")

u = np.linspace(0, 2 * np.pi, 24)
v = np.linspace(0, np.pi, 12)
xs = 1.2 * np.outer(np.cos(u), np.sin(v))
ys = 1.2 * np.outer(np.sin(u), np.sin(v))
zs = 1.2 * np.outer(np.ones_like(u), np.cos(v))
ax.plot_wireframe(xs, ys, zs, color="gray", alpha=0.15)

ax.legend(loc="upper left")

ax_traj = fig.add_subplot(212)
ax_traj.set_title("Target and Turret Tip Trajectories (XY Projection)")
ax_traj.set_xlabel("X")
ax_traj.set_ylabel("Y")
ax_traj.grid(True, alpha=0.3)
ax_traj.set_aspect("equal", adjustable="box")

xy_stack = np.column_stack((xt_list, yt_list, tip_x, tip_y))
xy_min = np.min(xy_stack, axis=0)
xy_max = np.max(xy_stack, axis=0)
xy_margin = 0.2
x_min = min(xy_min[0], xy_min[2]) - xy_margin
x_max = max(xy_max[0], xy_max[2]) + xy_margin
y_min = min(xy_min[1], xy_min[3]) - xy_margin
y_max = max(xy_max[1], xy_max[3]) + xy_margin
ax_traj.set_xlim(x_min, x_max)
ax_traj.set_ylim(y_min, y_max)

ax_traj.plot(xt_list, yt_list, "r-", alpha=0.35, lw=1.2, label="Target path")
ax_traj.plot(tip_x, tip_y, "g-", alpha=0.35, lw=1.2, label="Turret tip path")
(target_xy_pt,) = ax_traj.plot([], [], "ro", ms=5, label="Target now")
(turret_xy_pt,) = ax_traj.plot([], [], "go", ms=5, label="Turret tip now")
ax_traj.legend(loc="upper right")


def update(i):
    x, y, z = xt_list[i], yt_list[i], zt_list[i]
    target_pt.set_data([x], [y])
    target_pt.set_3d_properties([z])

    xr = tip_x[i]
    yr = tip_y[i]
    zr = tip_z[i]

    turret_ray.set_data([0, xr], [0, yr])
    turret_ray.set_3d_properties([0, zr])

    target_xy_pt.set_data([x], [y])
    turret_xy_pt.set_data([xr], [yr])

    return target_pt, turret_ray, target_xy_pt, turret_xy_pt


anim = FuncAnimation(fig, update, frames=len(t), interval=30, blit=True)
anim.save("turret_inverse_dynamics_fast.gif", writer=PillowWriter(fps=30))
plt.close(fig)

print("Saved animation: turret_inverse_dynamics_fast.gif")
