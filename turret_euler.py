import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# -----------------------------
# Rotation utilities (Euler angles, ZYX convention)
# R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
# Body forward axis: [1, 0, 0]
# World forward:     [cos(p)*cos(y), cos(p)*sin(y), -sin(p)]
# Gimbal lock singularity: pitch = ±90°  (cos(pitch) → 0)
# -----------------------------

def Rx(a):
    ca, sa = np.cos(a), np.sin(a)
    return np.array([[1, 0,   0  ],
                     [0, ca, -sa ],
                     [0, sa,  ca ]])

def Ry(a):
    ca, sa = np.cos(a), np.sin(a)
    return np.array([[ ca, 0, sa],
                     [  0, 1,  0],
                     [-sa, 0, ca]])

def Rz(a):
    ca, sa = np.cos(a), np.sin(a)
    return np.array([[ca, -sa, 0],
                     [sa,  ca, 0],
                     [ 0,   0, 1]])

def rot(roll, pitch, yaw):
    return Rz(yaw) @ Ry(pitch) @ Rx(roll)

def fwd_vec(roll, pitch, yaw):
    return rot(roll, pitch, yaw) @ np.array([1.0, 0.0, 0.0])

def omega_to_euler_rates(omega, roll, pitch):
    """
    ZYX kinematic equation: maps body-frame angular velocity to Euler angle rates.

        roll_dot  = wx + (wy*sin(r) + wz*cos(r)) * tan(p)
        pitch_dot = wy*cos(r) - wz*sin(r)
        yaw_dot   = (wy*sin(r) + wz*cos(r)) / cos(p)   <-- SINGULARITY

    When pitch → ±90°, cos(pitch) → 0, so yaw_dot and roll_dot → infinity.
    This is GIMBAL LOCK: roll and yaw collapse onto the same axis and any body
    rotation that would change yaw causes an unbounded spin in roll too.
    """
    sr, cr = np.sin(roll), np.cos(roll)
    sp, cp = np.sin(pitch), np.cos(pitch)
    wx, wy, wz = omega

    # Clamp cos(pitch) to avoid total numerical explosion while still showing
    # severe instability near the singularity (~89.4° before clamp kicks in)
    cp_s = np.sign(cp) * max(abs(cp), 0.01)

    roll_dot  = wx + (wy * sr + wz * cr) * (sp / cp_s)
    pitch_dot = wy * cr - wz * sr
    yaw_dot   = (wy * sr + wz * cr) / cp_s   # blows up at gimbal lock

    return np.array([roll_dot, pitch_dot, yaw_dot])

# -----------------------------
# Simulation setup
# -----------------------------
dt = 0.02
T  = 20.0
t  = np.arange(0, T, dt)

# Target path: elevation sweeps to ±86° — near the ±90° gimbal lock singularity.
# With ZYX, forward_z = -sin(pitch), so target straight up → pitch_d → -90°.
# The closer the target gets to directly above/below, the worse the instability.
elev = 0.48 * np.pi * np.sin(0.35 * t)   # ±86.4°, approaching ±90° singularity
az   = 1.2 * t
xt = np.cos(elev) * np.cos(az)
yt = np.cos(elev) * np.sin(az)
zt = np.sin(elev)

# Turret state: Euler angles and body-frame angular velocity
roll  = 0.0
pitch = 0.0
yaw   = 0.0
omega = np.zeros(3)

# Controller gains (same as quaternion script)
Kp = 6.0
Kd = 3.0

# Simple rigid-body parameters (same as quaternion script)
I = 1.0
b = 0.4

# Body forward axis
fwd_body = np.array([1.0, 0.0, 0.0])

# Storage for animation
euler_list = []
xt_list, yt_list, zt_list = [], [], []

# -----------------------------
# Pre-simulate
# -----------------------------
for i in range(len(t)):
    target = np.array([xt[i], yt[i], zt[i]])
    d = target / np.linalg.norm(target)

    # Current forward in world
    fwd_world = fwd_vec(roll, pitch, yaw)

    # Orientation error: cross product gives the shortest-arc axis·angle error
    eR_world = np.cross(fwd_world, d)

    # Rotate error into body frame for the torque computation
    R = rot(roll, pitch, yaw)
    eR_body = R.T @ eR_world

    # PD control in body frame (same structure as quaternion script)
    tau = Kp * eR_body - Kd * omega

    # Rigid-body dynamics: I*omega_dot + b*omega = tau
    omega_dot = (tau - b * omega) / I
    omega = omega + omega_dot * dt

    # Euler kinematics: omega → Euler angle rates
    # Near pitch = ±90° this becomes numerically explosive (gimbal lock)
    euler_rates = omega_to_euler_rates(omega, roll, pitch)
    roll  += euler_rates[0] * dt
    pitch += euler_rates[1] * dt
    yaw   += euler_rates[2] * dt

    # Wrap yaw and roll to [-pi, pi]; do not wrap pitch (range stays near [-pi/2, pi/2])
    roll = (roll + np.pi) % (2 * np.pi) - np.pi
    yaw  = (yaw  + np.pi) % (2 * np.pi) - np.pi

    euler_list.append((roll, pitch, yaw))
    xt_list.append(target[0])
    yt_list.append(target[1])
    zt_list.append(target[2])

# -----------------------------
# Animation
# -----------------------------
fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(111, projection="3d")
ax.set_title("3DOF Euler Angle Turret — Gimbal Lock Demo")
ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)
ax.set_zlim(-2, 2)
ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")

(target_pt,) = ax.plot([], [], [], "ro", ms=6, label="Target")
(turret_ray,) = ax.plot([], [], [], "g-", lw=2, label="Turret forward")

# Reference sphere (same as original)
u = np.linspace(0, 2 * np.pi, 24)
v = np.linspace(0, np.pi, 12)
xs = 1.2 * np.outer(np.cos(u), np.sin(v))
ys = 1.2 * np.outer(np.sin(u), np.sin(v))
zs = 1.2 * np.outer(np.ones_like(u), np.cos(v))
ax.plot_wireframe(xs, ys, zs, color="gray", alpha=0.15)

ax.legend(loc="upper left")

# Text annotation to flag gimbal lock episodes
warning_text = ax.text2D(
    0.5, 0.95, "", transform=ax.transAxes,
    ha="center", va="top", color="red", fontsize=10, fontweight="bold"
)

def update(i):
    # Target
    x, y, z = xt_list[i], yt_list[i], zt_list[i]
    target_pt.set_data([x], [y])
    target_pt.set_3d_properties([z])

    # Turret forward from Euler angles
    r, p, yw = euler_list[i]
    fwd = fwd_vec(r, p, yw)
    L = 1.5
    xr, yr, zr = (L * fwd).tolist()
    turret_ray.set_data([0, xr], [0, yr])
    turret_ray.set_3d_properties([0, zr])

    # Warn when close to the singularity (|cos(pitch)| < 0.15 → |pitch| > ~81°)
    if abs(np.cos(p)) < 0.15:
        warning_text.set_text(f"GIMBAL LOCK  pitch={np.degrees(p):.1f}°")
    else:
        warning_text.set_text(f"pitch = {np.degrees(p):.1f}°")

    return target_pt, turret_ray, warning_text

anim = FuncAnimation(fig, update, frames=len(t), interval=30, blit=True)
anim.save("euler_3dof_gimbal_lock.gif", writer=PillowWriter(fps=30))
plt.close(fig)
print("Saved animation: euler_3dof_gimbal_lock.gif")
