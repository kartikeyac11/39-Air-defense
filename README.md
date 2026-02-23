# 39 - Air Defense Turret

## Overview
**3D gimbal/turret control system** with quaternion and Euler angle representations. Models the kinematics and inverse dynamics of a pan-tilt turret tracking a moving target, comparing gimbal-lock-prone Euler angle methods against robust quaternion-based control.

## Files
| File | Description |
|------|-------------|
| `turret.py` | Quaternion-based 3D turret control |
| `turret_euler.py` | Euler angle turret model (gimbal lock analysis) |
| `air_defense_turret.tex` | Full LaTeX documentation (~62 KB) |
| `air_defense.pdf` | Compiled documentation (~467 KB) |

## Output Figures
| File | Description |
|------|-------------|
| `angles.png` | Pan and tilt angle trajectories over time |
| `error.png` | Tracking error (angle deviation from target) |
| `Figure_1.png` | Overview figure |
| `pan_tilt_angles.png` | Pan/tilt angle time series |
| `pan_tilt_angles_wrapped.png` | Phase-wrapped angle representation |
| `pan_tilt_error.png` | Pan/tilt tracking error |
| `pan_tilt_error_wrapped.png` | Wrapped tracking error |

## Animations
| File | Description |
|------|-------------|
| `euler_3dof_gimbal_lock.gif` | Gimbal lock demonstration with Euler angles |
| `pan_tilt_tracking.gif` | Pan-tilt turret tracking a moving target |
| `quat_3dof_tracking.gif` | Quaternion-based 3DOF tracking |
| `quat_3dof_tracking_ff.gif` | Quaternion tracking with feedforward control |
| `turret_inverse_dynamics_fast.gif` | Inverse dynamics turret animation (fast version) |
| `turret_tracking.gif` | Full turret tracking animation |

## Method

### Quaternion Representation (`turret.py`)
Quaternions `q = (w, x, y, z)` avoid gimbal lock by representing rotations in 4D:
- **Quaternion normalization**: ensures unit quaternion constraint `‖q‖ = 1`
- **Quaternion multiplication**: `q_mul(q1, q2)` for composing rotations
- **Axis-angle → quaternion**: converts axis-angle parameterization to quaternion
- **Two-vector → quaternion**: finds quaternion aligning one direction vector to another

### Euler Angle Representation (`turret_euler.py`)
Three sequential rotations (roll, pitch, yaw):
- **Gimbal lock analysis**: identifies configurations where a rotational degree of freedom is lost
- **Pan-tilt mechanics**: explicit pan and tilt angle computation from target bearing
- **Error tracking**: angle difference between current pointing and target direction

### Control System
| Mode | Description |
|------|-------------|
| Pan-tilt tracking | Standard 2-axis gimbal tracking |
| 3DOF tracking | Full 3-degree-of-freedom quaternion control |
| Feedforward (FF) | Anticipates target motion to reduce lag |
| Inverse dynamics | Computes required torques from desired trajectory |

## Physics
- Rigid body kinematics for gimbal systems
- Quaternion-based rotation composition
- Euler angle singularities (gimbal lock at 90° pitch)
- Target tracking with error feedback
- Feedforward control for trajectory anticipation

## Dependencies
- `numpy`
- `matplotlib`
- `scipy`

## Usage
```bash
python turret.py        # Quaternion-based turret control
python turret_euler.py  # Euler angle model with gimbal lock analysis
```
