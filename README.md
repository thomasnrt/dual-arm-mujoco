# Dual-arm box transfer in MuJoCo

![Simulation of the task](docs/task.gif)

An 11-DOF upper-body robot (waist yaw and two 5-DOF arms), built from our CAD, picks up a 5 kg box
between two flat plates, lifts it, turns 90° at the waist and places it on a second table.
The box is held by friction only. In simulation it is placed 0.4 mm from its target with no slip
beyond 3 mm.

## Key results

From a run of this version with the default settings: 48 N·m placeholder torque limit on every arm
joint, 100 N·m on the waist, 62 N squeeze per plate, friction coefficient 0.5.

| | |
|---|---|
| Placement error on the second table | 0.4 mm |
| Normal force per plate while carrying | 65 to 68 N (at least 49 N needed) |
| Peak friction use | 0.78 (1.0 means slipping) |
| Box slip in the grip / tilt | 3.0 mm / 0.7° |
| Joint tracking error | 0.56° max |
| Collisions with the tables | none |

| Joint | Peak torque | Limit used |
|---|---|---|
| Waist yaw | 2.8 N·m | 100 N·m |
| Shoulder pitch | 21.3 N·m | 48 N·m |
| Shoulder roll | 28.2 N·m | 48 N·m |
| Shoulder yaw | 21.2 N·m | 48 N·m |
| Elbow | 11.2 N·m | 48 N·m |
| Wrist | 5.6 N·m | 48 N·m |

The shoulder roll is the most loaded joint, because it carries the squeeze rather than the box weight.
Our static hand calculation gave 27.0 N·m for it. While the box is carried, the simulated torques stay
within 1.2 N·m RMS of the static model, so dynamic effects are small for this task.

![Joint torques](docs/joint_torques.png)

## How it works

**From CAD to MuJoCo.** The Creo assembly is exported as STEP and split into one mesh per part
with OpenCASCADE. Masses come from the part volumes (solid PLA assumed) plus the motor masses.
Each joint axis is the long axis of its motor in the assembly.

**Inverse kinematics.** Each arm has 5 joints, so the IK controls 5 quantities: the palm position (3)
and the palm normal (2). The rotation of the palm about its normal is left free, which a flat squeeze
grasp allows. It is solved numerically with bounded least squares on the MuJoCo Jacobian.
While carrying, the IK also keeps the forearm direction fixed so the box stays level. With 5 DOF
this couples height and reach: lifting the box 7 cm moves it 5.2 cm away from the robot.

**Grip by friction.** The box is a free body with no attachment to the hands. It only stays up if
the friction from both plates carries its weight: 2 μ N ≥ m g, so N ≥ 49 N per plate.
Contacts use elliptic friction cones.

**Controller.** Each joint is torque controlled:

```
tau = Kp (q_des - q) + Kd (qd_des - qd) + bias(q, qd) + sum_i J_i^T F_i
F_i = S n_i + w (m g / 2) z
```

The bias term is gravity and Coriolis of the robot. The last term is the statics of the grasp used as
feed-forward: S is the squeeze force along the palm normal n_i, and w ramps from 0 to 1 so each hand
takes half the box weight before lift-off. The PD part only corrects small errors. Torques are clipped
to the motor limits.

**Task.** settle, approach, close, squeeze, lift, turn, lower, release, open, withdraw (16.4 s),
with quintic time scaling between poses.

## A problem we hit

In the first runs the box touched the wrist before the plate. The simulation showed that the fork
holding the plate sticks out about 4 mm past the plate face, so the box was pushed by the edge of the wrist
instead of the flat plate. We added a rubber pad on each plate (15 mm in the final design). It moves
the contact surface past the fork and gives the friction the grip relies on. The pad went back into
the CAD.

## Known limits

- **Shoulder roll above its rating.** It needs 28.2 N·m, and its motor is rated 25 N·m
  continuous. Limited to 25 N·m (`JOINT_TORQUE = {"shoulder_roll": 25.0}` in `config.py`),
  it saturates for 4.8 s during the carry. The task still works, but with less margin:
  the grip drops to 60 N, friction use rises to 0.86 and the placement error to 2.1 mm.
  A stronger motor or a gear reduction would fix it.
- **Placeholder motor limits.** Apart from the shoulder roll rating, the limits are placeholders.
  Motors are ideal torque sources with no gearbox friction, backlash or motor dynamics.
- **Assumed masses.** Parts are modelled as solid PLA, not the final material.
- **Fixed layout.** The box position was chosen for this table layout with a reach study. The base is
  fixed and the robot ends facing the second table.
- **Simulation only.** Nothing here was tested on hardware.

## How to run

Tested on Linux with Python 3.13, MuJoCo 4.2, NumPy 2.6 and SciPy 1.18.

> The CAD files (`cad/`, `robot/`, `scene.xml`) are not in the repository yet, and the simulation
> needs them to run.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python simulate.py              # runs the task, saves results/log.npz and results/task.mp4
python check_results.py         # prints torques, grip forces, slip and placement error
python plot_results.py          # saves the figures in results/
python simulate.py --view       # interactive MuJoCo viewer
```

`python simulate.py --no-video` runs in under a second. On a machine without a screen, the video
needs `MUJOCO_GL=egl`. All parameters are in `config.py`; after changing one, run
`python build_scene.py` before simulating again.

To rebuild the robot model from the STEP file (needs `pip install cadquery-ocp`):

```bash
python step_parts.py cad/ass_finale_asm.stp cad/parts
python palm_face.py cad/parts
python robot_from_cad.py
python build_scene.py
```

| File | Content |
|---|---|
| `config.py` | All parameters |
| `step_parts.py`, `palm_face.py`, `robot_from_cad.py` | STEP to MuJoCo robot model |
| `build_scene.py` | Robot, tables, box and motors in one scene |
| `kinematics.py` | Forward and inverse kinematics |
| `trajectory.py` | Task plan and joint trajectories |
| `simulate.py` | Controller and simulation |
| `check_results.py`, `plot_results.py` | Results and figures |
| `render_frames.py` | Still frames of the task |
| `reach_study.py` | Reach and static torques over a grid of box positions |

## My role and credits

Group project for a robotics course at NTUST (Taiwan), fall 2026. I built the simulation: the CAD
import, the kinematics, the controller, the task and the analysis.

- CAD: Anthony Ehrsam and Martin Dandoy
- Mathematical model: Constantin Prittwitz

The code was written with help from an AI assistant (Claude). I defined the task, ran the simulations
and checked the results.

## License

The code is released under the MIT License (see `LICENSE`). The CAD model belongs to the project team
and is not covered by this license.
