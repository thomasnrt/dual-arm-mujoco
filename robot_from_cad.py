"""Build robot/robot.xml (MuJoCo) from the Creo STEP export.

    python step_parts.py cad/ass_finale_asm.stp cad/parts     (once, needs cadquery-ocp)
    python palm_face.py cad/parts
    python robot_from_cad.py

Each joint axis is the long axis of its motor. Masses come from part volume x density
(config.DENSITY / MOTOR_MASS). Joint zero = the pose of the CAD assembly.
"""
import json, os, shutil
import numpy as np
import config as RC

PARTS_DIR = "cad/parts"
OUT_DIR = "robot"

# CAD frame (mm): x = robot's left, y = up, z = forward.  World (m): x forward, y left, z up.
R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
CAD_CENTRE = np.array([200.7, 0.0, -200.7])      # waist axis on the floor, in CAD mm


def to_world(p_mm):
    return R @ (np.asarray(p_mm) - CAD_CENTRE) / 1000.0 + np.array([0, 0, RC.ROBOT_Z])


parts = json.load(open(os.path.join(PARTS_DIR, "parts.json")))
palms = json.load(open(os.path.join(PARTS_DIR, "palms.json")))
GROUP_SIDE = {"ASSEMBLAGE_BRAS_ASM": "left", "ASSEMBLAGE_BRAS2_ASM": "right"}


def mass_props(p):
    if p["part"] in ("MOTOR", "MOTEUR_TRONC"):
        m = RC.MOTOR_MASS[p["part"]]
        rho = m / (p["volume_mm3"] * 1e-9)
    else:
        rho = RC.DENSITY[p["part"]]
        m = rho * p["volume_mm3"] * 1e-9
    I = rho * 1e-15 * (R @ np.array(p["inertia_mm5"]) @ R.T)
    return m, to_world(p["com_mm"]), I


def combine(ps):
    props = [mass_props(p) for p in ps]
    M = sum(m for m, _, _ in props)
    c = sum(m * x for m, x, _ in props) / M
    I = np.zeros((3, 3))
    for m, x, Ii in props:
        d = x - c
        I += Ii + m * (d @ d * np.eye(3) - np.outer(d, d))
    return M, c, I


def motor_axis(p):
    if p["part"] == "MOTEUR_TRONC":
        return np.array([0, 0, 1.0])
    w, v = np.linalg.eigh(np.array(p["inertia_mm5"]))
    return R @ v[:, 0]                        # long axis of the motor = joint axis


# ---------------------------------------------------------------- link definitions
by_group = {}
for p in parts:
    by_group.setdefault(p["group"], []).append(p)
torso_parts = by_group["SOUS_ASS_TRONC_ASM"]
base = [p for p in torso_parts if p["part"] in ("PIECE_BASE", "MOTEUR_TRONC")]
waist_motor = next(p for p in torso_parts if p["part"] == "MOTEUR_TRONC")
torso = [p for p in torso_parts if p["part"] == "PIECE_DOF1"]

# sign convention so that the same joint angle gives mirrored poses on both arms
LEFT_SIGN = {"shoulder_pitch": np.array([0, -1, 0]), "shoulder_roll": np.array([1, 0, 0]),
             "shoulder_yaw": np.array([0, 0, 1]), "elbow": np.array([0, -1, 0])}

arms = {}
for group, side in GROUP_SIDE.items():
    ps = by_group[group]                      # order in the STEP: M1 D2 M2 D3 M3 D4 M4 D5 M5 D6
    motors = [p for p in ps if p["part"] == "MOTOR"]
    pieces = {p["part"]: p for p in ps if p["part"] != "MOTOR"}
    torso.append(motors[0])                   # shoulder pitch motor is fixed to the torso
    links = []
    for k, jname in enumerate(RC.ARM_JOINT_KINDS):
        body_parts = [pieces[f"PIECE_DOF{k + 2}"]] + ([motors[k + 1]] if k + 1 < len(motors) else [])
        links.append(dict(joint=f"{side}_{jname}_joint", anchor=to_world(motors[k]["com_mm"]),
                          axis=motor_axis(motors[k]), parts=body_parts, kind=jname))
    arms[side] = links

for side, links in arms.items():               # fix axis signs
    for L in links:
        ref = LEFT_SIGN.get(L["kind"])
        if ref is None:                       # wrist: use the left arm's measured direction
            ref = arms["left"][4]["axis"] if side == "right" else None
            if ref is not None:
                ref = np.array([-ref[0], ref[1], -ref[2]])
        elif side == "right":
            ref = np.array([-ref[0], ref[1], -ref[2]])
        if ref is not None and L["axis"] @ ref < 0:
            L["axis"] = -L["axis"]

# ---------------------------------------------------------------- write MJCF
os.makedirs(os.path.join(OUT_DIR, "meshes"), exist_ok=True)
qR = "0.5 0.5 0.5 0.5"                         # rotation CAD -> world as a quaternion (w x y z)
assets, mesh_of = [], {}
for p in parts:
    name = os.path.splitext(p["stl"])[0]
    shutil.copy(os.path.join(PARTS_DIR, p["stl"]), os.path.join(OUT_DIR, "meshes", p["stl"]))
    assets.append(f'    <mesh name="{name}" file="{p["stl"]}" scale="0.001 0.001 0.001"/>')
    mesh_of[p["idx"]] = name

COLOR = {"PIECE_BASE": "grey", "MOTEUR_TRONC": "motor", "PIECE_DOF1": "white", "MOTOR": "motor",
         "PIECE_DOF6": "plate"}


def fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


def mesh_geoms(ps, anchor, ind):
    out = []
    origin = to_world([0, 0, 0]) - anchor     # where the CAD origin sits in this body's frame
    for p in ps:
        mat = COLOR.get(p["part"], "arm")
        out.append(f'{ind}<geom type="mesh" mesh="{mesh_of[p["idx"]]}" pos="{fmt(origin)}" quat="{qR}" '
                   f'material="{mat}" class="visual"/>')
        if p["part"] not in ("PIECE_DOF6",):
            out.append(f'{ind}<geom type="mesh" mesh="{mesh_of[p["idx"]]}" pos="{fmt(origin)}" quat="{qR}" class="collision"/>')
    return out


def inertial(ps, anchor, ind):
    M, c, I = combine(ps)
    return (f'{ind}<inertial pos="{fmt(c - anchor)}" mass="{M:.5g}" '
            f'fullinertia="{I[0, 0]:.6g} {I[1, 1]:.6g} {I[2, 2]:.6g} {I[0, 1]:.6g} {I[0, 2]:.6g} {I[1, 2]:.6g}"/>')


def palm_xml(side, anchor, ind):
    group = {v: k for k, v in GROUP_SIDE.items()}[side]
    n = R @ np.array(palms[group]["normal"])
    c = to_world(palms[group]["centre_mm"])
    half_t = RC.PLATE_THICKNESS / 2
    centre = c - half_t * n                   # plate centre, behind the palm face
    z = n; x = R @ np.array(palms[group]["edge_u"]); x -= (x @ z) * z; x /= np.linalg.norm(x); y = np.cross(z, x)
    hu, hw = np.array(palms[group]["half_mm"]) / 1000.0     # pad = plate face, same edges
    tp = RC.PAD_THICKNESS / 2
    pad_c = c + tp * n                        # rubber pad on the palm face
    face = c + RC.PAD_THICKNESS * n           # contact surface = outside of the pad
    return [f'{ind}<geom name="{side}_palm_geom" type="box" pos="{fmt(centre - anchor)}" '
            f'xyaxes="{fmt(x)} {fmt(y)}" size="{hu:.4f} {hw:.4f} {half_t:.4f}" class="collision"/>',
            f'{ind}<geom name="{side}_pad" type="box" pos="{fmt(pad_c - anchor)}" '
            f'xyaxes="{fmt(x)} {fmt(y)}" size="{hu:.4f} {hw:.4f} {tp:.4f}" class="palm" mass="0"/>',
            f'{ind}<site name="{side}_palm" pos="{fmt(face - anchor)}" size="0.008" rgba="1 0.2 0.2 1" group="4"/>'], n


lines = ['<mujoco model="dual_arm_robot">',
         '  <compiler angle="radian" meshdir="meshes" inertiafromgeom="false" autolimits="true"/>',
         '  <default>',
         '    <joint damping="0.5" armature="0.02"/>',
         '    <default class="visual"><geom contype="0" conaffinity="0" group="2" density="0"/></default>',
         '    <default class="collision"><geom contype="2" conaffinity="0" group="3" density="0" rgba=".2 .6 .2 .3"/></default>',
         f'    <default class="palm"><geom contype="2" conaffinity="0" condim="4" friction="{RC.MU} 0.005 0.0001" '
         f'solref="0.004 1" group="1" material="rubber" density="0"/></default>',
         '  </default>',
         '  <asset>',
         '    <material name="grey" rgba="0.45 0.45 0.48 1"/>',
         '    <material name="white" rgba="0.85 0.85 0.88 1"/>',
         '    <material name="arm" rgba="0.95 0.65 0.15 1"/>',
         '    <material name="motor" rgba="0.12 0.12 0.12 1"/>',
         '    <material name="plate" rgba="0.55 0.35 0.75 1"/>',
         '    <material name="rubber" rgba="0.15 0.15 0.15 1"/>',
         *assets,
         '  </asset>',
         '  <worldbody>',
         '    <body name="base" pos="0 0 0">']
lines += mesh_geoms(base, np.zeros(3), "      ")
waist_anchor = to_world(waist_motor["com_mm"])
lines.append(f'      <body name="torso" pos="{fmt(waist_anchor)}">')
lines.append(f'        <joint name="waist_yaw_joint" axis="0 0 1" range="{-RC.WAIST_RANGE} {RC.WAIST_RANGE}"/>')
lines.append(inertial(torso, waist_anchor, "        "))
lines += mesh_geoms(torso, waist_anchor, "        ")
summary = {"waist_yaw_joint": dict(anchor=waist_anchor.tolist(), axis=[0, 0, 1])}
masses = {"torso": combine(torso)[0]}
palm_normals = {}
for side, links in arms.items():
    parent_anchor = waist_anchor
    ind = "        "
    closers = []
    for k, L in enumerate(links):
        ind += "  "
        lines.append(f'{ind}<body name="{side}_{L["kind"]}_link" pos="{fmt(L["anchor"] - parent_anchor)}">')
        lo, hi = RC.JOINT_RANGE[L["kind"]]
        lines.append(f'{ind}  <joint name="{L["joint"]}" axis="{fmt(L["axis"])}" range="{lo} {hi}"/>')
        lines.append(inertial(L["parts"], L["anchor"], ind + "  "))
        lines += mesh_geoms(L["parts"], L["anchor"], ind + "  ")
        if k == len(links) - 1:
            pl, n = palm_xml(side, L["anchor"], ind + "  ")
            lines += pl
            palm_normals[side] = n.tolist()
        closers.append(f"{ind}</body>")
        parent_anchor = L["anchor"]
        summary[L["joint"]] = dict(anchor=L["anchor"].tolist(), axis=L["axis"].tolist())
        masses[f"{side}_{L['kind']}_link"] = combine(L["parts"])[0]
    lines += closers[::-1]
lines += ['      </body>', '    </body>', '  </worldbody>', '</mujoco>']
open(os.path.join(OUT_DIR, "robot.xml"), "w").write("\n".join(lines) + "\n")
json.dump(dict(joints=summary, palm_normal_local=palm_normals, masses_kg=masses),
          open(os.path.join(OUT_DIR, "robot_info.json"), "w"), indent=1)
print(f"wrote {OUT_DIR}/robot.xml")
for k, v in masses.items():
    print(f"  {k:28s} {v:6.2f} kg")
