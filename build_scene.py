"""Build scene.xml: the CAD robot on its pedestal, two tables, the box and 11 torque motors.

    python build_scene.py
    python -m mujoco.viewer --mjcf=scene.xml
"""
import numpy as np
import config as C


def table_xml(name, angle):
    r_mid = 0.5 * (C.TABLE_NEAR + C.TABLE_FAR)
    half_r = 0.5 * (C.TABLE_FAR - C.TABLE_NEAR)
    hw = C.TABLE_HALF_WIDTH
    cx, cy = C.WAIST_AXIS_XY + r_mid * np.array([np.cos(angle), np.sin(angle)])
    top_t, leg = 0.015, 0.02
    hz = (C.TABLE_TOP - 2 * top_t) / 2
    out = (f'    <body name="{name}" pos="{cx:.4f} {cy:.4f} 0" euler="0 0 {angle:.6f}">\n'
           f'      <geom name="{name}_top" type="box" pos="0 0 {C.TABLE_TOP - top_t:.4f}" '
           f'size="{half_r:.3f} {hw:.3f} {top_t}" material="table" contype="1" conaffinity="3"/>\n')
    for sx in (-1, 1):
        for sy in (-1, 1):
            out += (f'      <geom type="box" pos="{sx * (half_r - 0.03):.4f} {sy * (hw - 0.03):.4f} {hz:.4f}" '
                    f'size="{leg} {leg} {hz:.4f}" material="leg" contype="1" conaffinity="3"/>\n')
    return out + '    </body>\n'


def build():
    xml = open(C.ROBOT_XML).read()
    xml = xml.replace('meshdir="meshes"', 'meshdir="robot/meshes"')
    xml = xml.replace('<default>', f'<option integrator="implicitfast" timestep="{C.SIM_DT}" cone="elliptic" '
                      f'impratio="50" noslip_iterations="30"/>\n'
                      f'  <visual><global offwidth="{C.VIDEO_SIZE[0]}" offheight="{C.VIDEO_SIZE[1]}" azimuth="-140" elevation="-20"/>'
                      f'<headlight diffuse="0.5 0.5 0.5" ambient="0.25 0.25 0.25"/></visual>\n  <default>', 1)
    xml = xml.replace('<asset>', '<asset>\n'
                      '    <texture name="grid" type="2d" builtin="checker" rgb1="0.22 0.3 0.4" rgb2="0.15 0.22 0.3" width="300" height="300" mark="edge" markrgb="0.7 0.7 0.7"/>\n'
                      '    <material name="floor" texture="grid" texrepeat="1.6 1.6" texuniform="true" reflectance="0.1"/>\n'
                      '    <material name="table" rgba="0.55 0.42 0.30 1"/>\n'
                      '    <material name="leg" rgba="0.30 0.22 0.15 1"/>\n'
                      '    <material name="cardboard" rgba="0.80 0.55 0.25 1"/>\n'
                      '    <material name="pedestal" rgba="0.3 0.3 0.32 1"/>', 1)
    box_xy = C.WAIST_AXIS_XY + np.array([C.BOX_RADIUS, 0.0])
    world = ('    <light pos="1 -1 3" dir="-0.3 0.3 -1" directional="true" diffuse="0.6 0.6 0.6"/>\n'
             '    <geom name="floor" type="plane" size="0 0 0.05" material="floor"/>\n'
             f'    <geom name="pedestal" type="cylinder" pos="0 0 {C.ROBOT_Z / 2:.4f}" size="0.17 {C.ROBOT_Z / 2:.4f}" '
             'material="pedestal" contype="0" conaffinity="0"/>\n'
             + table_xml("table_a", 0.0) + table_xml("table_b", C.PLACE_ANGLE) +
             f'    <body name="box" pos="{box_xy[0]:.4f} {box_xy[1]:.4f} {C.BOX_Z_TABLE + 0.001:.4f}">\n'
             '      <freejoint name="box_free"/>\n'
             f'      <inertial pos="0 0 0" mass="{C.BOX_MASS}" diaginertia="{C.BOX_MASS * (2 * C.BOX_HALF) ** 2 / 6:.5f} '
             f'{C.BOX_MASS * (2 * C.BOX_HALF) ** 2 / 6:.5f} {C.BOX_MASS * (2 * C.BOX_HALF) ** 2 / 6:.5f}"/>\n'
             f'      <geom name="box_geom" type="box" size="{C.BOX_HALF} {C.BOX_HALF} {C.BOX_HALF}" mass="{C.BOX_MASS}" '
             f'material="cardboard" contype="1" conaffinity="3" condim="4" friction="{C.MU} 0.005 0.0001"/>\n'
             '    </body>\n')
    xml = xml.replace('  </worldbody>', world + '  </worldbody>', 1)
    acts = []
    for j in C.ACTUATED:
        kind = j.split("_", 1)[1].replace("_joint", "")
        lim = C.MOTOR_TORQUE["waist"] if j == C.WAIST else C.JOINT_TORQUE.get(kind, C.MOTOR_TORQUE["arm"])
        acts.append(f'    <motor name="{j}_motor" joint="{j}" ctrlrange="{-lim} {lim}"/>')
    xml = xml.replace('</mujoco>', '  <actuator>\n' + '\n'.join(acts) + '\n  </actuator>\n</mujoco>')
    open(C.SCENE_XML, "w").write(xml)


if __name__ == "__main__":
    import mujoco
    build()
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    print(f"wrote {C.SCENE_XML}: {m.njnt} joints, {m.nu} motors, robot mass "
          f"{m.body_subtreemass[m.body('base').id]:.1f} kg")
