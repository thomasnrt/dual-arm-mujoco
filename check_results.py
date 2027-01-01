"""Print the key numbers of a simulation run (results/log.npz).

    python check_results.py
"""
import numpy as np
import mujoco
import config as C

CARRY = ["lift", "turn", "lower"]


def main(path="results/log.npz"):
    L = np.load(path)
    t, ph = L["t"], L["phase"]
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    lim = np.array([m.actuator_ctrlrange[m.actuator(f"{j}_motor").id, 1] for j in C.ACTUATED])

    print("Peak joint torque (% of motor limit):")
    peak = np.abs(L["tau"]).max(0)
    for j, pk, l in zip(C.ACTUATED, peak, lim):
        print(f"  {j:28s} {pk:5.1f} / {l:4.0f} N m  {100 * pk / l:4.0f} %")
    print(f"  saturated samples: {(np.abs(L['tau_unclipped']) > lim + 1e-9).sum()}")

    held = np.isin(ph, CARRY)
    for s, name in (("r", "right"), ("l", "left")):
        fn, ft = L[f"fn_{s}"][held], L[f"ft_{s}"][held]
        print(f"{name:5s} palm while carrying: normal force {fn.min():5.1f} .. {fn.max():5.1f} N "
              f"(need >= {C.N_MIN:.0f} N), peak friction use {np.max(ft / (C.MU * np.maximum(fn, 1e-6))):.2f}")

    # slip of the box inside the grip, measured in the torso frame
    psi = L["q"][:, 0]
    rel = L["box_pos"] - (L["palm_r"] + L["palm_l"]) / 2
    c, s = np.cos(-psi), np.sin(-psi)
    rel_t = np.stack([c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1], rel[:, 2]], 1)
    i0 = np.where(ph == "lift")[0][0]
    slip = np.abs(rel_t[held] - rel_t[i0]).max(0) * 1000
    print(f"box slip in the grip while carrying (mm): radial {slip[0]:.1f}, "
          f"tangential {slip[1]:.1f}, vertical {slip[2]:.1f}")

    err = np.degrees(np.abs(L["q"] - L["q_des"]).max(0))
    print(f"max joint tracking error: {err.max():.2f} deg")

    target = np.array([*(C.WAIST_AXIS_XY + C.BOX_RADIUS * np.array([np.cos(C.PLACE_ANGLE),
                                                                     np.sin(C.PLACE_ANGLE)])),
                       C.BOX_Z_TABLE])
    final = L["box_pos"][-1]
    print(f"final box position {np.round(final, 4)}  target {np.round(target, 4)}  "
          f"error {np.linalg.norm(final - target) * 1000:.1f} mm")


if __name__ == "__main__":
    main()
