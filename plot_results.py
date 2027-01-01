"""Plot the results of a run (results/log.npz).

    python plot_results.py
Writes PNGs to results/.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import config as C

RIGHT, LEFT, THIRD = "#2a78d6", "#eb6834", "#1baf7a"     # validated categorical slots 1-3
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "lines.linewidth": 2.0, "legend.frameon": False,
})
ARM_LABELS = ["shoulder pitch", "shoulder roll", "shoulder yaw", "elbow", "wrist"]


def phase_bands(ax, t, ph, label=False):
    names, starts = [], []
    for i in range(len(ph)):
        if i == 0 or ph[i] != ph[i - 1]:
            names.append(ph[i]); starts.append(t[i])
    starts.append(t[-1])
    for k, name in enumerate(names):
        if k % 2:
            ax.axvspan(starts[k], starts[k + 1], color="#f0efec", zorder=0, lw=0)
        if label:
            ax.text((starts[k] + starts[k + 1]) / 2, 1.02, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7.5, color=INK2, rotation=30)


def six_panels(title):
    fig, axs = plt.subplots(3, 2, figsize=(11, 8.5), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold", color=INK, x=0.06, ha="left")
    return fig, axs.ravel()


def main(path="results/log.npz", out="results"):
    L = np.load(path)
    t, ph = L["t"], L["phase"]
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    lim = np.array([m.actuator_ctrlrange[m.actuator(f"{j}_motor").id, 1] for j in C.ACTUATED])

    # ---------------------------------------------------------- 1. joint angles
    fig, axs = six_panels("Joint angles: planned (dashed) vs simulated")
    for k, ax in enumerate(axs):
        if k == 0:
            ax.plot(t, np.degrees(L["q_des"][:, 0]), "--", color=INK2, lw=1.2, label="planned")
            ax.plot(t, np.degrees(L["q"][:, 0]), color=THIRD, label="simulated")
            ax.set_title("waist yaw")
        else:
            jr, jl = k, k + 5
            ax.plot(t, np.degrees(L["q_des"][:, jr]), "--", color=INK2, lw=1.2)
            ax.plot(t, np.degrees(L["q_des"][:, jl]), "--", color=INK2, lw=1.2, label="planned")
            ax.plot(t, np.degrees(L["q"][:, jr]), color=RIGHT, label="right arm")
            ax.plot(t, np.degrees(L["q"][:, jl]), color=LEFT, label="left arm")
            ax.set_title(ARM_LABELS[k - 1])
        ax.set_ylabel("deg")
        phase_bands(ax, t, ph, label=k in (0, 1))
    axs[0].legend(loc="lower right"); axs[1].legend(loc="lower left", ncol=3, fontsize=8)
    for ax in axs[-2:]:
        ax.set_xlabel("time (s)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{out}/joint_angles.png", dpi=160); plt.close(fig)

    # ---------------------------------------------------------- 2. joint torques vs limits
    fig, axs = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    axs = axs.ravel()
    arm_lim = lim[1:].max()
    for k, ax in enumerate(axs):
        if k == 0:
            ax.plot(t, L["tau"][:, 0], color=THIRD)
            l, top = lim[0], lim[0]; ax.set_title("waist yaw")
        else:
            ax.plot(t, L["tau"][:, k], color=RIGHT, label="right arm")
            ax.plot(t, L["tau"][:, k + 5], color=LEFT, label="left arm")
            l, top = lim[k], arm_lim; ax.set_title(ARM_LABELS[k - 1])
        for s in (-1, 1):
            ax.axhline(s * l, ls="--", lw=1.2, color=INK2)
        ax.set_ylim(-1.15 * top, 1.15 * top)
        ax.set_ylabel("N m")
        phase_bands(ax, t, ph)
    axs[1].legend(loc="lower right", bbox_to_anchor=(1, 0.1), fontsize=8, ncol=2)
    for ax in axs[-2:]:
        ax.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(f"{out}/joint_torques.png", dpi=160); plt.close(fig)

    # ---------------------------------------------------------- 3. grip forces
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    fig.suptitle("Grip: palm contact forces", fontsize=13, fontweight="bold", color=INK, x=0.06, ha="left")
    a1.plot(t, L["fn_r"], color=RIGHT, label="right palm")
    a1.plot(t, L["fn_l"], color=LEFT, label="left palm")
    a1.axhline(C.N_MIN, ls="--", lw=1.2, color=INK2)
    a1.text(t[-1], C.N_MIN + 2, f"static minimum mg/(2μ) = {C.N_MIN:.0f} N", ha="right", va="bottom",
            fontsize=8.5, color=INK2)
    a1.set_ylabel("normal force (N)"); a1.set_title("Normal force at each palm")
    a1.legend(loc="upper left")
    phase_bands(a1, t, ph, label=True)
    touching = (L["fn_r"] > 5) & (L["fn_l"] > 5)
    for f_n, f_t, col, lab in ((L["fn_r"], L["ft_r"], RIGHT, "right palm"), (L["fn_l"], L["ft_l"], LEFT, "left palm")):
        use = np.where(touching, f_t / (C.MU * np.maximum(f_n, 1e-6)), np.nan)
        a2.plot(t, use, color=col, label=lab)
    a2.axhline(1.0, ls="--", lw=1.2, color=INK2)
    a2.text(t[-1], 1.02, "slip limit (friction cone edge)", ha="right", va="bottom", fontsize=8.5, color=INK2)
    a2.set_ylim(0, 1.15)
    a2.set_ylabel("tangential / (μ · normal)"); a2.set_xlabel("time (s)")
    a2.set_title("Friction use (1 = about to slip)")
    phase_bands(a2, t, ph)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{out}/grip_forces.png", dpi=160); plt.close(fig)

    # ---------------------------------------------------------- 4. box motion
    bp = L["box_pos"]
    r = np.hypot(bp[:, 0] - C.WAIST_AXIS_XY[0], bp[:, 1] - C.WAIST_AXIS_XY[1])
    ang = np.degrees(np.arctan2(bp[:, 1] - C.WAIST_AXIS_XY[1], bp[:, 0] - C.WAIST_AXIS_XY[0]))
    qx, qy = L["box_quat"][:, 1], L["box_quat"][:, 2]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (qx**2 + qy**2), -1, 1)))
    fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    fig.suptitle("Box motion", fontsize=13, fontweight="bold", color=INK, x=0.06, ha="left")
    for ax, y, lab, title in ((axs[0], bp[:, 2], "m", "Height of the box centre"),
                              (axs[1], r, "m", "Distance from the waist axis"),
                              (axs[2], ang, "deg", "Angle around the waist axis (0 = Table A, 90 = Table B)"),
                              (axs[3], tilt, "deg", "Tilt of the box")):
        ax.plot(t, y, color=RIGHT)
        ax.set_ylabel(lab); ax.set_title(title)
        phase_bands(ax, t, ph, label=ax is axs[0])
    axs[3].set_xlabel("time (s)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{out}/box_motion.png", dpi=160); plt.close(fig)

    # ---------------------------------------------------------- 5. statics check
    held = np.isin(ph, ["lift", "turn", "lower"])
    model = L["tau_bias"] + L["tau_ff"]        # g(q) + J^T F  (static model prediction)
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.6), sharey=False)
    fig.suptitle("Statics check while carrying: model τ = g(q) + Jᵀ F vs simulated torque (right arm)",
                 fontsize=12, fontweight="bold", color=INK, x=0.02, ha="left")
    for k, ax in enumerate(axs):
        j = k + 1
        x, y = model[held, j], L["tau"][held, j]
        ax.plot(x, y, "o", ms=3, color=RIGHT, alpha=0.5)
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        pad = 0.1 * (hi - lo + 1e-3)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color=INK2, lw=1.2)
        rms = np.sqrt(np.mean((y - x) ** 2))
        ax.set_title(ARM_LABELS[k], fontsize=10)
        ax.text(0.04, 0.92, f"RMS diff {rms:.2f} N m", transform=ax.transAxes, fontsize=8.5, color=INK)
        ax.set_xlabel("model (N m)")
        if k == 0:
            ax.set_ylabel("simulated (N m)")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(f"{out}/statics_check.png", dpi=160); plt.close(fig)
    print(f"wrote 5 figures to {out}/")


if __name__ == "__main__":
    main()
