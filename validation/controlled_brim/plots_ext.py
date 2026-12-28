# 2026-12-15 19:06:52 修复共享纵轴被最后面板截断的问题，按四分量全局最大值统一遮挡图 y 轴。
# 2026-12-15 19:05:14 修复遮挡图中 mew 与 markeredgewidth 重复别名；数值实验和绘图数据不变。
# 2026-12-15 18:57:43 新增补充实验 IEEE 矢量图；Liberation Sans 7 pt，强调色 #B64342，参考/基线蓝灰 #245D92。
"""补充实验 PDF 图；输入为 experiments_ext.py 的内存结果。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ACCENT = "#B64342"
BASELINE = "#245D92"
INK = "#202124"
MUTED = "#66686C"
GRID = "#E2E3E5"
COMPS = ("alpha", "beta", "theta", "kappa")
SYMBOL = {"alpha": r"$\alpha$", "beta": r"$\beta$",
          "theta": r"$\theta$", "kappa": r"$\kappa$"}
X_LABEL = {
    "theta": "End-to-end relative rotation [deg]",
    "kappa": "Total central angle [deg]",
    "alpha": r"Axial strain $\alpha$",
    "beta": r"Shear $\beta$",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans",
    "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold",
    "font.size": 7.0,
    "axes.labelsize": 7.0,
    "axes.titlesize": 7.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.linewidth": 0.55,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.45,
    "grid.linestyle": "-",
    "lines.linewidth": 1.4,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_figure(fig, out_dir, name):
    for extension in ("pdf", "png"):
        fig.savefig(Path(out_dir) / f"{name}.{extension}", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def set_component_ticks(ax, component):
    if component == "theta":
        ax.set_xticks([5, 30, 60, 90, 120])
    elif component == "kappa":
        ax.set_xticks([10, 60, 120, 180])
    elif component == "alpha":
        ax.set_xticks([-0.20, -0.10, 0.0, 0.10, 0.20])
    else:
        ax.set_xticks([-0.15, -0.075, 0.0, 0.075, 0.15])


def plot_occlusion(results, out_dir):
    rows = results["experiment_a"]["occlusion"]
    x = np.array([100 * row["occlusion"] for row in rows])
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.70), sharey=True,
                             constrained_layout=True)
    for ax, component in zip(axes, COMPS):
        y = np.array([100 * row[component]["nrmse"] for row in rows])
        ax.plot(x, y, color=ACCENT, marker="o", ms=3.0,
                markeredgecolor="white", markeredgewidth=0.6)
        ax.set_title(SYMBOL[component])
        ax.set_xlabel("Occluded area [%]")
        ax.set_xticks(x)
    ymax = max(100 * row[component]["nrmse"] for row in rows for component in COMPS)
    axes[0].set_ylim(0, 1.08 * ymax)
    axes[0].set_ylabel("nRMSE [%]")
    save_figure(fig, out_dir, "fig_a_ring_occlusion")


def plot_sweep(results, setting, out_dir):
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.70), constrained_layout=True)
    for column, component in enumerate(COMPS):
        rows = results["experiment_b"]["sweeps"][setting][component]["rows"]
        x = np.array([row["amplitude"] for row in rows], dtype=float)
        ratio = np.array([row["estimate_over_truth"] for row in rows], dtype=float)
        rel_error = np.array([100 * row["relative_error_of_mean"] for row in rows], dtype=float)
        valid_ratio = np.isfinite(ratio)
        valid_error = np.isfinite(rel_error) & (rel_error > 0)

        ax = axes[0, column]
        ax.axhline(1.0, color=BASELINE, lw=1.0, ls=(0, (3, 2)), zorder=1)
        ax.plot(x[valid_ratio], ratio[valid_ratio], color=ACCENT, marker="o", ms=2.4,
                markeredgecolor="white", markeredgewidth=0.5, zorder=2)
        ax.set_title(SYMBOL[component])
        ax.set_xlabel(X_LABEL[component])
        set_component_ticks(ax, component)
        if setting == "default_noise":
            sem = np.array([row["estimate_sem"] for row in rows], dtype=float)
            truth = np.array([row["truth"] for row in rows], dtype=float)
            band = np.full_like(sem, np.nan)
            nonzero = truth != 0
            band[nonzero] = 1.96 * sem[nonzero] / abs(truth[nonzero])
            good = valid_ratio & np.isfinite(band)
            ax.fill_between(x[good], ratio[good] - band[good], ratio[good] + band[good],
                            color=ACCENT, alpha=0.12, lw=0, zorder=0)

        ax = axes[1, column]
        ax.axhline(10.0, color=BASELINE, lw=0.9, ls=(0, (3, 2)), zorder=1)
        ax.axhline(20.0, color=BASELINE, lw=0.9, ls=(0, (1, 2)), zorder=1)
        ax.plot(x[valid_error], rel_error[valid_error], color=ACCENT, marker="o", ms=2.4,
                markeredgecolor="white", markeredgewidth=0.5, zorder=2)
        ax.set_yscale("log")
        ax.set_xlabel(X_LABEL[component])
        set_component_ticks(ax, component)
    axes[0, 0].set_ylabel(r"Mean estimate / truth")
    axes[1, 0].set_ylabel("Relative error of mean [%]")
    handles = [
        plt.Line2D([0], [0], color=ACCENT, marker="o", ms=3.0, label="Estimate"),
        plt.Line2D([0], [0], color=BASELINE, lw=1.0, ls=(0, (3, 2)),
                   label="Ratio = 1; error = 10%/20%"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
    save_figure(fig, out_dir, f"fig_b_sweep_{setting}")


def plot_combined(results, out_dir):
    rows = results["experiment_b"]["combined"]
    x = np.array([row["end_relative_angle_deg"] for row in rows])
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.85), constrained_layout=True)
    for ax, component in zip(axes, COMPS):
        scale = 100.0 if component in ("alpha", "beta") else 1.0
        estimate = scale * np.array([row["estimate"][component] for row in rows])
        truth = scale * np.array([row["truth"][component] for row in rows])
        ax.plot(x, truth, color=BASELINE, lw=1.0, ls=(0, (3, 2)), marker="s", ms=2.4,
                label="Truth")
        ax.plot(x, estimate, color=ACCENT, marker="o", ms=3.0,
                markeredgecolor="white", markeredgewidth=0.5, label="Estimate")
        ax.set_title(SYMBOL[component])
        ax.set_xlabel("End-to-end rotation [deg]")
        ax.set_xticks(x)
        unit = "[%]" if component in ("alpha", "beta") else r"[m$^{-1}$]"
        ax.set_ylabel(f"Estimate {unit}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    save_figure(fig, out_dir, "fig_b_combined_twist_stretch")


def generate_all(results, out_dir):
    plot_occlusion(results, out_dir)
    plot_sweep(results, "noise_free", out_dir)
    plot_sweep(results, "default_noise", out_dir)
    plot_combined(results, out_dir)
