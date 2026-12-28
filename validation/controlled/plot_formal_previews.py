# 2026-12-06 18:29:46 +08:00：根据第二轮 PNG 视觉检查，将下部图例移至标题行右侧空白区并收回底部留白，彻底分离图例与脚注。
# 2026-12-06 18:28:10 +08:00：根据实际 PNG 视觉检查，将三处图例移至图件下部并下移脚注，消除标题/图例重叠；为 constrained layout 预留顶部空间，增大热图标题间距。
# 2026-12-06 18:27:02 +08:00：修正零形变三组深度与四色调色板的 zip 长度不一致，仅取前三色；标题字重改为 DejaVu Sans 已安装的 bold，避免字体回退警告。
# 2026-12-06 18:26:27 +08:00：修正 Matplotlib 图例位置，将轴级 outside lower center 改为图级 legend，解决首次预览生成在保存前的异常。
# 2026-12-06 18:23:57 +08:00：新增正式受控验证预览图生成脚本；只读取 analysis_v2 独立复核结果，输出 PNG、PDF、图件元数据与哈希清单，不修改冻结代码或正式试验输出。
"""从独立复核 CSV 生成正式受控验证的论文风格预览图。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

COMPONENTS = ("alpha", "beta", "theta", "kappa")
COMPONENT_LABELS = {
    "alpha": r"$\alpha$",
    "beta": r"$\beta$",
    "theta": r"$\theta$",
    "kappa": r"$\kappa$",
}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
RED = "#e34948"
CRITICAL = "#d03b3b"
NEUTRAL = "#f0efec"
SERIES = (BLUE, ORANGE, AQUA, "#eda100")

SWEEPS = (
    ("depth_noise", "Depth noise", "Depth noise at 0.6 m (mm)", 1000.0, 2.0),
    ("pixel_noise", "Pixel noise", "Pixel noise (px)", 1.0, 1.0),
    ("occlusion", "Occlusion", "Occlusion (%)", 100.0, 20.0),
    ("n_points", "Sample count", "Requested points M", 1.0, 150.0),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True, help="analysis_v2 目录")
    parser.add_argument("--out", type=Path, required=True, help="全新的预览输出目录")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def number(row: dict[str, str], key: str) -> float:
    return float(row[key])


def metric_index(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    return {(row["condition_id"], row["component"]): row for row in rows}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.labelcolor": SECONDARY,
            "axes.edgecolor": BASELINE,
            "axes.linewidth": 0.7,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.grid": False,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.65,
            "grid.linestyle": "solid",
            "xtick.color": SECONDARY,
            "ytick.color": SECONDARY,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "legend.labelcolor": SECONDARY,
            "figure.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.dpi": 240,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "dejavusans",
            "hatch.linewidth": 0.6,
        }
    )


def style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(length=3, width=0.7)
    ax.grid(axis=grid_axis, visible=True, zorder=0)


def add_figure_title(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 0.94))
    fig.suptitle(title, x=0.02, y=1.035, ha="left", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.02, 1.005, subtitle, ha="left", va="top", fontsize=9, color=SECONDARY)


def save_figure(fig: plt.Figure, out: Path, stem: str) -> list[str]:
    paths = []
    for suffix in ("png", "pdf"):
        path = out / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
        paths.append(path.name)
    plt.close(fig)
    return paths


def plot_default_noise_free(index: dict[tuple[str, str], dict[str, str]], out: Path) -> list[str]:
    fig, ax = plt.subplots(figsize=(8.4, 4.9), layout="constrained")
    positions = np.arange(len(COMPONENTS), dtype=float)
    height = 0.28
    default_values = np.array([number(index[("default", c)], "nrmse_percent") for c in COMPONENTS])
    noise_free_values = np.array([number(index[("noise_free", c)], "nrmse_percent") for c in COMPONENTS])

    ax.barh(positions + height / 2, default_values, height=height, color=BLUE, label="Default", zorder=3)
    ax.barh(positions - height / 2, noise_free_values, height=height, color=ORANGE, label="Noise-free", zorder=3)
    for y, value in zip(positions + height / 2, default_values, strict=True):
        ax.text(value + 0.28, y, f"{value:.2f}", va="center", ha="left", fontsize=8.5, color=INK)

    ax.set_yticks(positions, [COMPONENT_LABELS[c] for c in COMPONENTS])
    ax.invert_yaxis()
    ax.set_xlim(0, 16)
    ax.set_xlabel("nRMSE (%)")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    style_axis(ax, "x")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.985, 1.04), ncols=2)
    add_figure_title(
        fig,
        "Random-truth accuracy: default vs noise-free",
        "New controlled validation; not a reproduction of the historical B chain",
    )
    e_default = 1000.0 * number(index[("default", "e_tot")], "rmse")
    e_noise_free = 1000.0 * number(index[("noise_free", "e_tot")], "rmse")
    fig.text(
        0.02,
        -0.02,
        "400/400 successful trials per condition; errors use status == ok only. "
        f"$E_{{tot}}$ RMSE: default {e_default:.6f} mm; noise-free {e_noise_free:.2e} mm.",
        ha="left",
        fontsize=8.2,
        color=SECONDARY,
    )
    return save_figure(fig, out, "01_default_noise_free_nrmse")


def sweep_rows(rows: list[dict[str, str]], sweep_key: str, component: str) -> list[dict[str, str]]:
    selected = [row for row in rows if row["sweep_key"] == sweep_key and row["component"] == component]
    return sorted(selected, key=lambda row: number(row, "sweep_value"))


def plot_sweep_nrmse(rows: list[dict[str, str]], out: Path) -> list[str]:
    fig, axes = plt.subplots(4, 4, figsize=(13.8, 11.8), sharey="col", layout="constrained")
    for column, component in enumerate(COMPONENTS):
        component_rows = [row for row in rows if row["component"] == component]
        ymax = max(number(row, "nrmse_percent") for row in component_rows) * 1.16
        axes[0, column].set_title(COMPONENT_LABELS[component], fontsize=14, pad=9)
        for row_index, (sweep_key, _, xlabel, scale, default_x) in enumerate(SWEEPS):
            ax = axes[row_index, column]
            selected = sweep_rows(rows, sweep_key, component)
            x = np.array([number(row, "sweep_value") * scale for row in selected])
            y = np.array([number(row, "nrmse_percent") for row in selected])
            ax.plot(
                x,
                y,
                color=BLUE,
                linewidth=1.55,
                marker="o",
                markersize=5.2,
                markerfacecolor=BLUE,
                markeredgecolor=SURFACE,
                markeredgewidth=1.4,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=3,
            )
            default_index = int(np.argmin(np.abs(x - default_x)))
            ax.plot(
                x[default_index],
                y[default_index],
                marker="o",
                markersize=9.2,
                markerfacecolor=SURFACE,
                markeredgecolor=ORANGE,
                markeredgewidth=1.6,
                linestyle="none",
                zorder=4,
            )
            ax.set_ylim(0, ymax)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_xlabel(xlabel)
            if row_index == 0:
                ax.set_xticks(x)
            if column == 0:
                ax.set_ylabel(f"{SWEEPS[row_index][1]}\nnRMSE (%)")
            style_axis(ax, "y")
    add_figure_title(
        fig,
        "Parameter sweeps: component-wise nRMSE",
        "Columns share a common y-scale; orange open circles mark each sweep's default setting",
    )
    fig.text(
        0.02,
        -0.012,
        "Each panel uses 400 requested trials; errors use successful trials only. "
        "Sweep seed streams differ from main, so default-point values need not equal the standalone default.",
        ha="left",
        fontsize=8.4,
        color=SECONDARY,
    )
    return save_figure(fig, out, "02_sweeps_nrmse")


def plot_sweep_failures(rows: list[dict[str, str]], out: Path) -> list[str]:
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.9), sharey=True, layout="constrained")
    for ax, (sweep_key, title, xlabel, scale, default_x) in zip(axes.flat, SWEEPS, strict=True):
        selected = sweep_rows(rows, sweep_key, "alpha")
        x = np.array([number(row, "sweep_value") * scale for row in selected])
        failure_percent = 100.0 * np.array([number(row, "failure_rate") for row in selected])
        ax.plot(
            x,
            failure_percent,
            color=CRITICAL,
            linewidth=1.55,
            marker="o",
            markersize=5.2,
            markeredgecolor=SURFACE,
            markeredgewidth=1.4,
            zorder=3,
        )
        default_index = int(np.argmin(np.abs(x - default_x)))
        ax.plot(
            x[default_index],
            failure_percent[default_index],
            marker="o",
            markersize=9.2,
            markerfacecolor=SURFACE,
            markeredgecolor=ORANGE,
            markeredgewidth=1.6,
            linestyle="none",
            zorder=4,
        )
        for xi, yi, row in zip(x, failure_percent, selected, strict=True):
            if int(row["n_failed"]) > 0:
                ax.annotate(
                    f"× {row['n_failed']}/{row['n_requested']} failed",
                    (xi, yi),
                    xytext=(10, 10),
                    textcoords="offset points",
                    fontsize=8.5,
                    color=INK,
                )
        if all(int(row["n_failed"]) == 0 for row in selected):
            ax.text(0.97, 0.91, "0/400 failed", transform=ax.transAxes, ha="right", va="top", color=SECONDARY)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 0.68)
        ax.set_xticks(x)
        style_axis(ax, "y")
    axes[0, 0].set_ylabel("Failure rate (%)")
    axes[1, 0].set_ylabel("Failure rate (%)")
    add_figure_title(
        fig,
        "Parameter sweeps: requested-trial failure rates",
        "Failures use all requested trials as the denominator; no retries or replacement samples",
    )
    fig.text(
        0.02,
        -0.02,
        "The only nonzero point is M=25: 2/400 = 0.5% insufficient_valid_points. "
        "Error curves in the companion figure exclude those failed trials.",
        ha="left",
        fontsize=8.4,
        color=SECONDARY,
    )
    return save_figure(fig, out, "03_sweeps_failure_rate")


def contrasting_text(hex_color: str) -> str:
    def luminance(color: str) -> float:
        channels = []
        for channel in to_rgb(color):
            channels.append(channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4)
        return float(np.dot(channels, (0.2126, 0.7152, 0.0722)))

    background_luminance = luminance(hex_color)
    white_ratio = 1.05 / (background_luminance + 0.05)
    black_ratio = (background_luminance + 0.05) / 0.05
    return "#ffffff" if white_ratio >= black_ratio else INK


def format_cell(value: float) -> str:
    if value != 0.0 and abs(value) < 0.0005:
        return f"{value:.1e}"
    return f"{value:.3f}"


def plot_selectivity(rows: list[dict[str, str]], out: Path) -> list[str]:
    groups = (
        ("noise_free_positive", "Noise-free · positive endpoint"),
        ("noise_free_negative", "Noise-free · negative endpoint"),
        ("default_positive", "Default · positive endpoint"),
        ("default_negative", "Default · negative endpoint"),
    )
    cmap = LinearSegmentedColormap.from_list("blue_gray_red", (BLUE, NEUTRAL, RED), N=256)
    norm = Normalize(vmin=-1.05, vmax=1.05)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 9.2), layout="constrained")
    image = None
    for ax, (group, title) in zip(axes.flat, groups, strict=True):
        selected = [row for row in rows if row["group"] == group]
        matrix = np.full((4, 4), np.nan)
        for row in selected:
            matrix[int(row["matrix_row"]), int(row["matrix_column"])] = number(row, "normalized_response")
        if not np.isfinite(matrix).all():
            raise ValueError(f"selectivity 矩阵不完整: {group}")
        image = ax.imshow(matrix, cmap=cmap, norm=norm, interpolation="nearest")
        for i in range(4):
            for j in range(4):
                rgba = cmap(norm(matrix[i, j]))
                hex_color = matplotlib.colors.to_hex(rgba)
                ax.text(
                    j,
                    i,
                    format_cell(float(matrix[i, j])),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=contrasting_text(hex_color),
                )
        ax.set_xticks(range(4), [COMPONENT_LABELS[c] for c in COMPONENTS])
        ax.set_yticks(range(4), [COMPONENT_LABELS[c] for c in COMPONENTS])
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color=SURFACE, linewidth=1.5)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(which="major", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, pad=9)
        ax.set_xlabel("Excitation (column)")
        ax.set_ylabel("Response (row)")
    if image is None:
        raise RuntimeError("未生成 selectivity 热图")
    colorbar = fig.colorbar(image, ax=axes, shrink=0.82, pad=0.025, aspect=28)
    colorbar.set_label(r"Signed normalized response: mean($\hat{\eta}_i$) / $R_i$", color=SECONDARY)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=SECONDARY, length=3)
    add_figure_title(
        fig,
        "Signed selectivity matrices",
        "Rows are responses; columns are excitations. Positive and negative endpoints remain separate.",
    )
    fig.text(
        0.02,
        -0.018,
        "No sign flip, absolute value, or symmetrization. Every contributing condition has 400/400 successful trials.",
        ha="left",
        fontsize=8.4,
        color=SECONDARY,
    )
    return save_figure(fig, out, "04_signed_selectivity")


def plot_zero_deformation(rows: list[dict[str, str]], out: Path) -> list[str]:
    depths = (0.001, 0.002, 0.004)
    metric_fields = ("mean_report", "std_report", "rmse_report", "limit_report")
    metric_labels = ("Mean", "SD", "RMSE", "2×SD")
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), layout="constrained")
    x = np.arange(4, dtype=float)
    width = 0.22
    for ax, component in zip(axes.flat, COMPONENTS, strict=True):
        selected = [row for row in rows if row["component"] == component]
        ymax = max(number(row, "limit_report") for row in selected)
        ymin = min(number(row, "mean_report") for row in selected)
        for depth_index, (depth, color) in enumerate(zip(depths, SERIES[:3], strict=True)):
            row = next(row for row in selected if np.isclose(number(row, "depth_sigma_at_reference_m"), depth))
            values = np.array([number(row, field) for field in metric_fields])
            positions = x + (depth_index - 1) * 0.245
            ax.bar(positions, values, width=width, color=color, label=f"{depth * 1000:.0f} mm", zorder=3)
            ax.text(
                positions[-1],
                values[-1] + ymax * 0.025,
                f"{values[-1]:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=INK,
            )
        unit = selected[0]["report_unit"]
        unit_label = "percent" if unit == "percent" else r"m$^{-1}$"
        ax.set_title(COMPONENT_LABELS[component], fontsize=14)
        ax.set_xticks(x, metric_labels)
        ax.set_ylabel(unit_label)
        ax.set_ylim(min(ymin * 1.35, -0.08 * ymax), ymax * 1.20)
        ax.axhline(0, color=BASELINE, linewidth=0.75, zorder=2)
        style_axis(ax, "y")
    handles = [Patch(facecolor=color, label=f"{depth * 1000:.0f} mm") for depth, color in zip(depths, SERIES[:3], strict=True)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 1.04), ncols=3, title="Depth noise at 0.6 m")
    add_figure_title(
        fig,
        "Zero-deformation dispersion under depth noise",
        "Mean, sample SD (ddof=1), RMSE, and 2×SD in report units",
    )
    fig.text(
        0.02,
        -0.02,
        "2×SD is a dispersion summary, not a validated detection threshold. "
        "All 12 condition/component summaries use 400/400 successful trials.",
        ha="left",
        fontsize=8.4,
        color=SECONDARY,
    )
    return save_figure(fig, out, "05_zero_deformation_statistics")


def plot_ablations(index: dict[tuple[str, str], dict[str, str]], out: Path) -> list[str]:
    conditions = (
        ("default", "Full / default"),
        ("ablation_translation_only", "Translation-only"),
        ("ablation_no_depth", "No depth"),
        ("ablation_no_visibility_weights", "No visibility weights"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), sharex=True, layout="constrained")
    y = np.arange(4, dtype=float)
    for ax, component in zip(axes.flat, COMPONENTS, strict=True):
        values = np.array([number(index[(condition, component)], "nrmse_percent") for condition, _ in conditions])
        colors = [BLUE] + [MUTED] * 3
        ax.barh(y, values, height=0.42, color=colors, zorder=3)
        default_value = values[0]
        maximum_index = int(np.argmax(values))
        for idx in sorted({0, maximum_index}):
            ax.text(values[idx] + 4.0, idx, f"{values[idx]:.2f}", va="center", ha="left", fontsize=8.2, color=INK)
        ax.set_yticks(y, [label for _, label in conditions])
        ax.invert_yaxis()
        ax.set_xlim(0, 360)
        ax.set_title(COMPONENT_LABELS[component], fontsize=14)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        style_axis(ax, "x")
    fig.supxlabel("nRMSE (%)", color=SECONDARY)
    handles = [Patch(facecolor=BLUE, label="Full / default"), Patch(facecolor=MUTED, label="Ablations")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 1.04), ncols=2)
    add_figure_title(
        fig,
        "Ablation comparison under random truth",
        "The full/default configuration is emphasized; all four panels use the same x-scale",
    )
    fig.text(
        0.02,
        -0.02,
        "400/400 successful trials in every condition; errors use status == ok only. "
        "Results describe this new configuration and were not tuned toward historical values.",
        ha="left",
        fontsize=8.4,
        color=SECONDARY,
    )
    return save_figure(fig, out, "06_ablation_nrmse")


def main() -> None:
    args = parse_args()
    analysis = args.analysis.resolve()
    out = args.out.resolve()
    if not analysis.is_dir():
        raise FileNotFoundError(f"复核目录不存在: {analysis}")
    if out.exists():
        raise FileExistsError(f"输出目录必须不存在，避免覆盖已有图件: {out}")
    out.mkdir(parents=True)

    configure_matplotlib()
    source_names = (
        "default_noise_free_metrics.csv",
        "sweep_metrics.csv",
        "selectivity_matrices.csv",
        "detection_metrics.csv",
        "ablation_metrics.csv",
    )
    source_paths = {name: analysis / name for name in source_names}
    for path in source_paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    default_noise_free = read_csv(source_paths["default_noise_free_metrics.csv"])
    sweep = read_csv(source_paths["sweep_metrics.csv"])
    selectivity = read_csv(source_paths["selectivity_matrices.csv"])
    detection = read_csv(source_paths["detection_metrics.csv"])
    ablation = read_csv(source_paths["ablation_metrics.csv"])

    outputs: list[str] = []
    outputs.extend(plot_default_noise_free(metric_index(default_noise_free), out))
    outputs.extend(plot_sweep_nrmse(sweep, out))
    outputs.extend(plot_sweep_failures(sweep, out))
    outputs.extend(plot_selectivity(selectivity, out))
    outputs.extend(plot_zero_deformation(detection, out))
    outputs.extend(plot_ablations(metric_index(ablation), out))

    script_path = Path(__file__).resolve()
    metadata = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "experiment_type": "new_controlled_validation_not_historical_reproduction",
        "analysis_directory": str(analysis),
        "plot_script": str(script_path),
        "plot_script_sha256": sha256(script_path),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "matplotlib_version": matplotlib.__version__,
        "source_sha256": {name: sha256(path) for name, path in source_paths.items()},
        "figures": outputs,
        "notes": [
            "误差仅基于 status==ok；失败率以全部请求 trials 为分母。",
            "2×SD 仅描述零形变离散度，不是已验证检测阈值。",
            "静态 PNG/PDF 的数值表视图由 analysis_v2 配套 CSV 提供。",
            "分类调色板已用 dataviz validate_palette.js 验证；aqua/yellow 对比度提示由图例、直接标签及 CSV 表格补足。",
        ],
    }
    metadata_path = out / "preview_metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest_files = sorted(path for path in out.iterdir() if path.is_file() and path.name != "preview_manifest.sha256")
    manifest = "".join(f"{sha256(path)}  {path.name}\n" for path in manifest_files)
    (out / "preview_manifest.sha256").write_text(manifest, encoding="ascii")
    print(json.dumps({"status": "ok", "output_directory": str(out), "n_figure_files": len(outputs)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
