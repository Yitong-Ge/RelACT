# 2026-12-15 11:48:28 无30px跳点时把红点图例明确改为最大相邻位移，并在清单记录导出原因；数值不变。
# 2026-12-15 11:46:17 修正终端摘要打印时PosixPath未转换的问题；磁盘结果、FK定义与诊断数值不变。
# 2026-12-15 11:42:15 新建dual1215第1步FK与跟踪诊断导出；复用dual1214 URDF FK、主值SO(3)Log及新扭转/剪切公式，不计算描述子、相关或bootstrap。
"""dual1215第1步：只读FK、跟踪深度/可见性/跳点诊断。输出目录必须全新。"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from fk_real_hands import (
    ARM_JOINTS, PALM_FIXED_JOINTS, PALM_LINKS, SDK_INDICES, body_pose,
    direct_arm_fk, load_mujoco_model, mujoco_palm_fk, validate_model_and_metadata,
)
from g1_fk_reference import (
    rotation_angle_batch, rotation_log_batch, rotvec_to_rotation,
)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
TRACK_JUMP_PX = 30.0
ANGLE_JUMP_DEG = 20.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    def convert(item):
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=convert, allow_nan=False)
        stream.write("\n")


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows:
        raise RuntimeError(f"拒绝写空CSV：{path}")
    fields = list(rows[0]) if fields is None else fields
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compute_fk(document: dict, urdf_path: Path, sdk_path: Path):
    rows = document["data"]
    sdk_source = sdk_path.read_text(encoding="utf-8")
    urdf_root, model = load_mujoco_model(urdf_path)
    mapping = validate_model_and_metadata(urdf_root, document["info"], sdk_source)
    data = mujoco.MjData(model)
    joints = {joint.attrib["name"]: joint for joint in urdf_root.findall("joint")}
    palm_offsets = {
        side: np.fromstring(joints[PALM_FIXED_JOINTS[side]].find("origin").attrib["xyz"], sep=" ")
        for side in ("left", "right")
    }
    count = len(rows)
    poses = np.full((count, 2, 4, 4), np.nan)
    poses_mujoco = np.full_like(poses, np.nan)
    measured_q = np.full((count, 2, 7), np.nan)
    limit_violations = []
    for index, row in enumerate(rows):
        data.qpos[:] = 0.0
        for side_index, side in enumerate(("left", "right")):
            q = np.asarray(row["states"][side + "_arm"]["qpos"], dtype=np.float64)
            body_q = np.asarray(row["states"]["body"]["qpos"], dtype=np.float64)[SDK_INDICES[side]]
            if q.shape != (7,) or not np.isfinite(q).all() or not np.array_equal(q, body_q):
                raise RuntimeError(f"帧{index} {side}臂关节缺失、非有限或与body切片不一致")
            measured_q[index, side_index] = q
            for joint_name, value in zip(ARM_JOINTS[side], q):
                joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                data.qpos[model.jnt_qposadr[joint_id]] = value
                limit = joints[joint_name].find("limit")
                if limit is not None and not float(limit.attrib["lower"]) <= value <= float(limit.attrib["upper"]):
                    limit_violations.append({
                        "frame_index": index, "side": side, "joint": joint_name, "value": value,
                        "lower": float(limit.attrib["lower"]), "upper": float(limit.attrib["upper"]),
                    })
            poses[index, side_index] = direct_arm_fk(urdf_root, side, q)
        mujoco.mj_forward(model, data)
        for side_index, side in enumerate(("left", "right")):
            poses_mujoco[index, side_index] = mujoco_palm_fk(data, model, side, palm_offsets[side])
    position_error = np.linalg.norm(poses[:, :, :3, 3] - poses_mujoco[:, :, :3, 3], axis=-1)
    relative = poses[:, :, :3, :3] @ poses_mujoco[:, :, :3, :3].transpose(0, 1, 3, 2)
    rotation_error = rotation_angle_batch(relative.reshape(-1, 3, 3)).reshape(count, 2)
    if not np.isfinite(poses).all() or position_error.max() > 1e-8 or rotation_error.max() > 1e-8:
        raise RuntimeError(f"FK交叉验证失败：position={position_error.max()} rotation={rotation_error.max()}")
    return poses, measured_q, mapping, limit_violations, position_error, rotation_error


def new_fk_values(poses: np.ndarray, reference: int):
    """与dual1214最终版完全相同，仅把参考索引作为输入参数。"""
    left, right = poses[:, 0], poses[:, 1]
    p_l, p_r = left[:, :3, 3], right[:, :3, 3]
    r_l, r_r = left[:, :3, :3], right[:, :3, :3]
    for name, rotations in (("left", r_l), ("right", r_r)):
        if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-10):
            raise RuntimeError(f"{name}掌旋转矩阵非正交")
        if not np.allclose(np.linalg.det(rotations), 1.0, atol=1e-10):
            raise RuntimeError(f"{name}掌旋转矩阵行列式不为1")
    delta = p_l - p_r
    d = np.linalg.norm(delta, axis=1)
    if np.any(d <= 0):
        raise RuntimeError("掌心距离必须为正")
    a = delta / d[:, None]
    r_rel = r_r.transpose(0, 2, 1) @ r_l
    delta_r = r_rel[reference].T @ r_rel
    phi = rotation_log_batch(delta_r)
    reconstructed = np.asarray([rotvec_to_rotation(vector) for vector in phi])
    reconstruction_error = float(np.max(np.abs(reconstructed - delta_r)))
    if reconstruction_error > 5e-8:
        raise RuntimeError(f"SO(3) Log反变换误差过大：{reconstruction_error}")
    psi = np.einsum("ni,ni->n", np.einsum("nij,nj->ni", r_r, phi), a)
    q = np.einsum("nji,nj->ni", r_r, delta)
    q_ref = q[reference]
    q_hat = q_ref / np.linalg.norm(q_ref)
    delta_q = q - q_ref
    lateral = delta_q - (delta_q @ q_hat)[:, None] * q_hat
    local_y = np.array([0.0, 1.0, 0.0])
    e_y = local_y - float(local_y @ q_hat) * q_hat
    if np.linalg.norm(e_y) < 1e-8:
        raise RuntimeError("右掌局部+y与参考q共线，剪切基退化")
    e_y /= np.linalg.norm(e_y)
    e_z = np.cross(q_hat, e_y)
    shear_y = lateral @ e_y
    shear_z = lateral @ e_z
    values = {
        "d": d, "delta": delta, "a": a, "r_rel": r_rel, "delta_r": delta_r, "phi": phi,
        "psi_rad": psi, "psi_deg": np.degrees(psi), "twist_over_d": psi / d,
        "q": q, "delta_q": delta_q, "lateral": lateral,
        "shear_m": np.linalg.norm(lateral, axis=1),
        "shear_over_d": np.linalg.norm(lateral, axis=1) / d,
        "shear_y_m": shear_y, "shear_y_over_d": shear_y / d,
        "shear_z_m": shear_z, "shear_z_over_d": shear_z / d,
    }
    definitions = {
        "reference_frame_index": reference,
        "poses_order": "palm_poses_torso[:,0]=left_hand_palm_link；[:,1]=right_hand_palm_link",
        "rotation_convention": "R为手掌局部坐标到torso_link；p_torso=R*p_local",
        "a": "a(t)=normalize(p_L(t)-p_R(t))",
        "R_rel": "R_rel(t)=R_R(t)^T R_L(t)",
        "delta_R": "ΔR(t)=R_rel(reference)^T R_rel(t)",
        "phi": "φ(t)=Log(ΔR(t))，主值旋转矢量；复用dual1214 NumPy四元数实现",
        "new_twist": "ψ(t)=[R_R(t)φ(t)]·a(t)",
        "new_theta_reference": "ψ(t)/d(t)，rad/m",
        "q": "q(t)=R_R(t)^T[p_L(t)-p_R(t)]",
        "lateral": "Δq=q(t)-q(reference)；lateral=Δq-(Δq·q_hat)q_hat",
        "new_beta_unsigned_reference": "||lateral||/d(t)",
        "signed_components": "e_y为右掌局部+y在q_hat垂面的投影，e_z=q_hat×e_y；这里只诊断导出，不计算相关",
        "log_rodrigues_reconstruction_max_absolute_matrix_error": reconstruction_error,
        "q_ref_right_palm_m": q_ref.tolist(), "q_hat": q_hat.tolist(),
        "e_y": e_y.tolist(), "e_z": e_z.tolist(),
    }
    return values, definitions


def draw_tracks(rgb: np.ndarray, tracks: np.ndarray, visibility: np.ndarray,
                depth_valid: np.ndarray, title: str, flagged: np.ndarray | None = None):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for point_id, (xy, visible, depth_ok) in enumerate(zip(tracks, visibility, depth_valid)):
        if not np.isfinite(xy).all():
            continue
        x, y = np.rint(xy).astype(int)
        if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
            continue
        color = (0, 200, 0) if visible and depth_ok else ((0, 165, 255) if depth_ok else (0, 0, 255))
        if flagged is not None and flagged[point_id]:
            color = (0, 0, 255)
        cv2.circle(image, (x, y), 3 if flagged is None else 4, color, -1, cv2.LINE_AA)
        if flagged is not None and flagged[point_id]:
            cv2.putText(image, str(point_id), (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (image.shape[1], 24), (20, 20, 20), -1)
    cv2.putText(image, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
                (255, 255, 255), 1, cv2.LINE_AA)
    return image


def save_fk_plot(path: Path, times: np.ndarray, values: dict, reference: int) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13.5, 9.2), sharex=True, facecolor=SURFACE)
    series = (
        (values["d"] * 1000.0, "Palm distance d (mm)"),
        (values["twist_over_d"], "New twist reference psi / d (rad/m)"),
        (values["shear_over_d"], "New unsigned shear reference ||lateral|| / d"),
    )
    for ax, (y, ylabel) in zip(axes, series):
        ax.set_facecolor(SURFACE)
        ax.axvline(times[reference], color=MUTED, linewidth=1.0, linestyle="--")
        ax.plot(times, y, color=BLUE, linewidth=2.0)
        ax.set_ylabel(ylabel, color=INK)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.tick_params(colors=SECONDARY, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(GRID)
        ax.margins(x=0.01, y=0.14)
    axes[0].text(times[reference] + 0.12, 0.92, f"reference idx{reference}",
                 transform=axes[0].get_xaxis_transform(), color=SECONDARY, fontsize=9, va="top")
    axes[-1].set_xlabel("RealSense color source time relative to first saved frame (s)", color=INK)
    fig.suptitle("dual1215 G1 measured-state FK: new twist and shear definitions\n"
                 "URDF palm poses in torso_link; raw values, no smoothing or visual descriptors",
                 color=INK, fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0.015, 1, 0.94), h_pad=1.5)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="dual1215第1步FK与CoTracker诊断，不计算描述子或相关")
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--session-metadata", type=Path, required=True)
    parser.add_argument("--perception", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--sdk-source", type=Path, required=True)
    parser.add_argument("--reference-index", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    episode = args.episode.resolve()
    perception = args.perception.resolve()
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError(f"拒绝覆盖已有输出目录：{output}")
    document = json.loads((episode / "data.json").read_text(encoding="utf-8"))
    rows = document["data"]
    count = len(rows)
    reference = args.reference_index
    if not 0 <= reference < count:
        raise RuntimeError("参考索引越界")
    arrays = np.load(perception / "perception_arrays.npz", allow_pickle=False)
    if int(arrays["reference_frame_index"]) != reference:
        raise RuntimeError("感知参考帧与FK参考帧不一致")
    if not np.array_equal(arrays["record_idx"], np.asarray([int(row["idx"]) for row in rows])):
        raise RuntimeError("感知record_idx与episode不一致")
    times = np.asarray([
        float(row["record_metadata"]["images"]["color_0"]["source_timestamp"]) for row in rows
    ])
    times = (times - times[0]) / 1000.0
    if not np.allclose(times, arrays["source_time_s"], rtol=0, atol=1e-12):
        raise RuntimeError("感知源时间与episode不一致")
    poses, measured_q, mapping, limit_violations, position_error, rotation_error = compute_fk(
        document, args.urdf.resolve(), args.sdk_source.resolve())
    values, definitions = new_fk_values(poses, reference)
    output.mkdir(parents=True, exist_ok=False)
    (output / "angle_rgb_pairs").mkdir()
    (output / "tracking_jump_rgb_pairs").mkdir()
    np.savez_compressed(
        output / "fk_hand_poses.npz", palm_poses_torso=poses, measured_arm_q_rad=measured_q,
        source_time_s=times, record_idx=np.asarray([int(row["idx"]) for row in rows]),
        reference_frame_index=np.asarray(reference),
        new_twist_psi_rad=values["psi_rad"], new_twist_over_d_rad_per_m=values["twist_over_d"],
        new_shear_m=values["shear_m"], new_shear_over_d=values["shear_over_d"],
        new_shear_y_over_d=values["shear_y_over_d"], new_shear_z_over_d=values["shear_z_over_d"],
        phi_principal_right_local_rad=values["phi"], r_rel=values["r_rel"],
        root_link=np.asarray("torso_link"), left_palm_link=np.asarray(PALM_LINKS["left"]),
        right_palm_link=np.asarray(PALM_LINKS["right"]),
        position_source=np.asarray("states.left_arm.qpos/states.right_arm.qpos; no actions"),
        smoothing=np.asarray("none"))
    fk_rows = []
    for index, row in enumerate(rows):
        item = {
            "frame_index": index, "record_idx": int(row["idx"]),
            "source_time_s": float(times[index]),
            "color_source_timestamp_ms": float(row["record_metadata"]["images"]["color_0"]["source_timestamp"]),
            "robot_local_receive_monotonic_ns": int(row["record_metadata"]["robot_state"]["local_receive_monotonic_ns"]),
            "fk_d_m": float(values["d"][index]),
            "new_twist_psi_rad": float(values["psi_rad"][index]),
            "new_twist_psi_deg": float(values["psi_deg"][index]),
            "new_twist_over_d_rad_per_m": float(values["twist_over_d"][index]),
            "new_shear_m": float(values["shear_m"][index]),
            "new_shear_over_d": float(values["shear_over_d"][index]),
            "new_shear_y_m": float(values["shear_y_m"][index]),
            "new_shear_y_over_d": float(values["shear_y_over_d"][index]),
            "new_shear_z_m": float(values["shear_z_m"][index]),
            "new_shear_z_over_d": float(values["shear_z_over_d"][index]),
        }
        for side_index, side in enumerate(("left", "right")):
            for axis in range(3):
                item[f"{side}_palm_{'xyz'[axis]}_torso_m"] = float(poses[index, side_index, axis, 3])
            for joint in range(7):
                item[f"{side}_q{joint}_rad"] = float(measured_q[index, side_index, joint])
        fk_rows.append(item)
    write_csv(output / "fk_new_reference_timeseries.csv", fk_rows)
    save_fk_plot(output / "fk_new_reference_diagnostic.png", times, values, reference)

    r_l, r_r = poses[:, 0, :3, :3], poses[:, 1, :3, :3]
    left_step = np.r_[np.nan, rotation_angle_batch(r_l[1:] @ r_l[:-1].transpose(0, 2, 1))]
    right_step = np.r_[np.nan, rotation_angle_batch(r_r[1:] @ r_r[:-1].transpose(0, 2, 1))]
    rel_step = np.r_[np.nan, rotation_angle_batch(values["r_rel"][1:] @ values["r_rel"][:-1].transpose(0, 2, 1))]
    principal_deg = np.degrees(np.linalg.norm(values["phi"], axis=1))
    continuity_rows = []
    for current in range(1, count):
        previous = current - 1
        continuity_rows.append({
            "previous_frame_index": previous, "current_frame_index": current,
            "previous_record_idx": int(rows[previous]["idx"]), "current_record_idx": int(rows[current]["idx"]),
            "previous_source_time_s": float(times[previous]), "current_source_time_s": float(times[current]),
            "new_psi_change_deg": float(values["psi_deg"][current] - values["psi_deg"][previous]),
            "new_psi_abs_change_deg": float(abs(values["psi_deg"][current] - values["psi_deg"][previous])),
            "left_palm_step_deg": float(np.degrees(left_step[current])),
            "right_palm_step_deg": float(np.degrees(right_step[current])),
            "r_rel_step_deg": float(np.degrees(rel_step[current])),
            "previous_principal_log_deg": float(principal_deg[previous]),
            "current_principal_log_deg": float(principal_deg[current]),
            "new_psi_jump_gt20deg": bool(abs(values["psi_deg"][current] - values["psi_deg"][previous]) > ANGLE_JUMP_DEG),
        })
    write_csv(output / "rotation_continuity_all_adjacent.csv", continuity_rows)
    jump_current = [row["current_frame_index"] for row in continuity_rows if row["new_psi_jump_gt20deg"]]
    max_psi_row = max(continuity_rows, key=lambda row: row["new_psi_abs_change_deg"])
    rgb_pair_indices = jump_current if jump_current else [max_psi_row["current_frame_index"]]
    angle_rgb_manifest = []
    for current in rgb_pair_indices:
        previous = current - 1
        images = []
        for index in (previous, current):
            bgr = cv2.imread(str(episode / rows[index]["colors"]["color_0"]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError("角度跳变RGB读取失败")
            cv2.putText(bgr, f"idx={index} t={times[index]:.4f}s", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(bgr, f"idx={index} t={times[index]:.4f}s", (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            images.append(bgr)
        filename = f"idx_{previous:04d}_to_{current:04d}.jpg"
        cv2.imwrite(str(output / "angle_rgb_pairs" / filename), np.hstack(images))
        angle_rgb_manifest.append({
            "previous_frame_index": previous, "current_frame_index": current,
            "selection_reason": "新psi相邻变化>20deg" if jump_current else "无阈值跳变，导出最大新psi相邻变化",
            "file": f"angle_rgb_pairs/{filename}",
        })
    write_json(output / "angle_rgb_manifest.json", angle_rgb_manifest)

    tracks = np.asarray(arrays["tracks_px"], dtype=float)
    visibility = np.asarray(arrays["visibility"], dtype=bool)
    depth_valid = np.asarray(arrays["depth_valid"], dtype=bool)
    validity = np.asarray(arrays["validity"], dtype=bool)
    if tracks.shape != (count, 100, 2) or visibility.shape != (count, 100):
        raise RuntimeError("跟踪数组形状不是121帧×100点")
    displacements = np.linalg.norm(np.diff(tracks, axis=0), axis=2)
    finite_steps = np.isfinite(displacements)
    jump_mask = finite_steps & (displacements > TRACK_JUMP_PX)
    depth_rows = list(csv.DictReader((perception / "depth_validity_stats.csv").open(encoding="utf-8-sig")))
    frame_rows = []
    for index in range(count):
        current_steps = displacements[index - 1] if index else np.asarray([])
        item = {
            "frame_index": index, "record_idx": int(rows[index]["idx"]), "source_time_s": float(times[index]),
            "model_visible_count": int(visibility[index].sum()),
            "track_depth_valid_count": int(depth_valid[index].sum()),
            "valid_both_count": int(validity[index].sum()),
            "full_frame_valid_depth_fraction": float(depth_rows[index]["full_frame_valid_depth_fraction"]),
            "max_step_from_previous_px": "" if index == 0 or not np.isfinite(current_steps).any() else float(np.nanmax(current_steps)),
            "median_step_from_previous_px": "" if index == 0 or not np.isfinite(current_steps).any() else float(np.nanmedian(current_steps)),
            "jump_point_count_gt30px": 0 if index == 0 else int(jump_mask[index - 1].sum()),
            "visibility_false_count": int((~visibility[index]).sum()),
            "depth_zero_or_invalid_count": int((~depth_valid[index]).sum()),
        }
        frame_rows.append(item)
    write_csv(output / "tracking_frame_stats.csv", frame_rows)
    jump_rows = []
    for previous, point_id in np.argwhere(jump_mask):
        current = int(previous + 1)
        previous = int(previous)
        point_id = int(point_id)
        jump_rows.append({
            "point_id": point_id, "previous_frame_index": previous, "current_frame_index": current,
            "previous_record_idx": int(rows[previous]["idx"]), "current_record_idx": int(rows[current]["idx"]),
            "previous_source_time_s": float(times[previous]), "current_source_time_s": float(times[current]),
            "previous_x_px": float(tracks[previous, point_id, 0]), "previous_y_px": float(tracks[previous, point_id, 1]),
            "current_x_px": float(tracks[current, point_id, 0]), "current_y_px": float(tracks[current, point_id, 1]),
            "step_px": float(displacements[previous, point_id]),
            "previous_model_visible": bool(visibility[previous, point_id]),
            "current_model_visible": bool(visibility[current, point_id]),
            "previous_depth_valid": bool(depth_valid[previous, point_id]),
            "current_depth_valid": bool(depth_valid[current, point_id]),
        })
    if jump_rows:
        write_csv(output / "tracking_jumps_gt30px.csv", jump_rows)
    else:
        with (output / "tracking_jumps_gt30px.csv").open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "point_id", "previous_frame_index", "current_frame_index", "step_px",
                "previous_model_visible", "current_model_visible", "previous_depth_valid", "current_depth_valid",
            ])
            writer.writeheader()
    jump_pair_frames = sorted({int(row["current_frame_index"]) for row in jump_rows})
    if not jump_pair_frames:
        peak_previous = np.unravel_index(np.nanargmax(displacements), displacements.shape)[0]
        jump_pair_frames = [int(peak_previous + 1)]
    jump_manifest = []
    for current in jump_pair_frames:
        previous = current - 1
        flagged = jump_mask[previous]
        if not flagged.any() and not jump_rows:
            flagged[int(np.nanargmax(displacements[previous]))] = True
        pair = []
        marker_text = (f"red=step>{TRACK_JUMP_PX:g}px" if jump_rows
                       else "red=max step; no >30px events")
        for index in (previous, current):
            bgr = cv2.imread(str(episode / rows[index]["colors"]["color_0"]), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pair.append(draw_tracks(
                rgb, tracks[index], visibility[index], depth_valid[index],
                f"idx={index} t={times[index]:.4f}s {marker_text}",
                flagged=flagged))
        filename = f"idx_{previous:04d}_to_{current:04d}.jpg"
        cv2.imwrite(str(output / "tracking_jump_rgb_pairs" / filename), np.hstack(pair))
        jump_manifest.append({
            "previous_frame_index": previous, "current_frame_index": current,
            "flagged_point_ids": np.flatnonzero(flagged).astype(int).tolist(),
            "max_step_px": float(np.nanmax(displacements[previous])),
            "selection_reason": "相邻位移>30px" if jump_rows else "无阈值事件，标记全段最大相邻位移点",
            "file": f"tracking_jump_rgb_pairs/{filename}",
        })
    write_json(output / "tracking_jump_rgb_manifest.json", jump_manifest)

    contact_indices = sorted(set([0, count - 1, *range(0, count, 5)]))
    tiles = []
    for index in contact_indices:
        bgr = cv2.imread(str(episode / rows[index]["colors"]["color_0"]), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = draw_tracks(rgb, tracks[index], visibility[index], depth_valid[index],
                            f"idx={index} t={times[index]:.3f}s vis={int(visibility[index].sum())} valid={int(validity[index].sum())}")
        tiles.append(cv2.resize(image, (320, 240)))
    columns = 5
    contact_rows = []
    for start in range(0, len(tiles), columns):
        part = tiles[start:start + columns]
        if len(part) < columns:
            part += [np.full_like(tiles[0], 245)] * (columns - len(part))
        contact_rows.append(np.hstack(part))
    cv2.imwrite(str(output / "tracking_contact_sheet.jpg"), np.vstack(contact_rows))

    peak_psi = int(np.argmax(np.abs(values["psi_rad"])))
    peak_twist_over_d = int(np.argmax(np.abs(values["twist_over_d"])))
    summary = {
        "status": "stage1_fk_tracking_diagnostics_only",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "frame_count": count, "reference_frame_index": reference,
        "reference_is_user_confirmed": False,
        "source_time_range_s": [float(times[0]), float(times[-1])],
        "fk": {
            "direct_vs_mujoco_max_position_error_m": float(position_error.max()),
            "direct_vs_mujoco_max_rotation_error_rad": float(rotation_error.max()),
            "joint_limit_violation_count": len(limit_violations), "joint_limit_violations": limit_violations,
            "distance_range_m": [float(values["d"].min()), float(values["d"].max())],
            "new_psi_range_deg": [float(values["psi_deg"].min()), float(values["psi_deg"].max())],
            "new_twist_over_d_range_rad_per_m": [float(values["twist_over_d"].min()), float(values["twist_over_d"].max())],
            "new_shear_over_d_range": [float(values["shear_over_d"].min()), float(values["shear_over_d"].max())],
            "max_abs_new_psi": {"frame_index": peak_psi, "record_idx": int(rows[peak_psi]["idx"]),
                                "source_time_s": float(times[peak_psi]), "value_deg": float(values["psi_deg"][peak_psi])},
            "max_abs_new_twist_over_d": {"frame_index": peak_twist_over_d, "record_idx": int(rows[peak_twist_over_d]["idx"]),
                                         "source_time_s": float(times[peak_twist_over_d]),
                                         "value_rad_per_m": float(values["twist_over_d"][peak_twist_over_d])},
            "new_psi_jump_gt20deg_pair_count": len(jump_current),
            "max_abs_adjacent_new_psi_change_deg": max_psi_row["new_psi_abs_change_deg"],
            "max_adjacent_pair": [max_psi_row["previous_frame_index"], max_psi_row["current_frame_index"]],
            "principal_log_range_deg": [float(principal_deg.min()), float(principal_deg.max())],
        },
        "tracking": {
            "point_count": 100,
            "model_visible_count_min_max": [int(visibility.sum(axis=1).min()), int(visibility.sum(axis=1).max())],
            "depth_valid_count_min_max": [int(depth_valid.sum(axis=1).min()), int(depth_valid.sum(axis=1).max())],
            "valid_both_count_min_max": [int(validity.sum(axis=1).min()), int(validity.sum(axis=1).max())],
            "jump_review_threshold_px": TRACK_JUMP_PX,
            "jump_threshold_provenance": "仅为本段逐点相邻位移复核阈值；不是描述子参数，不删点、不改轨迹",
            "jump_event_count": len(jump_rows), "jump_pair_count": len(jump_rows) and len(jump_pair_frames),
            "max_adjacent_track_step_px": float(np.nanmax(displacements)),
            "rgb_pair_export_if_no_threshold_jump": True,
        },
        "definitions": definitions,
        "mapping_checks": mapping,
        "inputs": {
            "episode_data_json": episode / "data.json", "episode_data_sha256": sha256(episode / "data.json"),
            "session_metadata": args.session_metadata.resolve(),
            "session_metadata_sha256": sha256(args.session_metadata.resolve()),
            "perception_directory": perception,
            "perception_arrays_sha256": sha256(perception / "perception_arrays.npz"),
            "urdf": args.urdf.resolve(), "urdf_sha256": sha256(args.urdf.resolve()),
            "sdk_source": args.sdk_source.resolve(), "sdk_source_sha256": sha256(args.sdk_source.resolve()),
        },
        "not_computed": ["visual_descriptors", "correlations", "bootstrap", "validation_success_or_failure"],
    }
    write_json(output / "stage1_diagnostic_summary.json", summary)
    write_json(output / "code_version.json", {
        "script": Path(__file__).resolve(), "script_sha256": sha256(Path(__file__).resolve()),
        "fk_real_hands_sha256": sha256(Path("fk_real_hands.py").resolve()),
        "new_fk_math_source_sha256": sha256(Path("g1_fk_reference.py").resolve()),
        "python": __import__("sys").version, "numpy": np.__version__, "mujoco": mujoco.__version__,
    })
    (output / "README.md").write_text(
        "# dual1215 第1步 FK 与跟踪诊断\n\n"
        "- 复用既有G1 URDF链式FK、MuJoCo交叉核对、dual1214主值SO(3) Log及新扭转/剪切定义；参考帧改为idx0。\n"
        "- 仅导出掌心距离、ψ/d、新剪切及跟踪深度/可见性/跳点诊断；没有描述子、相关、bootstrap或验证结论。\n"
        "- 跟踪跳点以相邻位移>30 px作复核标记，不删点、不改轨迹；无阈值事件时仍导出最大位移帧对。\n"
        "- 所有参考和后续锚点均为助手候选，待用户确认。深度保持uint16原始值，不补值。\n",
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
