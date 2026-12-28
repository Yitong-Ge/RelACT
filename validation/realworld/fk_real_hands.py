# 2026-12-14 16:12:30 基于采集项目原始G1 URDF和实测states计算躯干系双手掌FK及固定参考轴相对指标。
# 2026-12-14 16:16:33 修正MuJoCo body ID读取，并在数值输出前创建独立新目录。
# 2026-12-14 16:18:47 缩短三联曲线纵轴标题，消除左侧标签拥挤；数值定义不变。
"""只读真机FK复核；不使用actions、仿真关节轨迹、默认外参或自行编写的机器人几何。"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ARM_JOINTS = {
    "left": ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
             "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"],
    "right": ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
              "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"],
}
METADATA_NAMES = {
    "left": ["kLeftShoulderPitch", "kLeftShoulderRoll", "kLeftShoulderYaw", "kLeftElbow",
             "kLeftWristRoll", "kLeftWristPitch", "kLeftWristyaw"],
    "right": ["kRightShoulderPitch", "kRightShoulderRoll", "kRightShoulderYaw", "kRightElbow",
              "kRightWristRoll", "kRightWristPitch", "kRightWristYaw"],
}
SDK_INDICES = {"left": list(range(15, 22)), "right": list(range(22, 29))}
WRIST_LINKS = {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}
PALM_LINKS = {"left": "left_hand_palm_link", "right": "right_hand_palm_link"}
PALM_FIXED_JOINTS = {"left": "left_hand_palm_joint", "right": "right_hand_palm_joint"}


def sha256_file(path: Path) -> str:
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


def axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    return Rotation.from_rotvec(np.asarray(axis, dtype=np.float64) * angle).as_matrix()


def origin_transform(joint) -> np.ndarray:
    origin = joint.find("origin")
    xyz = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
    rpy = np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    transform[:3, 3] = xyz
    return transform


def direct_arm_fk(urdf_root, side: str, q: np.ndarray) -> np.ndarray:
    joints = {joint.attrib["name"]: joint for joint in urdf_root.findall("joint")}
    transform = np.eye(4)
    for name, angle in zip(ARM_JOINTS[side], q):
        joint = joints[name]
        transform = transform @ origin_transform(joint)
        axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
        transform[:3, :3] = transform[:3, :3] @ axis_rotation(axis, float(angle))
    transform = transform @ origin_transform(joints[PALM_FIXED_JOINTS[side]])
    return transform


def load_mujoco_model(urdf_path: Path):
    root = ET.parse(urdf_path).getroot()
    compiler = root.find("mujoco/compiler")
    if compiler is not None:
        compiler.attrib["meshdir"] = "."
    assets = {f"meshes/{path.name}": path.read_bytes() for path in (urdf_path.parent / "meshes").glob("*.STL")}
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)
    return root, model


def body_pose(data, model, name: str) -> np.ndarray:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0:
        raise RuntimeError(f"MuJoCo中缺少body: {name}")
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(data.xmat[body_id]).reshape(3, 3)
    transform[:3, 3] = data.xpos[body_id]
    return transform


def mujoco_palm_fk(data, model, side: str, palm_offset: np.ndarray) -> np.ndarray:
    torso = body_pose(data, model, "torso_link")
    wrist = body_pose(data, model, WRIST_LINKS[side])
    palm_world = wrist.copy()
    palm_world[:3, 3] = wrist[:3, 3] + wrist[:3, :3] @ palm_offset
    relative = np.linalg.inv(torso) @ palm_world
    return relative


def validate_model_and_metadata(urdf_root, metadata: dict, sdk_source: str) -> dict:
    joints = {joint.attrib["name"]: joint for joint in urdf_root.findall("joint")}
    checks = {}
    for side in ("left", "right"):
        if metadata["joint_names"][side + "_arm"] != METADATA_NAMES[side]:
            raise RuntimeError(f"{side} states关节名称顺序与预期SDK顺序不一致")
        chain = []
        link = PALM_LINKS[side]
        while link != "torso_link":
            candidates = [joint for joint in joints.values() if joint.find("child").attrib["link"] == link]
            if len(candidates) != 1:
                raise RuntimeError(f"URDF中{link}的父关节不唯一")
            joint = candidates[0]
            chain.append(joint.attrib["name"])
            link = joint.find("parent").attrib["link"]
        chain.reverse()
        expected = [*ARM_JOINTS[side], PALM_FIXED_JOINTS[side]]
        if chain != expected:
            raise RuntimeError(f"{side} URDF躯干到手掌链条顺序不匹配: {chain}")
        for enum_name, index in zip(METADATA_NAMES[side], SDK_INDICES[side]):
            pattern = rf"\b{re.escape(enum_name)}\s*=\s*(\d+)"
            match = re.search(pattern, sdk_source)
            if match is None or int(match.group(1)) != index:
                raise RuntimeError(f"SDK枚举{enum_name}与预期索引{index}不一致")
        checks[side] = {
            "metadata_names": METADATA_NAMES[side], "sdk_indices": SDK_INDICES[side],
            "urdf_chain_from_torso": chain, "palm_link": PALM_LINKS[side],
            "palm_fixed_origin": joints[PALM_FIXED_JOINTS[side]].find("origin").attrib,
        }
    return checks


def compute_metrics(poses: np.ndarray, reference: int) -> dict:
    left, right = poses[:, 0], poses[:, 1]
    delta = left[:, :3, 3] - right[:, :3, 3]
    reference_axis = delta[reference] / np.linalg.norm(delta[reference])
    axial = delta @ reference_axis
    perpendicular = delta - axial[:, None] * reference_axis
    offset = np.linalg.norm(perpendicular, axis=1)
    twist = np.empty(len(poses))
    for index in range(len(poses)):
        relative_rotation = right[index, :3, :3] @ left[index, :3, :3].T
        twist[index] = reference_axis @ Rotation.from_matrix(relative_rotation).as_rotvec()
    return {
        "distance_m": np.linalg.norm(delta, axis=1), "relative_twist_rad": twist,
        "relative_twist_deg": np.degrees(twist), "offset_perpendicular_m": offset,
        "reference_axis_torso": reference_axis, "delta_left_minus_right_torso_m": delta,
        "axial_component_m": axial, "perpendicular_vector_torso_m": perpendicular,
    }


def save_csv(path: Path, rows: list[dict], poses: np.ndarray, metrics: dict) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        fields = list(rows[0]) + [
            f"{side}_palm_{axis}_torso_m" for side in ("left", "right") for axis in "xyz"
        ] + [
            "palm_distance_m", "relative_twist_about_idx158_axis_deg",
            "offset_perpendicular_to_idx158_axis_m",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            for side, side_index in (("left", 0), ("right", 1)):
                for axis in range(3):
                    row[f"{side}_palm_{'xyz'[axis]}_torso_m"] = float(poses[index, side_index, axis, 3])
            row["palm_distance_m"] = float(metrics["distance_m"][index])
            row["relative_twist_about_idx158_axis_deg"] = float(metrics["relative_twist_deg"][index])
            row["offset_perpendicular_to_idx158_axis_m"] = float(metrics["offset_perpendicular_m"][index])
            writer.writerow(row)


def save_plot(path: Path, times: np.ndarray, metrics: dict, reference: int,
              segment_start: int, segment_end: int) -> None:
    surface, ink, muted, grid, blue = "#fcfcfb", "#242424", "#656565", "#e1e0d9", "#2a78d6"
    fig, axes = plt.subplots(3, 1, figsize=(14.5, 9.5), sharex=True, facecolor=surface)
    series = ((metrics["distance_m"] * 1000.0, "Palm distance (mm)"),
              (metrics["relative_twist_deg"], "Relative twist (deg)"),
              (metrics["offset_perpendicular_m"] * 1000.0, "Perpendicular offset (mm)"))
    for row, (ax, (values, ylabel)) in enumerate(zip(axes, series)):
        ax.set_facecolor(surface)
        ax.axvspan(times[segment_start], times[segment_end], color="#efeee8", zorder=0)
        ax.axvline(times[reference], color=muted, linewidth=0.8, zorder=1)
        ax.plot(times, values, color=blue, linewidth=1.1)
        ax.set_ylabel(ylabel, color=ink)
        ax.grid(True, color=grid, linewidth=0.55, linestyle="-")
        ax.tick_params(colors=muted, labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(grid)
            spine.set_linewidth(0.65)
        ax.margins(x=0, y=0.12)
        if row == 0:
            ax.text(times[segment_start] + 0.5, 0.96, "Current visual segment: idx 132–264",
                    transform=ax.get_xaxis_transform(), color=muted, fontsize=9, va="top")
            ax.text(times[reference] + 0.35, 0.80, "idx158 fixed-axis reference",
                    transform=ax.get_xaxis_transform(), color=muted, fontsize=9, va="top")
    axes[-1].set_xlabel("Camera source time relative to first saved new frame (s)", color=ink)
    fig.suptitle("G1 measured-state FK: palm poses relative to torso_link\n"
                 "URDF links: left_hand_palm_link / right_hand_palm_link; raw estimates, no smoothing",
                 color=ink, fontsize=13, y=0.995)
    fig.text(0.5, 0.005, "The perpendicular offset is anchored to the idx158 axis and is zero at idx158 by definition. Full values are in the CSV twin.",
             ha="center", fontsize=9, color=muted)
    fig.tight_layout(rect=(0, 0.025, 1, 0.94), h_pad=1.4)
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="G1 URDF实测states双手掌FK与固定参考轴相对指标")
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--sdk-source", type=Path, required=True)
    parser.add_argument("--reference-index", type=int, default=158)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    episode_path = args.episode.resolve()
    urdf_path = args.urdf.resolve()
    sdk_path = args.sdk_source.resolve()
    output = args.output.resolve()
    document = json.loads(episode_path.read_text(encoding="utf-8"))
    rows = document["data"]
    if not 0 <= args.reference_index < len(rows):
        raise RuntimeError("参考索引超出当前保存帧范围")
    sdk_source = sdk_path.read_text(encoding="utf-8")
    urdf_root, model = load_mujoco_model(urdf_path)
    model_checks = validate_model_and_metadata(urdf_root, document["info"], sdk_source)
    data = mujoco.MjData(model)
    joints_urdf = {joint.attrib["name"]: joint for joint in urdf_root.findall("joint")}
    palm_offsets = {side: np.fromstring(joints_urdf[PALM_FIXED_JOINTS[side]].find("origin").attrib["xyz"], sep=" ")
                    for side in ("left", "right")}
    count = len(rows)
    poses_direct = np.full((count, 2, 4, 4), np.nan)
    poses_mujoco = np.full_like(poses_direct, np.nan)
    measured_q = np.full((count, 2, 7), np.nan)
    frame_rows = []
    limit_violations = []
    for index, row in enumerate(rows):
        frame_row = {
            "frame_index": index, "record_idx": int(row["idx"]),
            "record_loop_sequence": int(row["record_metadata"]["record_loop"]["sequence"]),
            "record_loop_monotonic_ns": int(row["record_metadata"]["record_loop"]["monotonic_ns"]),
            "color_source_timestamp_ms": float(row["record_metadata"]["images"]["color_0"]["source_timestamp"]),
            "color_source_frame_number": int(row["record_metadata"]["images"]["color_0"]["source_frame_number"]),
            "robot_local_receive_monotonic_ns": int(row["record_metadata"]["robot_state"]["local_receive_monotonic_ns"]),
        }
        frame_rows.append(frame_row)
        data.qpos[:] = 0.0
        for side_index, side in enumerate(("left", "right")):
            q = np.asarray(row["states"][side + "_arm"]["qpos"], dtype=np.float64)
            body_q = np.asarray(row["states"]["body"]["qpos"], dtype=np.float64)[SDK_INDICES[side]]
            if q.shape != (7,) or not np.isfinite(q).all() or not np.array_equal(q, body_q):
                raise RuntimeError(f"帧{index} {side}实测臂关节与body SDK索引切片不一致")
            measured_q[index, side_index] = q
            for joint_name, value in zip(ARM_JOINTS[side], q):
                joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                data.qpos[model.jnt_qposadr[joint_id]] = value
                limit = joints_urdf[joint_name].find("limit")
                if limit is not None and not float(limit.attrib["lower"]) <= value <= float(limit.attrib["upper"]):
                    limit_violations.append({"frame_index": index, "side": side, "joint": joint_name, "value": value,
                                             "lower": float(limit.attrib["lower"]), "upper": float(limit.attrib["upper"])})
            poses_direct[index, side_index] = direct_arm_fk(urdf_root, side, q)
        mujoco.mj_forward(model, data)
        for side_index, side in enumerate(("left", "right")):
            poses_mujoco[index, side_index] = mujoco_palm_fk(data, model, side, palm_offsets[side])
    position_error = np.linalg.norm(poses_direct[:, :, :3, 3] - poses_mujoco[:, :, :3, 3], axis=-1)
    rotation_error = np.empty((count, 2))
    for index in range(count):
        for side in range(2):
            relative = poses_direct[index, side, :3, :3] @ poses_mujoco[index, side, :3, :3].T
            rotation_error[index, side] = np.linalg.norm(Rotation.from_matrix(relative).as_rotvec())
    if not np.isfinite(poses_direct).all() or position_error.max() > 1e-8 or rotation_error.max() > 1e-8:
        raise RuntimeError(f"FK交叉验证失败: position={position_error.max()}, rotation={rotation_error.max()}")
    metrics = compute_metrics(poses_direct, args.reference_index)
    if not all(np.isfinite(value).all() for key, value in metrics.items() if key != "reference_axis_torso"):
        raise RuntimeError("FK相对指标包含非有限值")
    times = np.asarray([row["color_source_timestamp_ms"] for row in frame_rows])
    times = (times - times[0]) / 1000.0
    output.mkdir(parents=True, exist_ok=False)
    save_csv(output / "fk_hand_relative_metrics.csv", frame_rows, poses_direct, metrics)
    np.savez_compressed(
        output / "fk_hand_poses.npz", palm_poses_torso=poses_direct, measured_arm_q_rad=measured_q,
        source_time_s=times, reference_frame_index=np.asarray(args.reference_index),
        reference_axis_torso=metrics["reference_axis_torso"],
        palm_distance_m=metrics["distance_m"], relative_twist_rad=metrics["relative_twist_rad"],
        offset_perpendicular_m=metrics["offset_perpendicular_m"],
        delta_left_minus_right_torso_m=metrics["delta_left_minus_right_torso_m"],
        root_link=np.asarray("torso_link"), left_palm_link=np.asarray(PALM_LINKS["left"]),
        right_palm_link=np.asarray(PALM_LINKS["right"]),
        position_source=np.asarray("states.left_arm.qpos/states.right_arm.qpos; no actions"),
        smoothing=np.asarray("none"))
    key_indices = sorted({0, 132, 158, 185, 211, 264, 516, 532, count - 1})
    key_metrics = []
    for index in key_indices:
        key_metrics.append({
            "frame_index": index, "record_loop_sequence": frame_rows[index]["record_loop_sequence"],
            "source_time_s": float(times[index]), "palm_distance_m": float(metrics["distance_m"][index]),
            "relative_twist_deg": float(metrics["relative_twist_deg"][index]),
            "offset_perpendicular_m": float(metrics["offset_perpendicular_m"][index]),
        })
    summary = {
        "status": "fk_hand_review_complete", "frame_count": count, "reference_frame_index": args.reference_index,
        "source_time_range_s": [float(times[0]), float(times[-1])],
        "root_link": "torso_link", "palm_links": PALM_LINKS,
        "states_source": "states.left_arm.qpos/states.right_arm.qpos；body[15:22]/body[22:29]逐帧完全相等",
        "actions_used": False, "waist_and_leg_angles_applied": False,
        "fixed_axis_definition": "a=normalize(p_left[158]-p_right[158])，在torso_link坐标中固定",
        "twist_definition": "a · Log(R_right @ R_left.T)，有符号弧度；未相对参考角度归零，未平滑",
        "perpendicular_offset_definition": "||Δp-(Δp·a)a||，Δp=p_left-p_right；idx158按定义为0",
        "direct_urdf_vs_mujoco_max_position_error_m": float(position_error.max()),
        "direct_urdf_vs_mujoco_max_rotation_error_rad": float(rotation_error.max()),
        "joint_limit_violation_count": len(limit_violations), "joint_limit_violations": limit_violations,
        "distance_range_m": [float(metrics["distance_m"].min()), float(metrics["distance_m"].max())],
        "relative_twist_range_deg": [float(metrics["relative_twist_deg"].min()), float(metrics["relative_twist_deg"].max())],
        "offset_perpendicular_range_m": [float(metrics["offset_perpendicular_m"].min()), float(metrics["offset_perpendicular_m"].max())],
        "key_metrics": key_metrics, "physical_ground_truth_available": False,
    }
    write_json(output / "fk_summary.json", summary)
    write_json(output / "fk_model_and_joint_mapping.json", {
        "urdf": urdf_path, "urdf_sha256": sha256_file(urdf_path),
        "sdk_source": sdk_path, "sdk_source_sha256": sha256_file(sdk_path),
        "mapping_checks": model_checks,
        "root_note": "用户指定以torso_link为根，因此腰/腿运动不影响该相对坐标结果；不是机器人基座或相机坐标系。",
        "mujoco_note": "仅在内存将compiler meshdir设为'.'以读取原URDF已有网格，没有改写模型几何、关节或坐标变换。",
    })
    write_json(output / "code_version.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "script": Path(__file__).resolve(),
        "script_sha256": sha256_file(Path(__file__).resolve()), "mujoco": mujoco.__version__,
        "numpy": np.__version__, "episode_sha256": sha256_file(episode_path),
    })
    save_plot(output / "fk_hand_relative_metrics.png", times, metrics, args.reference_index, 132, 264)
    readme = f"""# dual1214 G1 实测关节角双手掌 FK 复核

- URDF：`{urdf_path}`，SHA256 `{sha256_file(urdf_path)}`。
- 根坐标系：`torso_link`；左手掌：`left_hand_palm_link`；右手掌：`right_hand_palm_link`。
- 输入只使用608行 `states.left_arm.qpos` 和 `states.right_arm.qpos`，不使用 `actions`。
- SDK依据：左臂索引15–21、右臂22–28；metadata名称顺序、URDF链和body切片均逐项核对一致。
- 直接URDF链式FK与MuJoCo结果最大位置差 {position_error.max():.3e} m，最大旋转差 {rotation_error.max():.3e} rad。
- 固定参考轴：idx158掌心连线；距离、转角和垂直错位共用该轴。
- 转角为 `a·Log(R_right R_left^T)`，单位度，未平滑、未按参考角归零。
- 垂直错位为 `||Δp-(Δp·a)a||`，参考帧按定义为0，不是瞬时掌心连线的垂直错位。
- `fk_hand_relative_metrics.csv` 是逐帧表格；`fk_hand_poses.npz` 保存完整4×4手掌位姿和原始实测关节角。
- 这是URDF FK估计，不是独立实测手掌位姿或相机系外参验证。
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
