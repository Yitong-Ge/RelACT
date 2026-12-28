# 2026-12-16 15:40:07 新建dual1216第0步独立合成符号测试；覆盖大角度初始相对姿态、右手18度公共旋转、正负扭转、左右手剪切和刚体对照，不读取dual1216真机数据。
"""dual1216 theta/beta参考与同一合成RGB-D点云的符号测试；全部通过后才允许冻结分析配置。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from descriptor import deformation_descriptor
from g1_fk_reference import (
    quaternion_from_rotation, rotation_log_batch, rotvec_to_rotation,
)
from perception.real_episode import (
    DESCRIPTOR_COMPONENTS, CameraIntrinsics, RealEpisode, compute_descriptor_series,
    lift_track_sequence, validate_annotations,
)
from g1_fk_diagnostics import new_fk_values


CODE_ROOT = Path(__file__).resolve().parent
BETA_ABS_TOLERANCE = 0.002
RIGID_REF_TOLERANCE = 1e-12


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


def rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    skew = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def quaternion_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, float) / np.linalg.norm(quaternion)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def average_active_rotation(r_l: np.ndarray, r_l0: np.ndarray,
                            r_r: np.ndarray, r_r0: np.ndarray) -> np.ndarray:
    d_l, d_r = r_l @ r_l0.T, r_r @ r_r0.T
    q_l, q_r = quaternion_from_rotation(d_l), quaternion_from_rotation(d_r)
    if float(q_l @ q_r) < 0:
        q_r = -q_r
    q_m = q_l + q_r
    q_m /= np.linalg.norm(q_m)
    return quaternion_to_rotation(q_m)


def project(points: np.ndarray, camera: CameraIntrinsics) -> np.ndarray:
    points = np.asarray(points, float)
    if np.any(points[..., 2] <= 0):
        raise RuntimeError("合成点必须位于相机前方")
    return np.stack([
        camera.fx * points[..., 0] / points[..., 2] + camera.cx,
        camera.fy * points[..., 1] / points[..., 2] + camera.cy,
    ], axis=-1)


def axis_angle(rotation: np.ndarray) -> dict:
    vector = rotation_log_batch(rotation[None])[0]
    angle = float(np.linalg.norm(vector))
    return {
        "rotvec_rad": vector, "angle_rad": angle, "angle_deg": float(np.degrees(angle)),
        "unit_axis": vector / angle if angle > 1e-15 else np.zeros(3),
    }


def reference_values(poses: np.ndarray, f0: np.ndarray) -> dict:
    old, _ = new_fk_values(poses, 0)
    r_l, r_r = poses[:, 0, :3, :3], poses[:, 1, :3, :3]
    psi_fix = np.einsum("ni,ni->n", np.einsum("nij,nj->ni", r_l, old["phi"]), old["a"])
    d = old["d"]
    d0 = float(d[0])
    q = []
    for index in range(len(poses)):
        r_m = average_active_rotation(r_l[index], r_l[0], r_r[index], r_r[0])
        current_frame = r_m @ f0
        q.append(current_frame.T @ (poses[index, 0, :3, 3] - poses[index, 1, :3, 3]))
    q = np.asarray(q)
    s = q[:, 1] - q[0, 1]
    return {
        "psi_fix": psi_fix, "theta_ref": psi_fix / d, "d": d, "d0": d0,
        "q": q, "s": s, "beta_ref": s / (2 * d0), "phi": phi if False else old["phi"],
        "r_rel": old["r_rel"], "a": old["a"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session-metadata", type=Path,
                        default=CODE_ROOT / "frozen_inputs/camera_metadata.json")
    parser.add_argument("--perception-config", type=Path,
                        default=CODE_ROOT / "frozen_inputs/perception_config.json")
    args = parser.parse_args()
    session_metadata = args.session_metadata.resolve()
    perception_config = args.perception_config.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有输出目录：{output}")
    output.mkdir(parents=True)

    metadata = json.loads(session_metadata.read_text(encoding="utf-8"))
    config = json.loads(perception_config.read_text(encoding="utf-8"))
    camera = CameraIntrinsics.from_session(metadata)
    gravity = np.asarray([-0.009654, -0.560322, -0.828219], float)
    gravity /= np.linalg.norm(gravity)
    length, width = 0.25, 0.13
    nx, ny = 41, 31
    origin = np.array([0.0, -0.055, 0.40])
    e1 = np.array([1.0, 0.0, 0.0])
    e1 -= (e1 @ gravity) * gravity
    e1 /= np.linalg.norm(e1)
    e3 = gravity.copy()
    e2 = np.cross(e3, e1)
    f0 = np.stack([e1, e2, e3], axis=1)
    p_l0, p_r0 = origin + 0.5 * length * e1, origin - 0.5 * length * e1
    r_r0 = f0 @ rodrigues(np.array([0.0, 1.0, 0.0]), np.radians(30.0))
    r_rel0 = rodrigues(np.array([0.0, 1.0, 0.0]), np.radians(125.0))
    r_l0 = r_r0 @ r_rel0
    common_rotation = rodrigues(e3, np.radians(18.0))
    u_axis = np.linspace(-0.5 * length, 0.5 * length, nx)
    v_axis = np.linspace(-0.5 * width, 0.5 * width, ny)
    u, v = np.meshgrid(u_axis, v_axis, indexing="xy")
    u, v = u.ravel(), v.ravel()
    reference_points = origin + u[:, None] * e1 + v[:, None] * e2

    case_names = [
        "reference", "twist_left_plus_20deg", "twist_left_minus_20deg",
        "shear_left_plus_4cm", "shear_left_minus_4cm",
        "shear_right_plus_4cm", "shear_right_minus_4cm",
        "rigid_common_translation", "rigid_common_vertical_rotation_20deg",
    ]
    count = len(case_names)
    poses = np.tile(np.eye(4), (count, 2, 1, 1))
    poses[0, 0, :3, :3], poses[0, 1, :3, 3] = r_l0, p_l0
    poses[0, 1, :3, :3], poses[0, 1, :3, 3] = r_r0, p_r0
    # 上一行分别显式设置参考左掌旋转和位置，避免任何隐式初始化。
    poses[0, 0, :3, 3] = p_l0
    exact_points = [reference_points]
    expected_shear = {"reference": 0.0}
    for index, angle in ((1, np.radians(20.0)), (2, np.radians(-20.0))):
        basis = common_rotation @ f0
        e1_t, e2_t, e3_t = basis.T
        p_l = origin + common_rotation @ (p_l0 - origin)
        p_r = origin + common_rotation @ (p_r0 - origin)
        r_r = common_rotation @ r_r0
        r_l = rodrigues(e1_t, angle) @ common_rotation @ r_l0
        poses[index, 0, :3, :3], poses[index, 1, :3, :3] = r_l, r_r
        poses[index, 0, :3, 3], poses[index, 1, :3, 3] = p_l, p_r
        phi_surface = (u + 0.5 * length) / length * angle
        exact_points.append(
            origin + u[:, None] * e1_t
            + (v * np.cos(phi_surface))[:, None] * e2_t
            + (v * np.sin(phi_surface))[:, None] * e3_t
        )
    for index, left_shift, right_shift in (
        (3, 0.04, 0.0), (4, -0.04, 0.0), (5, 0.0, 0.04), (6, 0.0, -0.04),
    ):
        p_l = p_l0 + left_shift * e2
        p_r = p_r0 + right_shift * e2
        poses[index, 0, :3, :3], poses[index, 1, :3, :3] = r_l0, r_r0
        poses[index, 0, :3, 3], poses[index, 1, :3, 3] = p_l, p_r
        fraction = (u + 0.5 * length) / length
        shift = right_shift + fraction * (left_shift - right_shift)
        exact_points.append(reference_points + shift[:, None] * e2)
        expected_shear[case_names[index]] = (left_shift - right_shift) / (2 * length)
    common_translation = 0.02 * e1 - 0.015 * e2 + 0.01 * e3
    poses[7, 0, :3, :3], poses[7, 1, :3, :3] = r_l0, r_r0
    poses[7, 0, :3, 3], poses[7, 1, :3, 3] = p_l0 + common_translation, p_r0 + common_translation
    exact_points.append(reference_points + common_translation)
    rigid_rotation = rodrigues(e3, np.radians(20.0))
    poses[8, 0, :3, :3], poses[8, 1, :3, :3] = rigid_rotation @ r_l0, rigid_rotation @ r_r0
    poses[8, 0, :3, 3] = origin + rigid_rotation @ (p_l0 - origin)
    poses[8, 1, :3, 3] = origin + rigid_rotation @ (p_r0 - origin)
    exact_points.append(origin + (reference_points - origin) @ rigid_rotation.T)
    exact_points = np.asarray(exact_points)
    references = reference_values(poses, f0)
    if not np.allclose(references["r_rel"][0], r_rel0, atol=1e-12):
        raise RuntimeError("合成R_rel(0)不是预定125度")

    episode = object.__new__(RealEpisode)
    episode.camera = camera
    episode.depth_scale_m = 0.001
    episode.metadata = {"session_id": "dual1216_synthetic_sign_v1"}
    episode.frames = [
        SimpleNamespace(source_time_s=float(index), color_identity=f"synthetic:color:{index}")
        for index in range(count)
    ]
    tracks = project(exact_points, camera)
    anchor_pixels = project(poses[:, :, :3, 3], camera)
    raw_depths = []
    for index in range(count):
        depth = np.zeros((camera.height, camera.width), np.uint16)
        rounded = np.rint(tracks[index]).astype(int)
        if np.any(rounded < 0) or np.any(rounded[:, 0] >= camera.width) or np.any(rounded[:, 1] >= camera.height):
            raise RuntimeError(f"{case_names[index]}跟踪点投影越界")
        if len(np.unique(rounded, axis=0)) != len(rounded):
            raise RuntimeError(f"{case_names[index]}跟踪点取整后发生像素碰撞")
        depth[rounded[:, 1], rounded[:, 0]] = np.floor(exact_points[index, :, 2] * 1000).astype(np.uint16)
        anchors = np.rint(anchor_pixels[index]).astype(int)
        if np.any(anchors < 0) or np.any(anchors[:, 0] >= camera.width) or np.any(anchors[:, 1] >= camera.height):
            raise RuntimeError(f"{case_names[index]}锚点投影越界")
        depth[anchors[:, 1], anchors[:, 0]] = np.floor(poses[index, :, :3, 3][:, 2] * 1000).astype(np.uint16)
        raw_depths.append(depth)
    annotations = {
        "schema_version": "real_rgbd_visual_annotations_v1",
        "session_id": episode.metadata["session_id"], "reference_frame_index": 0,
        "reference_source_identity": episode.frames[0].color_identity,
        "sam_prompts": {"positive_points": [[int(round(camera.cx)), int(round(camera.cy))]]},
        "grasp_keyframes": [
            {
                "frame_index": index, "source_identity": episode.frames[index].color_identity,
                "left_xy": anchor_pixels[index, 0].tolist(), "right_xy": anchor_pixels[index, 1].tolist(),
            } for index in range(count)
        ],
    }
    validate_annotations(annotations, episode)
    lifted = lift_track_sequence(raw_depths, tracks, np.ones((count, len(u)), bool), 0, episode, config)
    if not lifted["validity"].all():
        raise RuntimeError("合成RGB-D出现无效点")
    pipeline = compute_descriptor_series(episode, annotations, lifted, raw_depths, 0, gravity, config)
    if not pipeline["valid"].all():
        raise RuntimeError(f"合成描述子管线失败：{pipeline['invalid_reason'].tolist()}")

    rows = []
    for index, case in enumerate(case_names):
        direct = deformation_descriptor(
            exact_points[0], exact_points[index], np.ones(len(u)),
            poses[index, 0, :3, 3], poses[index, 1, :3, 3], g_up=gravity,
        )
        values = dict(zip(DESCRIPTOR_COMPONENTS, pipeline["values"][index]))
        expected_beta = expected_shear.get(case, 0.0)
        row = {
            "case": case, "theta_ref_rad_per_m": references["theta_ref"][index],
            "psi_fix_deg": float(np.degrees(references["psi_fix"][index])),
            "beta_ref": references["beta_ref"][index], "expected_beta_ref": expected_beta,
            "direct_exact_theta_per_m": direct["theta"], "direct_exact_beta": direct["beta"],
            "pipeline_theta_per_m": values["theta"], "pipeline_beta": values["beta"],
            "direct_beta_abs_error": abs(direct["beta"] - references["beta_ref"][index]),
            "pipeline_beta_abs_error": abs(values["beta"] - references["beta_ref"][index]),
        }
        rows.append(row)
    twist_rows = rows[1:3]
    shear_rows = rows[3:7]
    rigid_rows = rows[7:9]
    checks = {
        "twist_theta_ref_and_direct_theta_same_sign": all(
            row["theta_ref_rad_per_m"] * row["direct_exact_theta_per_m"] > 0 for row in twist_rows
        ),
        "twist_theta_ref_and_pipeline_theta_same_sign": all(
            row["theta_ref_rad_per_m"] * row["pipeline_theta_per_m"] > 0 for row in twist_rows
        ),
        "twist_psi_fix_recovers_input_20deg": all(
            abs(abs(row["psi_fix_deg"]) - 20.0) < 1e-10 for row in twist_rows
        ),
        "shear_beta_ref_equals_predefined_formula": all(
            abs(row["beta_ref"] - row["expected_beta_ref"]) < 1e-12 for row in shear_rows
        ),
        "shear_direct_beta_same_sign_and_close": all(
            row["beta_ref"] * row["direct_exact_beta"] > 0
            and row["direct_beta_abs_error"] <= BETA_ABS_TOLERANCE for row in shear_rows
        ),
        "shear_pipeline_beta_same_sign_and_close": all(
            row["beta_ref"] * row["pipeline_beta"] > 0
            and row["pipeline_beta_abs_error"] <= BETA_ABS_TOLERANCE for row in shear_rows
        ),
        "rigid_theta_ref_zero": all(abs(row["theta_ref_rad_per_m"]) <= RIGID_REF_TOLERANCE for row in rigid_rows),
        "rigid_beta_ref_zero": all(abs(row["beta_ref"]) <= RIGID_REF_TOLERANCE for row in rigid_rows),
        "shear_hand_orientations_unchanged": bool(np.allclose(
            poses[3:7, :, :3, :3], poses[0:1, :, :3, :3], rtol=0, atol=0,
        )),
    }
    checks["all_passed"] = all(checks.values())
    result = {
        "schema_version": "dual1216_synthetic_sign_test_v1",
        "scope": "仅合成；未读取dual1216真机episode、描述子、轨迹、关节或标注",
        "construction": {
            "grid": [nx, ny], "length_m": length, "width_m": width,
            "R_rel0": axis_angle(r_rel0), "right_common_rotation": axis_angle(common_rotation),
            "F0_columns_torso": f0, "p_L0": p_l0, "p_R0": p_r0,
            "twist": "D_L=Exp(angle*a_t)D_common；D_R=D_common；线性扭转中面",
            "shear": "e2位移在左右端之间按u线性插值；左右掌朝向不变",
            "right_translation_sign": "beta_ref由pL-pR定义，右手+e2平移对应负beta_ref",
            "rigid_translation_m": common_translation, "rigid_vertical_rotation_deg": 20.0,
        },
        "acceptance_fixed_before_run": {
            "beta_absolute_tolerance": BETA_ABS_TOLERANCE,
            "rigid_reference_absolute_tolerance": RIGID_REF_TOLERANCE,
            "sign": "所有非零扭转和剪切案例均要求参考与精确三维、完整RGB-D视觉描述子同号",
        },
        "results": rows, "checks": checks,
        "sign_conventions_for_preregistration": {
            "theta": "theta_ref=psi_fix/d与视觉theta在正负20度纯相对扭转下同号",
            "beta": "左手+e2使beta_ref和视觉beta为正；左手-e2为负；右手平移符号相反",
            "rigid": "共同平移和共同绕竖直轴20度时theta_ref=beta_ref=0",
        },
        "inputs": {
            "dual1215_camera_metadata_sha256": sha256(session_metadata),
            "dual1215_perception_config_sha256": sha256(perception_config),
        },
        "code": [
            {"path": path, "sha256": sha256(path)} for path in (
                Path(__file__), CODE_ROOT / "descriptor.py", CODE_ROOT / "perception/real_episode.py",
                CODE_ROOT / "g1_fk_diagnostics.py",
                CODE_ROOT / "g1_fk_reference.py",
            )
        ],
    }
    write_json(output / "synthetic_sign_test.json", result)
    print(json.dumps({"output": output / "synthetic_sign_test.json", "results": rows, "checks": checks},
                     ensure_ascii=False, indent=2, default=str))
    if not checks["all_passed"]:
        raise RuntimeError("合成符号测试未全部通过；禁止写入预注册配置和读取真机数据")


if __name__ == "__main__":
    main()
