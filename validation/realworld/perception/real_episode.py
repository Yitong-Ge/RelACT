# 2026-12-14 14:49:38 增加跟踪点与整图深度占比、指定源时间代表帧及仅第一阶段README。
# 2026-12-14 14:39:34 支持外置会话元数据、缺失清单深度按原记录序号显式配对及实际新帧区间裁剪。
# 2026-12-09 16:24:15 修正排除ROI候选计数，并明确视频使用首末真实源时间计算平均帧率。
# 2026-12-09 16:14:56 新增真机RGB-D新帧读取、深度有效性、真实相机反投影、视觉描述子及离线输出。
"""真机 RGB-D 离线视觉验证；不读取仿真网格、Oracle、真值轨迹或机器人FK。"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

import cv2
import numpy as np

from descriptor import deformation_descriptor, grasp_frame, weighted_kabsch


DESCRIPTOR_COMPONENTS = ("alpha", "beta", "theta", "kappa", "e_tot", "g22", "ovalization")
REASON_TRACK_NONFINITE = 1
REASON_OUT_OF_IMAGE = 2
REASON_DEPTH_ZERO = 4
REASON_DEPTH_SATURATED = 8
REASON_DEPTH_OUT_OF_RANGE = 16
REASON_NOT_VISIBLE = 32
REASON_REFERENCE_INVALID = 64


class RealEpisodeError(RuntimeError):
    """真机数据或视觉估计不满足显式输入约束。"""


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    frame: str = "aligned_color_opencv_camera"
    axis_convention: str = "x_right_y_down_z_forward"
    unit: str = "m"

    @classmethod
    def from_session(cls, metadata: dict) -> "CameraIntrinsics":
        try:
            camera = metadata["camera_reception"]["camera_metadata"]
            aligned = camera["aligned_depth"]["intrinsics"]
            color = camera["color"]["intrinsics"]
        except KeyError as error:
            raise RealEpisodeError(f"session_metadata缺少对齐相机内参: {error}") from error
        for name, value in aligned.items():
            if name in {"fx", "fy", "ppx", "ppy"} and not math.isfinite(float(value)):
                raise RealEpisodeError(f"相机内参{name}不是有限数")
        coefficients = np.asarray(aligned.get("distortion_coefficients", []), float)
        if coefficients.size and not np.allclose(coefficients, 0.0, atol=1e-12):
            raise RealEpisodeError("对齐图像仍有非零畸变系数；当前入口拒绝未经去畸变的针孔反投影")
        for aligned_key, color_key in (("fx", "fx"), ("fy", "fy"), ("ppx", "ppx"), ("ppy", "ppy")):
            if not math.isclose(float(aligned[aligned_key]), float(color[color_key]), abs_tol=1e-9):
                raise RealEpisodeError("aligned_depth内参与color内参不一致")
        camera_model = cls(
            width=int(aligned["width"]), height=int(aligned["height"]),
            fx=float(aligned["fx"]), fy=float(aligned["fy"]),
            cx=float(aligned["ppx"]), cy=float(aligned["ppy"]))
        if camera_model.width <= 0 or camera_model.height <= 0 or camera_model.fx <= 0 or camera_model.fy <= 0:
            raise RealEpisodeError("相机尺寸或焦距无效")
        return camera_model


@dataclass(frozen=True)
class FrameRef:
    frame_index: int
    record_position: int
    record_idx: int
    color_path: str
    declared_depth_path: str
    depth_path: str
    depth_path_rule: str
    record_loop_sequence: int
    color_identity: str
    depth_identity: str
    color_source_frame_number: int
    depth_source_frame_number: int
    color_source_timestamp_ms: float
    depth_source_timestamp_ms: float
    source_time_s: float
    server_bundle_sequence: int


class RealEpisode:
    """只读解析 research_recording_v1，并按两个源identity共同去重。"""

    def __init__(self, episode_dir: Path, max_rgb_depth_gap_ms: float = 50.0,
                 session_metadata: Path | None = None):
        self.episode_dir = Path(episode_dir).resolve()
        self.data_path = self.episode_dir / "data.json"
        self.metadata_path = (Path(session_metadata).resolve() if session_metadata is not None
                              else self.episode_dir / "session_metadata.json")
        if not self.data_path.is_file() or not self.metadata_path.is_file():
            raise RealEpisodeError("必须有episode/data.json及显式指定的session_metadata.json")
        with self.data_path.open("r", encoding="utf-8") as stream:
            self.data = json.load(stream)
        with self.metadata_path.open("r", encoding="utf-8") as stream:
            self.metadata = json.load(stream)
        if self.metadata.get("schema_version") != "research_recording_v1":
            raise RealEpisodeError("仅接受已核对的research_recording_v1会话格式")
        if self.data.get("info", {}).get("session_id") != self.metadata.get("session_id"):
            raise RealEpisodeError("data.json与session_metadata.json的session_id不一致")
        if self.data.get("info", {}).get("image", {}).get("color_space") != "BGR":
            raise RealEpisodeError("未确认JPEG颜色空间为BGR，拒绝猜测RGB/BGR转换")
        if self.data.get("info", {}).get("depth", {}).get("unit") != "mm":
            raise RealEpisodeError("当前真机入口要求data.json明确记录深度单位mm")
        camera = self.metadata["camera_reception"]["camera_metadata"]
        if camera.get("stored_depth_unit") != "mm" or not math.isclose(
                float(camera.get("stored_depth_scale_m_per_unit", 0.0)), 0.001, abs_tol=1e-12):
            raise RealEpisodeError("会话存储深度必须为uint16 mm且比例0.001 m/unit")
        if camera.get("stored_depth_dtype") != "uint16":
            raise RealEpisodeError("会话存储深度类型不是uint16")
        self.depth_scale_m = float(camera["stored_depth_scale_m_per_unit"])
        self.camera = CameraIntrinsics.from_session(self.metadata)
        self.max_rgb_depth_gap_ms = float(max_rgb_depth_gap_ms)
        self.frames, self.discovery = self._discover_new_frames()

    def _image_metadata(self, row: dict, kind: str) -> dict:
        key = "color_0" if kind == "colors" else "depth_0"
        try:
            file_path = row[kind][key]
            image_meta = row["record_metadata"]["images"][key]
            return {"path": file_path, **image_meta}
        except KeyError as error:
            raise RealEpisodeError(f"记录缺少{key}路径或源元数据: {error}") from error

    def _discover_new_frames(self) -> tuple[list[FrameRef], dict]:
        rows = self.data.get("data")
        if not isinstance(rows, list) or not rows:
            raise RealEpisodeError("data.json的data必须是非空记录数组")
        seen_color: set[str] = set()
        seen_depth: set[str] = set()
        seen_paths: set[str] = set()
        selected: list[FrameRef] = []
        duplicate_rows = 0
        unpaired_rows = 0
        new_flag_mismatch_rows = 0
        recovered_depth_paths = 0
        all_color_paths: set[str] = set()
        all_depth_paths: set[str] = set()
        first_timestamp = None
        previous_timestamp = None
        for position, row in enumerate(rows):
            color = self._image_metadata(row, "colors")
            depth = self._image_metadata(row, "depths")
            all_color_paths.add(color["path"])
            all_depth_paths.add(depth["path"])
            for stream in (color, depth):
                if not stream.get("source_identity") or stream.get("source_frame_number") is None:
                    raise RealEpisodeError(f"记录{position}缺少source_identity或source_frame_number")
                if stream.get("source_timestamp_unit") != "ms" or not math.isfinite(float(stream["source_timestamp"])):
                    raise RealEpisodeError(f"记录{position}缺少有限的真实源时间戳(ms)")
            color_is_new = color["source_identity"] not in seen_color
            depth_is_new = depth["source_identity"] not in seen_depth
            seen_color.add(color["source_identity"])
            seen_depth.add(depth["source_identity"])
            actual_new_pair = color_is_new and depth_is_new
            flagged_pair = bool(color.get("is_new_source_frame")) and bool(depth.get("is_new_source_frame"))
            if actual_new_pair != flagged_pair:
                new_flag_mismatch_rows += 1
            if not actual_new_pair:
                if color_is_new or depth_is_new:
                    unpaired_rows += 1
                else:
                    duplicate_rows += 1
                continue
            if color.get("server_session_id") != depth.get("server_session_id"):
                raise RealEpisodeError(f"记录{position}的RGB与深度来自不同server会话")
            if color.get("server_bundle_sequence") != depth.get("server_bundle_sequence"):
                raise RealEpisodeError(f"记录{position}的RGB与深度bundle序号不一致")
            color_timestamp = float(color["source_timestamp"])
            depth_timestamp = float(depth["source_timestamp"])
            if abs(color_timestamp - depth_timestamp) > self.max_rgb_depth_gap_ms:
                raise RealEpisodeError(f"记录{position}的RGB与深度源时间戳差超过{self.max_rgb_depth_gap_ms} ms")
            if previous_timestamp is not None and color_timestamp <= previous_timestamp:
                raise RealEpisodeError(f"记录{position}的实际新RGB源时间戳非递增；拒绝静默重排")
            previous_timestamp = color_timestamp
            if first_timestamp is None:
                first_timestamp = color_timestamp
            self._resolve_image_path(color["path"])
            depth_path, depth_rule = self._resolve_depth_reference(row, depth["path"])
            if depth_rule != "manifest":
                recovered_depth_paths += 1
            for relative_path in (color["path"], depth_path):
                if relative_path in seen_paths:
                    raise RealEpisodeError(f"不同实际新帧引用了相同文件{relative_path}，拒绝覆盖或误读")
                seen_paths.add(relative_path)
            selected.append(FrameRef(
                frame_index=len(selected), record_position=position, record_idx=int(row["idx"]),
                color_path=color["path"], declared_depth_path=depth["path"], depth_path=depth_path,
                depth_path_rule=depth_rule,
                record_loop_sequence=int(row["record_metadata"]["record_loop"]["sequence"]),
                color_identity=color["source_identity"], depth_identity=depth["source_identity"],
                color_source_frame_number=int(color["source_frame_number"]),
                depth_source_frame_number=int(depth["source_frame_number"]),
                color_source_timestamp_ms=color_timestamp, depth_source_timestamp_ms=depth_timestamp,
                source_time_s=(color_timestamp - first_timestamp) / 1000.0,
                server_bundle_sequence=int(color["server_bundle_sequence"])))
        if not selected:
            raise RealEpisodeError("没有同时包含新RGB和新深度的帧")
        report = {
            "record_row_count": len(rows), "unique_new_rgbd_frame_count": len(selected),
            "duplicate_reference_row_count": duplicate_rows,
            "unpaired_new_stream_row_count": unpaired_rows,
            "new_flag_mismatch_row_count": new_flag_mismatch_rows,
            "unique_color_identity_count": len(seen_color), "unique_depth_identity_count": len(seen_depth),
            "unique_color_paths_referenced": len(all_color_paths),
            "unique_depth_paths_referenced": len(all_depth_paths),
            "depth_path_recovered_by_record_sequence_count": recovered_depth_paths,
            "depth_path_rule": "仅在清单路径缺失时，使用record_loop.sequence定位depths/{sequence:06d}_depth_0.png；命中规则逐帧保存",
            "session_metadata_path": str(self.metadata_path),
            "selection_rule": "保留color_0与depth_0的source_identity均首次出现的记录；其余不作为新RGB-D图像",
            "time_rule": "source_time_s=(color source_timestamp[ms]-首帧值)/1000；绝不使用idx/30",
        }
        return selected, report

    def _resolve_image_path(self, relative_path: str) -> Path:
        path = (self.episode_dir / relative_path).resolve()
        if not path.is_relative_to(self.episode_dir) or not path.is_file():
            raise RealEpisodeError(f"图像文件不存在或越过episode目录: {relative_path}")
        return path

    def _resolve_depth_reference(self, row: dict, declared_path: str) -> tuple[str, str]:
        declared = (self.episode_dir / declared_path).resolve()
        if declared.is_relative_to(self.episode_dir) and declared.is_file():
            return declared_path, "manifest"
        try:
            sequence = int(row["record_metadata"]["record_loop"]["sequence"])
        except (KeyError, TypeError, ValueError) as error:
            raise RealEpisodeError(f"清单深度文件缺失且record_loop.sequence无效: {declared_path}") from error
        candidate = f"depths/{sequence:06d}_depth_0.png"
        self._resolve_image_path(candidate)
        return candidate, "record_loop.sequence_fallback_missing_manifest_file"

    def limit_frames(self, start: int = 0, end: int | None = None) -> None:
        """按实际新帧索引左闭右开裁剪，不重算或伪造源时间戳。"""
        input_count = len(self.frames)
        end = input_count if end is None else int(end)
        start = int(start)
        if not 0 <= start < end <= input_count:
            raise RealEpisodeError(f"新帧区间必须满足0 <= start < end <= {input_count}，收到[{start},{end})")
        self.frames = [replace(frame, frame_index=index)
                       for index, frame in enumerate(self.frames[start:end])]
        self.discovery["input_unique_new_rgbd_frame_count"] = input_count
        self.discovery["input_depth_path_recovered_by_record_sequence_count"] = \
            self.discovery["depth_path_recovered_by_record_sequence_count"]
        self.discovery["unique_new_rgbd_frame_count"] = len(self.frames)
        self.discovery["depth_path_recovered_by_record_sequence_count"] = sum(
            frame.depth_path_rule != "manifest" for frame in self.frames)
        self.discovery["selected_new_frame_range_half_open"] = [start, end]
        self.discovery["time_rule"] += "；区间裁剪不改变原始source_time_s"

    def read_rgb_depth(self, frame: FrameRef) -> tuple[np.ndarray, np.ndarray]:
        bgr = cv2.imread(str(self._resolve_image_path(frame.color_path)), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RealEpisodeError(f"RGB JPEG解码失败: {frame.color_path}")
        depth = cv2.imread(str(self._resolve_image_path(frame.depth_path)), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise RealEpisodeError(f"深度PNG解码失败: {frame.depth_path}")
        if depth.ndim != 2 or depth.dtype != np.uint16:
            raise RealEpisodeError(f"深度必须为单通道uint16: {frame.depth_path}")
        expected = (self.camera.height, self.camera.width)
        if bgr.shape[:2] != expected or depth.shape != expected:
            raise RealEpisodeError(f"RGB/深度/对齐内参尺寸不一致: {bgr.shape}, {depth.shape}, {expected}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth

    def read_rgb(self, frame: FrameRef) -> np.ndarray:
        bgr = cv2.imread(str(self._resolve_image_path(frame.color_path)), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RealEpisodeError(f"RGB JPEG解码失败: {frame.color_path}")
        if bgr.shape[:2] != (self.camera.height, self.camera.width):
            raise RealEpisodeError("RGB尺寸与对齐内参不一致")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def depth_masks(self, raw: np.ndarray, min_depth_m: float, max_depth_m: float):
        zero = raw == 0
        saturated = raw == 65535
        metric = raw.astype(np.float64) * self.depth_scale_m
        below = (metric < min_depth_m) & ~zero & ~saturated
        above = (metric > max_depth_m) & ~zero & ~saturated
        valid = ~(zero | saturated | below | above)
        return valid, zero, saturated, below, above

    def depth_m(self, raw: np.ndarray, min_depth_m: float, max_depth_m: float) -> np.ndarray:
        valid, *_ = self.depth_masks(raw, min_depth_m, max_depth_m)
        return np.where(valid, raw.astype(np.float64) * self.depth_scale_m, np.nan)

    def inspect(self, min_depth_m: float, max_depth_m: float) -> tuple[dict, list[dict]]:
        stats = []
        for frame in self.frames:
            rgb, raw = self.read_rgb_depth(frame)
            valid, zero, saturated, below, above = self.depth_masks(raw, min_depth_m, max_depth_m)
            values = raw[valid].astype(np.float64) * self.depth_scale_m
            item = {
                "frame_index": frame.frame_index, "record_idx": frame.record_idx,
                "source_time_s": frame.source_time_s,
                "color_source_frame_number": frame.color_source_frame_number,
                "depth_source_frame_number": frame.depth_source_frame_number,
                "rgb_depth_timestamp_abs_diff_ms": abs(frame.color_source_timestamp_ms - frame.depth_source_timestamp_ms),
                "rgb_shape_hwc": list(rgb.shape), "depth_shape_hw": list(raw.shape),
                "depth_dtype": str(raw.dtype), "valid_count": int(valid.sum()),
                "zero_count": int(zero.sum()), "saturated_65535_count": int(saturated.sum()),
                "below_range_count": int(below.sum()), "above_range_count": int(above.sum()),
                "valid_fraction": float(valid.mean()),
                "valid_depth_min_m": float(values.min()) if values.size else None,
                "valid_depth_median_m": float(np.median(values)) if values.size else None,
                "valid_depth_max_m": float(values.max()) if values.size else None,
            }
            stats.append(item)
        times = np.asarray([frame.source_time_s for frame in self.frames])
        intervals = np.diff(times)
        duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
        summary = {
            **self.discovery,
            "status": "read_check_ok", "session_id": self.metadata.get("session_id"),
            "source_duration_s": duration,
            "measured_unique_source_rate_hz": float((len(times) - 1) / duration) if duration > 0 else None,
            "source_interval_median_s": float(np.median(intervals)) if intervals.size else None,
            "source_interval_min_s": float(intervals.min()) if intervals.size else None,
            "source_interval_max_s": float(intervals.max()) if intervals.size else None,
            "max_observed_rgb_depth_timestamp_diff_ms": max(x["rgb_depth_timestamp_abs_diff_ms"] for x in stats),
            "all_rgb_shapes_valid": all(x["rgb_shape_hwc"] == [self.camera.height, self.camera.width, 3] for x in stats),
            "all_depth_shapes_and_dtypes_valid": all(
                x["depth_shape_hw"] == [self.camera.height, self.camera.width] and x["depth_dtype"] == "uint16"
                for x in stats),
            "total_valid_depth_count": sum(x["valid_count"] for x in stats),
            "total_zero_depth_count": sum(x["zero_count"] for x in stats),
            "total_saturated_65535_count": sum(x["saturated_65535_count"] for x in stats),
            "total_below_range_count": sum(x["below_range_count"] for x in stats),
            "total_above_range_count": sum(x["above_range_count"] for x in stats),
            "depth_range_m": [min_depth_m, max_depth_m],
            "color_conversion": "cv2.imread BGR -> cv2.COLOR_BGR2RGB；保存PNG时再转回BGR",
            "camera": asdict(self.camera),
            "note": "本次inspect-only仅验证读取、时序与深度；未运行SAM、CoTracker或形变描述子。",
        }
        return summary, stats


def write_json(path: Path, value) -> None:
    def convert(item):
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, default=convert, allow_nan=False)
        stream.write("\n")


def write_frames_csv(path: Path, frames: list[FrameRef]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(frames[0])))
        writer.writeheader()
        writer.writerows(asdict(frame) for frame in frames)


def write_depth_stats_csv(path: Path, stats: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)


def perception_depth_stats(episode: RealEpisode, raw_depths: list[np.ndarray], lifted: dict,
                           config: dict) -> list[dict]:
    """分别报告整图和跟踪点深度有效性；可见性无效不伪记为深度无效。"""
    stats = []
    for index, (frame, raw) in enumerate(zip(episode.frames, raw_depths)):
        valid, zero, saturated, below, above = episode.depth_masks(
            raw, config["min_depth_m"], config["max_depth_m"])
        point_count = lifted["depth_valid"].shape[1]
        depth_valid_count = int(lifted["depth_valid"][index].sum())
        track_valid_count = int(lifted["validity"][index].sum())
        stats.append({
            "frame_index": index, "record_idx": frame.record_idx,
            "record_loop_sequence": frame.record_loop_sequence,
            "source_time_s": frame.source_time_s,
            "color_source_timestamp_ms": frame.color_source_timestamp_ms,
            "color_source_frame_number": frame.color_source_frame_number,
            "depth_source_frame_number": frame.depth_source_frame_number,
            "full_frame_pixel_count": int(raw.size), "full_frame_valid_depth_count": int(valid.sum()),
            "full_frame_valid_depth_fraction": float(valid.mean()),
            "full_frame_zero_depth_count": int(zero.sum()),
            "full_frame_saturated_65535_count": int(saturated.sum()),
            "full_frame_below_range_count": int(below.sum()),
            "full_frame_above_range_count": int(above.sum()),
            "track_point_count": point_count, "track_depth_valid_count": depth_valid_count,
            "track_depth_valid_fraction": depth_valid_count / point_count,
            "track_valid_count_including_visibility": track_valid_count,
            "track_valid_fraction_including_visibility": track_valid_count / point_count,
        })
    return stats


def validate_annotations(annotations: dict, episode: RealEpisode) -> dict:
    if annotations.get("schema_version") != "real_rgbd_visual_annotations_v1":
        raise RealEpisodeError("人工标注schema_version不匹配")
    if annotations.get("session_id") != episode.metadata.get("session_id"):
        raise RealEpisodeError("人工标注属于其他session")
    reference = int(annotations["reference_frame_index"])
    if not 0 <= reference < len(episode.frames):
        raise RealEpisodeError("参考帧索引超出实际新帧范围")
    if annotations.get("reference_source_identity") != episode.frames[reference].color_identity:
        raise RealEpisodeError("参考帧source_identity与当前episode不匹配")
    prompts = annotations.get("sam_prompts", {})
    if not prompts.get("positive_points") and prompts.get("box") is None:
        raise RealEpisodeError("SAM提示至少需要正点或框")
    keyframes = annotations.get("grasp_keyframes", [])
    for keyframe in keyframes:
        index = int(keyframe["frame_index"])
        if not 0 <= index < len(episode.frames):
            raise RealEpisodeError("抓取关键帧超出实际新帧范围")
        if keyframe.get("source_identity") != episode.frames[index].color_identity:
            raise RealEpisodeError("抓取关键帧source_identity不匹配")
        for side in ("left_xy", "right_xy"):
            xy = np.asarray(keyframe[side], float)
            if xy.shape != (2,) or not np.isfinite(xy).all():
                raise RealEpisodeError(f"抓取关键帧{index}的{side}无效")
    return annotations


def sample_tracking_points(mask: np.ndarray, raw_depth: np.ndarray, episode: RealEpisode,
                           annotations: dict, config: dict) -> tuple[np.ndarray, dict]:
    stride = int(config["grid_stride"])
    erode = int(config["mask_erode_px"])
    n_points = int(config["n_points"])
    if stride <= 0 or erode < 0 or n_points < 8:
        raise RealEpisodeError("采样要求grid_stride>0、mask_erode_px>=0、n_points>=8")
    work_mask = mask.astype(bool).copy()
    if erode:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode + 1, 2 * erode + 1))
        work_mask = cv2.erode(work_mask.astype(np.uint8), kernel).astype(bool)
    valid_depth, *_ = episode.depth_masks(raw_depth, config["min_depth_m"], config["max_depth_m"])
    height, width = work_mask.shape
    yy, xx = np.mgrid[0:height:stride, 0:width:stride]
    pixels = np.column_stack([xx.ravel(), yy.ravel()])
    keep = work_mask[pixels[:, 1], pixels[:, 0]] & valid_depth[pixels[:, 1], pixels[:, 0]]
    candidates_before_roi = int(keep.sum())
    for roi in annotations.get("exclusion_rois", []):
        x0, y0, x1, y1 = [int(v) for v in roi]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise RealEpisodeError(f"排除ROI越界或为空: {roi}")
        in_roi = ((pixels[:, 0] >= x0) & (pixels[:, 0] < x1) &
                  (pixels[:, 0 + 1] >= y0) & (pixels[:, 1] < y1))
        keep &= ~in_roi
    candidates = pixels[keep]
    if len(candidates) < n_points:
        raise RealEpisodeError(f"掩码、有效深度及排除ROI后仅有{len(candidates)}个候选点，少于{n_points}")
    rng = np.random.default_rng(int(config["sampling_seed"]))
    selected = np.sort(rng.choice(len(candidates), n_points, replace=False))
    report = {
        "grid_stride": stride, "mask_erode_px": erode, "n_points": n_points,
        "sampling_seed": int(config["sampling_seed"]), "selection": "确定性随机无放回，选中索引排序",
        "sam_mask_pixel_count": int(mask.sum()), "eroded_mask_pixel_count": int(work_mask.sum()),
        "valid_depth_pixel_count": int(valid_depth.sum()), "candidate_count_after_all_filters": len(candidates),
        "excluded_candidate_count": candidates_before_roi - len(candidates),
        "exclusion_rois_half_open_xyxy": annotations.get("exclusion_rois", []),
        "reference_depth_policy": "仅采样有效uint16深度；0、65535及距离范围外均不采样、不补值",
    }
    return candidates[selected].astype(np.float64), report


def lift_frame(raw_depth: np.ndarray, pixels: np.ndarray, episode: RealEpisode,
               min_depth_m: float, max_depth_m: float):
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    count = len(pixels)
    points = np.full((count, 3), np.nan, np.float64)
    depth_raw = np.full(count, -1, np.int32)
    depth_m = np.full(count, np.nan, np.float64)
    reasons = np.zeros(count, np.uint8)
    finite = np.isfinite(pixels).all(axis=1)
    reasons[~finite] |= REASON_TRACK_NONFINITE
    rounded = np.full((count, 2), -1, np.int64)
    rounded[finite] = np.rint(pixels[finite]).astype(np.int64)
    inside = finite & (rounded[:, 0] >= 0) & (rounded[:, 0] < episode.camera.width) & \
        (rounded[:, 1] >= 0) & (rounded[:, 1] < episode.camera.height)
    reasons[finite & ~inside] |= REASON_OUT_OF_IMAGE
    indices = np.flatnonzero(inside)
    if indices.size:
        xy = rounded[indices]
        values = raw_depth[xy[:, 1], xy[:, 0]]
        depth_raw[indices] = values.astype(np.int32)
        zero = values == 0
        saturated = values == 65535
        metric = values.astype(np.float64) * episode.depth_scale_m
        outside = (metric < min_depth_m) | (metric > max_depth_m)
        reasons[indices[zero]] |= REASON_DEPTH_ZERO
        reasons[indices[saturated]] |= REASON_DEPTH_SATURATED
        reasons[indices[outside & ~zero & ~saturated]] |= REASON_DEPTH_OUT_OF_RANGE
        good = ~(zero | saturated | outside)
        good_indices = indices[good]
        z = metric[good]
        uv = pixels[good_indices]
        depth_m[good_indices] = z
        points[good_indices, 0] = (uv[:, 0] - episode.camera.cx) / episode.camera.fx * z
        points[good_indices, 1] = (uv[:, 1] - episode.camera.cy) / episode.camera.fy * z
        points[good_indices, 2] = z
    depth_valid = (reasons & (REASON_TRACK_NONFINITE | REASON_OUT_OF_IMAGE | REASON_DEPTH_ZERO |
                              REASON_DEPTH_SATURATED | REASON_DEPTH_OUT_OF_RANGE)) == 0
    return points, depth_raw, depth_m, depth_valid, reasons


def lift_track_sequence(raw_depths: list[np.ndarray], tracks: np.ndarray, visibility: np.ndarray,
                        reference: int, episode: RealEpisode, config: dict):
    frame_count, point_count = tracks.shape[:2]
    points = np.full((frame_count, point_count, 3), np.nan, np.float64)
    depth_raw = np.full((frame_count, point_count), -1, np.int32)
    depth_m = np.full((frame_count, point_count), np.nan, np.float64)
    depth_valid = np.zeros((frame_count, point_count), bool)
    reasons = np.zeros((frame_count, point_count), np.uint8)
    for index in range(frame_count):
        result = lift_frame(raw_depths[index], tracks[index], episode,
                            config["min_depth_m"], config["max_depth_m"])
        points[index], depth_raw[index], depth_m[index], depth_valid[index], reasons[index] = result
    reference_valid = depth_valid[reference]
    validity = depth_valid & visibility.astype(bool) & reference_valid[None]
    reasons[~visibility.astype(bool)] |= REASON_NOT_VISIBLE
    reasons[:, ~reference_valid] |= REASON_REFERENCE_INVALID
    return {
        "points_camera_m": points, "track_depth_raw": depth_raw, "track_depth_m": depth_m,
        "depth_valid": depth_valid, "validity": validity, "validity_reason_bitmask": reasons,
        "reference_point_valid": reference_valid,
    }


def normalized_gravity(value) -> np.ndarray | None:
    if value is None:
        return None
    gravity = np.asarray(value, float)
    if gravity.shape != (3,) or not np.isfinite(gravity).all() or np.linalg.norm(gravity) < 1e-9:
        raise RealEpisodeError("gravity_up_camera必须是有限非零三维向量")
    return gravity / np.linalg.norm(gravity)


def interpolate_grasp_keyframes(annotations: dict, episode: RealEpisode):
    count = len(episode.frames)
    pixels = np.full((count, 2, 2), np.nan, np.float64)
    exact = np.zeros((count, 2), bool)
    within = np.zeros(count, bool)
    keyframes = sorted(annotations.get("grasp_keyframes", []), key=lambda item: int(item["frame_index"]))
    if len(keyframes) < 2:
        return pixels, exact, within, "需要至少两个不同左右抓取关键帧"
    indices = np.asarray([int(item["frame_index"]) for item in keyframes], int)
    if len(set(indices.tolist())) != len(indices) or np.any(np.diff(indices) <= 0):
        return pixels, exact, within, "抓取关键帧索引必须唯一"
    times = np.asarray([episode.frames[index].source_time_s for index in indices])
    left = np.asarray([item["left_xy"] for item in keyframes], float)
    right = np.asarray([item["right_xy"] for item in keyframes], float)
    all_times = np.asarray([frame.source_time_s for frame in episode.frames])
    within = (all_times >= times[0]) & (all_times <= times[-1])
    pixels[within, 0, 0] = np.interp(all_times[within], times, left[:, 0])
    pixels[within, 0, 1] = np.interp(all_times[within], times, left[:, 1])
    pixels[within, 1, 0] = np.interp(all_times[within], times, right[:, 0])
    pixels[within, 1, 1] = np.interp(all_times[within], times, right[:, 1])
    exact[indices] = True
    return pixels, exact, within, ""


def compute_descriptor_series(episode: RealEpisode, annotations: dict, points_result: dict,
                              raw_depths: list[np.ndarray], reference: int, gravity_value,
                              config: dict):
    count = len(episode.frames)
    values = np.full((count, len(DESCRIPTOR_COMPONENTS)), np.nan, np.float64)
    reasons = np.full(count, "", dtype=object)
    grasp_pixels, grasp_exact, grasp_within, annotation_error = interpolate_grasp_keyframes(annotations, episode)
    gravity = normalized_gravity(gravity_value)
    grasp_points = np.full((count, 2, 3), np.nan, np.float64)
    grasp_depth_valid = np.zeros((count, 2), bool)
    grasp_depth_raw = np.full((count, 2), -1, np.int32)
    for index in range(count):
        if grasp_within[index]:
            for side in range(2):
                lifted = lift_frame(raw_depths[index], grasp_pixels[index, side], episode,
                                    config["min_depth_m"], config["max_depth_m"])
                grasp_points[index, side] = lifted[0][0]
                grasp_depth_raw[index, side] = lifted[1][0]
                grasp_depth_valid[index, side] = lifted[3][0]
    x_ref = points_result["points_camera_m"][reference]
    validity = points_result["validity"]
    for index in range(count):
        frame_reasons = []
        if annotation_error:
            frame_reasons.append(annotation_error)
        if gravity is None:
            frame_reasons.append("缺少相机坐标系重力向上方向gravity_up_camera")
        if not grasp_within[index]:
            frame_reasons.append("该帧超出左右抓取关键帧范围，不外插")
        if not grasp_depth_valid[index].all():
            frame_reasons.append("左右抓取点至少一端深度无效或像素越界")
        keep = validity[index]
        if int(keep.sum()) < 8:
            frame_reasons.append(f"有效三维点不足8个（{int(keep.sum())}）")
        if frame_reasons:
            reasons[index] = "；".join(frame_reasons)
            continue
        w = np.ones(int(keep.sum()), np.float64)
        ref = x_ref[keep]
        current = points_result["points_camera_m"][index, keep]
        p_l, p_r = grasp_points[index]
        if np.linalg.norm(p_l - p_r) < config["min_grasp_separation_m"]:
            reasons[index] = "左右抓取三维间距过小，抓取方向不可靠"
            continue
        e1 = (p_l - p_r) / np.linalg.norm(p_l - p_r)
        if np.linalg.norm(np.cross(e1, gravity)) < math.sin(math.radians(config["min_grasp_gravity_angle_deg"])):
            reasons[index] = "抓取轴与重力向上方向近乎平行，无法稳定定义抓取坐标系"
            continue
        try:
            for label, array in (("参考", ref), ("当前", current)):
                centered = array - array.mean(axis=0)
                singular = np.linalg.svd(centered, compute_uv=False)
                if len(singular) < 2 or singular[1] <= max(1e-10, singular[0] * 1e-8):
                    raise RealEpisodeError(f"{label}点集近共线，Kabsch拟合退化")
            rotation, translation = weighted_kabsch(ref, current, w)
            aligned = ref @ rotation.T + translation
            q = grasp_frame(p_l, p_r, gravity)
            origin = 0.5 * (p_l + p_r)
            uv = (aligned - origin) @ q[:, :2]
            uv -= uv.mean(axis=0)
            u, v = uv[:, 0], uv[:, 1]
            inplane = np.stack([u, v], axis=1)
            outplane = np.stack([np.ones_like(u), u, v, 0.5 * u ** 2, u * v], axis=1)
            if np.linalg.matrix_rank(inplane) < 2 or np.linalg.matrix_rank(outplane) < 5:
                raise RealEpisodeError("面内或面外最小二乘设计矩阵秩不足")
            if np.linalg.cond(outplane) > config["max_fit_condition_number"]:
                raise RealEpisodeError("面外拟合条件数过大，结果不可靠")
            descriptor = deformation_descriptor(x_ref, points_result["points_camera_m"][index],
                                                keep.astype(np.float64), p_l, p_r, g_up=gravity)
            row = np.asarray([descriptor[name] for name in DESCRIPTOR_COMPONENTS], float)
            if not np.isfinite(row).all():
                raise RealEpisodeError("描述子输出含非有限值")
            values[index] = row
        except (ValueError, np.linalg.LinAlgError, RealEpisodeError, FloatingPointError) as error:
            reasons[index] = f"描述子拟合无效：{error}"
    return {
        "values": values, "invalid_reason": reasons, "valid": reasons == "",
        "grasp_pixels_visual_estimate": grasp_pixels, "grasp_points_camera_m_visual_estimate": grasp_points,
        "grasp_keyframe_exact": grasp_exact, "grasp_within_annotation_range": grasp_within,
        "grasp_depth_valid": grasp_depth_valid, "grasp_depth_raw": grasp_depth_raw,
        "gravity_up_camera_normalized": gravity,
        "interpolation_method": "在真实color源时间上对左右标注像素分别线性插值；区间外不外插；再用当帧有效深度反投影",
        "position_provenance": "人工视觉标注/插值与RGB-D估计，不是机器人FK或实测末端位姿",
    }


def save_descriptor_csv(path: Path, episode: RealEpisode, result: dict) -> None:
    fields = ["frame_index", "record_idx", "source_time_s", "color_source_frame_number",
              "valid", "invalid_reason", *DESCRIPTOR_COMPONENTS,
              "left_grasp_x_camera_m_visual_estimate", "left_grasp_y_camera_m_visual_estimate",
              "left_grasp_z_camera_m_visual_estimate", "right_grasp_x_camera_m_visual_estimate",
              "right_grasp_y_camera_m_visual_estimate", "right_grasp_z_camera_m_visual_estimate"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, frame in enumerate(episode.frames):
            row = {
                "frame_index": index, "record_idx": frame.record_idx, "source_time_s": frame.source_time_s,
                "color_source_frame_number": frame.color_source_frame_number,
                "valid": bool(result["valid"][index]), "invalid_reason": result["invalid_reason"][index],
            }
            for component, value in zip(DESCRIPTOR_COMPONENTS, result["values"][index]):
                row[component] = "" if not np.isfinite(value) else repr(float(value))
            for side, name in enumerate(("left", "right")):
                for axis, value in zip(("x", "y", "z"), result["grasp_points_camera_m_visual_estimate"][index, side]):
                    row[f"{name}_grasp_{axis}_camera_m_visual_estimate"] = "" if not np.isfinite(value) else repr(float(value))
            writer.writerow(row)


def _draw_overlay(rgb: np.ndarray, mask: np.ndarray | None, tracks: np.ndarray,
                  validity: np.ndarray, visibility: np.ndarray, text: str) -> np.ndarray:
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if mask is not None:
        tint = np.zeros_like(image)
        tint[:, :, 1] = 180
        image[mask] = cv2.addWeighted(image, 0.55, tint, 0.45, 0)[mask]
    for point, valid, visible in zip(tracks, validity, visibility):
        if not np.isfinite(point).all():
            continue
        x, y = np.rint(point).astype(int)
        if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
            color = (0, 220, 0) if valid else ((0, 165, 255) if not visible else (0, 0, 255))
            cv2.circle(image, (x, y), 3, color, -1, cv2.LINE_AA)
    cv2.putText(image, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return image


def save_ply(path: Path, points: np.ndarray) -> None:
    points = points[np.isfinite(points).all(axis=1)]
    with path.open("w", encoding="ascii") as stream:
        stream.write("ply\nformat ascii 1.0\ncomment OpenCV aligned camera: x right, y down, z forward; metres\n")
        stream.write(f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
        for point in points:
            stream.write(f"{point[0]:.9g} {point[1]:.9g} {point[2]:.9g}\n")


def save_visualizations(output: Path, episode: RealEpisode, rgbs: list[np.ndarray], raw_depths: list[np.ndarray],
                        mask: np.ndarray, tracks: np.ndarray, visibility: np.ndarray,
                        lifted: dict, reference: int, config: dict) -> None:
    frame_dir = output / "representative_frames"
    frame_dir.mkdir()
    times = np.asarray([frame.source_time_s for frame in episode.frames])
    requested_times = config.get("representative_source_times")
    if requested_times is not None:
        requested = np.asarray(requested_times, float)
        if not np.isfinite(requested).all():
            raise RealEpisodeError("代表帧源时间必须为有限数")
        requested_indices = [int(np.argmin(np.abs(times - value))) for value in requested]
        indices = sorted(set([reference, *requested_indices]))
    else:
        requested = np.asarray([], float)
        requested_indices = []
        indices = sorted(set([reference, *np.linspace(0, len(episode.frames) - 1,
                                                     config["representative_frame_count"], dtype=int).tolist()]))
    manifest = []
    for index in indices:
        directory = frame_dir / f"frame_{index:04d}"
        directory.mkdir()
        cv2.imwrite(str(directory / "rgb.png"), cv2.cvtColor(rgbs[index], cv2.COLOR_RGB2BGR))
        valid, *_ = episode.depth_masks(raw_depths[index], config["min_depth_m"], config["max_depth_m"])
        cv2.imwrite(str(directory / "depth_validity.png"), valid.astype(np.uint8) * 255)
        text = (f"idx={episode.frames[index].record_idx} new={index} "
                f"source={episode.frames[index].color_source_frame_number} "
                f"t={episode.frames[index].source_time_s:.4f}s")
        overlay = _draw_overlay(rgbs[index], mask if index == reference else None, tracks[index],
                                lifted["validity"][index], visibility[index], text)
        cv2.imwrite(str(directory / "tracking_overlay.png"), overlay)
        save_ply(directory / "points_camera_m.ply", lifted["points_camera_m"][index])
        if index == reference:
            cv2.imwrite(str(directory / "mask.png"), mask.astype(np.uint8) * 255)
        matching_requests = [position for position, selected in enumerate(requested_indices) if selected == index]
        manifest.append({
            "frame_index": index, "record_idx": episode.frames[index].record_idx,
            "record_loop_sequence": episode.frames[index].record_loop_sequence,
            "source_time_s": episode.frames[index].source_time_s,
            "color_source_timestamp_ms": episode.frames[index].color_source_timestamp_ms,
            "color_source_frame_number": episode.frames[index].color_source_frame_number,
            "requested_source_times_s": [float(requested[position]) for position in matching_requests],
            "requested_time_minus_actual_s": [float(requested[position] - times[index])
                                              for position in matching_requests],
            "mask_is_reference_sam_prediction": index == reference,
            "points_file": "points_camera_m.ply", "points_frame": asdict(episode.camera)})
    write_json(frame_dir / "manifest.json", manifest)
    duration = times[-1] - times[0]
    fps = float((len(times) - 1) / duration) if duration > 0 else 1.0
    video_path = output / "segmentation_tracking_overlay.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (episode.camera.width, episode.camera.height))
    if not writer.isOpened():
        raise RealEpisodeError("无法创建MP4 VideoWriter")
    try:
        for index, frame in enumerate(episode.frames):
            text = (f"idx={frame.record_idx} new={index} source={frame.color_source_frame_number} "
                    f"t={frame.source_time_s:.4f}s")
            writer.write(_draw_overlay(rgbs[index], mask if index == reference else None, tracks[index],
                                       lifted["validity"][index], visibility[index], text))
    finally:
        writer.release()
    write_json(output / "video_timing.json", {
        "fps": fps, "timing": "MP4使用实际新帧首末源时间戳计算平均帧率；权威逐帧时间见frame_index.csv",
        "note": "不以30 Hz记录循环或idx/30生成时间。SAM掩码仅在参考帧叠加。"})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_provenance(output: Path, config: dict) -> None:
    root = Path(__file__).resolve().parents[1]
    source_paths = [root / "run_real_episode.py", Path(__file__), root / "perception" / "models.py",
                    root / "perception" / "real_annotation.py", root / "descriptor.py"]
    sources = {str(path.relative_to(root)): sha256_file(path) for path in source_paths if path.is_file()}
    try:
        sam_commit = subprocess.run(["git", "-C", str(root / "third_party" / "sam2"), "rev-parse", "HEAD"],
                                    check=True, capture_output=True, text=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        sam_commit = "unavailable"
    weights = {}
    for name in ("sam2.1_hiera_base_plus.pt", "scaled_offline.pth"):
        path = root / "checkpoints" / name
        weights[name] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    write_json(output / "code_version.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "platform": platform.platform(), "opencv": cv2.__version__, "numpy": np.__version__,
        "source_sha256": sources, "sam2_git_commit": sam_commit,
        "cotracker_source_version": "随项目归档，当前目录无.git；以权重SHA256与源码文件SHA256记录",
        "weights": weights, "actual_config": config,
    })


def write_readme(output: Path, inspect_only: bool, summary: dict | None = None) -> None:
    if inspect_only:
        text = f"""# 真机 RGB-D 空手包读取检查

- 状态：{summary['status']}；只读输入，不覆盖历史数据。
- 实际新 RGB-D 帧：{summary['unique_new_rgbd_frame_count']}；记录循环行：{summary['record_row_count']}。
- 源时间跨度：{summary['source_duration_s']:.6f} s；实测新帧率：{summary['measured_unique_source_rate_hz']:.6f} Hz。
- 时间来自 `source_timestamp`，不使用 `idx/30`。
- 深度原始值保持 uint16；0、65535 和配置距离范围外均无效，不填补。
- 三维坐标约定（供后续运行）：OpenCV 对齐彩色相机系，x 右、y 下、z 前，单位米。
- 本次 `inspect-only` 未运行模型，未生成毛巾分割、轨迹或形变结果，也没有 Reference/RMSE/准确率。

详见 `read_check.json`、`frame_index.csv` 和 `depth_validity_stats.csv`。
"""
    else:
        if summary and summary.get("perception_only"):
            text = """# 真机 RGB-D 第一阶段离线视觉估计

- 本次仅运行 SAM 2、CoTracker3 和真实 RGB-D 三维反投影；未计算抓取位置或形变描述子。
- `perception_arrays.npz`：原始 CoTracker 坐标、模型预测可见性、深度有效性、相机系三维点及无效位掩码。
- `depth_validity_stats.csv`：逐帧整图与跟踪点有效深度数量/占比；可见性有效性另列，不混作深度有效性。
- `representative_frames/`：按真实源时间选择的代表帧及参考帧 SAM 掩码；清单保留原始 idx 和源时间戳。
- 坐标系：OpenCV 对齐彩色相机，x 右、y 下、z 前，米；不填补无效深度。
- `frame_index.csv` 是逐帧真实时间依据；MP4 仅为可视化常帧率容器。
- `annotations.json`、`camera.json`、`code_version.json` 保存人工输入、相机与代码/权重版本。
- 无独立物理真值，因此没有 Reference 曲线、RMSE 或准确率。
"""
        else:
            text = """# 真机 RGB-D 离线视觉估计

- `perception_arrays.npz`：原始 CoTracker 坐标、模型预测可见性、深度有效性、相机系三维点及无效位掩码。
- `deformation_raw.csv` / `deformation_raw.npz`：未平滑视觉描述子；无效值为 NaN（CSV 留空）并附原因。
- 抓取位置为人工视觉标注/真实源时间线性插值与深度反投影估计，不是机器人 FK 实测位姿。
- 坐标系：OpenCV 对齐彩色相机，x 右、y 下、z 前，米；重力向量由人工显式提供。
- `frame_index.csv` 是逐帧真实时间依据；MP4 仅为可视化常帧率容器。
- `annotations.json`、`camera.json`、`code_version.json` 保存人工输入、相机与代码/权重版本。
- 无独立物理真值，因此没有 Reference 曲线、RMSE 或准确率。
"""
    (output / "README.md").write_text(text, encoding="utf-8")
