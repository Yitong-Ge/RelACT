# 2026-12-14 14:49:38 增加仅第一阶段模式、指定源时间代表帧和逐帧深度占比输出。
# 2026-12-14 14:39:34 增加外置元数据与实际新帧区间参数，支持dual1214尾部新帧子集只读适配。
# 2026-12-09 16:14:56 新增独立真机RGB-D离线形变可视化入口及222只读检查模式，不改动原仿真入口。
"""独立真机入口：--inspect-only只检查读取/时序/深度；普通模式运行真实SAM 2与CoTracker3。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import sys
import traceback

import numpy as np
import cv2

from perception.models import PerceptionModels
from perception.real_episode import (
    DESCRIPTOR_COMPONENTS, RealEpisode, RealEpisodeError, compute_descriptor_series,
    lift_track_sequence, normalized_gravity, perception_depth_stats, sample_tracking_points, save_descriptor_csv,
    save_provenance, save_visualizations, validate_annotations, write_depth_stats_csv,
    write_frames_csv, write_json, write_readme)


def parse_args():
    parser = argparse.ArgumentParser(description="真机RGB-D离线分割、CoTracker3、三维点与形变描述子")
    parser.add_argument("--episode", type=Path, required=True, help="含data.json/colors/depths的目录")
    parser.add_argument("--session-metadata", type=Path,
                        help="会话元数据路径；默认episode/session_metadata.json，支持sessions/下的外置文件")
    parser.add_argument("--start-new-frame", type=int, default=0, help="实际新帧起始索引（含），不是记录循环idx")
    parser.add_argument("--end-new-frame", type=int, help="实际新帧结束索引（不含），默认到末尾")
    parser.add_argument("--output", type=Path, required=True, help="全新输出目录；已存在则拒绝覆盖")
    parser.add_argument("--inspect-only", action="store_true", help="仅读取、时序和深度检查，不加载模型、不标注")
    parser.add_argument("--perception-only", action="store_true",
                        help="仅运行SAM、CoTracker和RGB-D反投影，不计算抓取或形变描述子")
    parser.add_argument("--annotations", type=Path, help="已有人工标注JSON；普通模式不传则启动GUI")
    parser.add_argument("--annotate", action="store_true", help="启动GUI；可与--annotations组合以修改已有标注")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--min-depth-m", type=float, default=0.10)
    parser.add_argument("--max-depth-m", type=float, default=5.00)
    parser.add_argument("--max-rgb-depth-gap-ms", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=100)
    parser.add_argument("--grid-stride", type=int, default=6)
    parser.add_argument("--mask-erode-px", type=int, default=3)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--gravity-up", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="对齐OpenCV相机系的重力向上方向；无默认值，缺失时描述子标无效")
    parser.add_argument("--min-grasp-separation-m", type=float, default=0.02)
    parser.add_argument("--min-grasp-gravity-angle-deg", type=float, default=5.0)
    parser.add_argument("--max-fit-condition-number", type=float, default=1e8)
    parser.add_argument("--representative-frame-count", type=int, default=5)
    parser.add_argument("--representative-source-times", type=float, nargs="+",
                        help="按原始source_time_s选择最近实际新帧；始终另外保留SAM参考帧")
    return parser.parse_args()


def actual_config(args) -> dict:
    return {
        "episode": str(args.episode.resolve()), "output": str(args.output.resolve()),
        "session_metadata": (str(args.session_metadata.resolve()) if args.session_metadata
                             else str((args.episode.resolve() / "session_metadata.json"))),
        "start_new_frame": args.start_new_frame, "end_new_frame": args.end_new_frame,
        "inspect_only": args.inspect_only, "perception_only": args.perception_only, "device": args.device,
        "min_depth_m": args.min_depth_m, "max_depth_m": args.max_depth_m,
        "max_rgb_depth_gap_ms": args.max_rgb_depth_gap_ms,
        "n_points": args.n_points, "grid_stride": args.grid_stride,
        "mask_erode_px": args.mask_erode_px, "sampling_seed": args.sampling_seed,
        "gravity_up_cli": args.gravity_up, "min_grasp_separation_m": args.min_grasp_separation_m,
        "min_grasp_gravity_angle_deg": args.min_grasp_gravity_angle_deg,
        "max_fit_condition_number": args.max_fit_condition_number,
        "representative_frame_count": args.representative_frame_count,
        "representative_source_times": args.representative_source_times,
        "annotation_input": str(args.annotations.resolve()) if args.annotations else None,
        "coordinate_frame": "aligned_color_opencv_camera", "axis_convention": "x_right_y_down_z_forward",
        "length_unit": "m", "depth_sampling": "nearest neighbor via rint(track xy)",
        "visibility_provenance": "CoTrackerPredictor原始返回bool；上游predictor.py以0.9阈值化，不伪称概率",
        "uses_simulation_oracle_fk_or_ground_truth": False,
    }


def load_annotations(path: Path | None):
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def run(args, output: Path, logger: logging.Logger) -> None:
    config = actual_config(args)
    if not (0 < args.min_depth_m < args.max_depth_m):
        raise RealEpisodeError("深度范围必须满足0 < min_depth_m < max_depth_m")
    if args.max_rgb_depth_gap_ms <= 0 or args.representative_frame_count < 1:
        raise RealEpisodeError("RGB-D时间阈值必须为正，代表帧数量至少为1")
    logger.info("只读打开episode: %s", args.episode.resolve())
    episode = RealEpisode(args.episode, args.max_rgb_depth_gap_ms, args.session_metadata)
    episode.limit_frames(args.start_new_frame, args.end_new_frame)
    logger.info("记录行%d，选用实际新RGB-D帧%d，重复引用行%d，未配对单流新帧行%d，序号恢复深度路径%d",
                episode.discovery["record_row_count"], len(episode.frames),
                episode.discovery["duplicate_reference_row_count"], episode.discovery["unpaired_new_stream_row_count"],
                episode.discovery["depth_path_recovered_by_record_sequence_count"])
    write_frames_csv(output / "frame_index.csv", episode.frames)
    camera_output = {
        **asdict(episode.camera),
        "aligned_intrinsics_raw": episode.metadata["camera_reception"]["camera_metadata"]["aligned_depth"]["intrinsics"],
        "stored_depth_unit": "mm", "stored_depth_scale_m_per_unit": episode.depth_scale_m,
        "invalid_values": [0, 65535], "configured_valid_range_m": [args.min_depth_m, args.max_depth_m],
        "no_depth_inpainting": True,
    }
    write_json(output / "camera.json", camera_output)
    write_json(output / "config.json", config)
    if args.inspect_only:
        summary, stats = episode.inspect(args.min_depth_m, args.max_depth_m)
        write_depth_stats_csv(output / "depth_validity_stats.csv", stats)
        write_json(output / "read_check.json", summary)
        write_readme(output, True, summary)
        save_provenance(output, config)
        logger.info("读取检查完成：%d帧，源时间跨度%.6fs，实测%.6fHz",
                    len(episode.frames), summary["source_duration_s"], summary["measured_unique_source_rate_hz"])
        return

    annotations = load_annotations(args.annotations)
    models = PerceptionModels(device=args.device)
    if args.annotate or annotations is None:
        from perception.real_annotation import run_annotation
        logger.info("启动人工GUI：参考帧、SAM提示、排除ROI、左右抓取稀疏关键帧")
        annotations = run_annotation(episode, models, annotations)
    annotations = validate_annotations(annotations, episode)
    write_json(output / "annotations.json", annotations)
    reference = int(annotations["reference_frame_index"])
    logger.info("读取实际新图像到内存")
    rgbs, raw_depths = [], []
    for frame in episode.frames:
        rgb, raw = episode.read_rgb_depth(frame)
        rgbs.append(rgb)
        raw_depths.append(raw)
    prompts = annotations["sam_prompts"]
    logger.info("SAM 2分割参考新帧%d（记录idx=%d）", reference, episode.frames[reference].record_idx)
    mask, sam_score = models.segment_prompts(
        rgbs[reference], prompts.get("positive_points", []), prompts.get("negative_points", []), prompts.get("box"))
    if mask.shape != rgbs[reference].shape[:2] or not mask.any():
        raise RealEpisodeError("SAM 2返回空掩码或形状错误；不启用人工掩码或真值回退")
    ref_pixels, sampling_report = sample_tracking_points(mask, raw_depths[reference], episode, annotations, config)
    write_json(output / "sampling.json", sampling_report)
    logger.info("CoTracker3跟踪%d点，查询参考帧在%d个实际新帧中的索引%d", len(ref_pixels), len(rgbs), reference)
    tracks, visibility = models.track(np.stack(rgbs), ref_pixels, reference)
    tracks = np.asarray(tracks, np.float64)
    visibility = np.asarray(visibility, bool)
    if tracks.shape != (len(rgbs), len(ref_pixels), 2) or visibility.shape != tracks.shape[:2]:
        raise RealEpisodeError(f"CoTracker3输出形状异常: tracks={tracks.shape}, visibility={visibility.shape}")
    if not np.isfinite(tracks).all():
        logger.warning("CoTracker3原始坐标含非有限值；将逐点标无效，不替换轨迹")
    lifted = lift_track_sequence(raw_depths, tracks, visibility, reference, episode, config)
    depth_stats = perception_depth_stats(episode, raw_depths, lifted, config)
    write_depth_stats_csv(output / "depth_validity_stats.csv", depth_stats)
    descriptor = None
    if not args.perception_only:
        gravity = normalized_gravity(args.gravity_up if args.gravity_up is not None
                                     else annotations.get("gravity_up_camera"))
        descriptor = compute_descriptor_series(
            episode, annotations, lifted, raw_depths, reference, gravity, config)
        logger.info("描述子有效帧%d/%d；无效均保留NaN和原因", int(descriptor["valid"].sum()), len(episode.frames))
    else:
        logger.info("perception-only：不读取重力、不计算抓取位置或形变描述子")
    np.savez_compressed(
        output / "perception_arrays.npz",
        tracks_px=tracks, visibility=visibility, **lifted,
        reference_pixels_xy=ref_pixels, reference_frame_index=np.array(reference),
        reference_record_idx=np.array(episode.frames[reference].record_idx),
        reference_source_time_s=np.array(episode.frames[reference].source_time_s),
        reference_source_identity=np.array(episode.frames[reference].color_identity),
        sam_mask=mask, sam_score=np.array(sam_score),
        source_time_s=np.asarray([frame.source_time_s for frame in episode.frames]),
        record_idx=np.asarray([frame.record_idx for frame in episode.frames]),
        color_source_timestamp_ms=np.asarray([frame.color_source_timestamp_ms for frame in episode.frames]),
        color_source_frame_number=np.asarray([frame.color_source_frame_number for frame in episode.frames]),
        depth_source_frame_number=np.asarray([frame.depth_source_frame_number for frame in episode.frames]),
        validity_bitmask_legend=np.array(json.dumps({
            "1": "track_nonfinite", "2": "out_of_image", "4": "depth_zero", "8": "depth_65535",
            "16": "depth_out_of_configured_range", "32": "model_not_visible", "64": "reference_depth_invalid"})),
        visibility_provenance=np.array(config["visibility_provenance"]),
        points_frame=np.array("OpenCV aligned color camera, x right/y down/z forward, metres"),
        track_depth_raw_missing_sentinel=np.array("仅track_depth_raw=-1表示未采样；track_depth_m和points无效位置为NaN，不填补深度"))
    if descriptor is not None:
        np.savez_compressed(
            output / "deformation_raw.npz",
            values=descriptor["values"], component_names=np.asarray(DESCRIPTOR_COMPONENTS),
            valid=descriptor["valid"], invalid_reason=np.asarray(descriptor["invalid_reason"], dtype=str),
            source_time_s=np.asarray([frame.source_time_s for frame in episode.frames]),
            grasp_pixels_visual_estimate=descriptor["grasp_pixels_visual_estimate"],
            grasp_points_camera_m_visual_estimate=descriptor["grasp_points_camera_m_visual_estimate"],
            grasp_keyframe_exact=descriptor["grasp_keyframe_exact"],
            grasp_within_annotation_range=descriptor["grasp_within_annotation_range"],
            grasp_depth_valid=descriptor["grasp_depth_valid"], grasp_depth_raw=descriptor["grasp_depth_raw"],
            gravity_up_camera_normalized=(np.array([]) if gravity is None else gravity),
            interpolation_method=np.array(descriptor["interpolation_method"]),
            position_provenance=np.array(descriptor["position_provenance"]),
            smoothing=np.array("none; raw estimates only"))
        save_descriptor_csv(output / "deformation_raw.csv", episode, descriptor)
    save_visualizations(output, episode, rgbs, raw_depths, mask, tracks, visibility, lifted, reference, config)
    full_valid = sum(item["full_frame_valid_depth_count"] for item in depth_stats)
    full_total = sum(item["full_frame_pixel_count"] for item in depth_stats)
    summary = {
        "status": "perception_ok", "perception_only": args.perception_only,
        "session_id": episode.metadata.get("session_id"),
        "new_frame_count": len(episode.frames),
        "original_record_idx_range_inclusive": [episode.frames[0].record_idx, episode.frames[-1].record_idx],
        "source_time_range_s": [episode.frames[0].source_time_s, episode.frames[-1].source_time_s],
        "reference_frame_index": reference, "reference_record_idx": episode.frames[reference].record_idx,
        "reference_source_time_s": episode.frames[reference].source_time_s,
        "sam_score": sam_score, "sam_segment_seconds": models.segment_seconds,
        "cotracker_seconds": models.track_seconds, "track_point_count": len(ref_pixels),
        "valid_point_count_per_frame_min": int(lifted["validity"].sum(axis=1).min()),
        "valid_point_count_per_frame_max": int(lifted["validity"].sum(axis=1).max()),
        "full_frame_valid_depth_fraction": full_valid / full_total,
        "track_depth_valid_fraction_min": min(item["track_depth_valid_fraction"] for item in depth_stats),
        "track_depth_valid_fraction_max": max(item["track_depth_valid_fraction"] for item in depth_stats),
        "physical_ground_truth_available": False,
    }
    if descriptor is not None:
        summary.update({
            "descriptor_valid_frame_count": int(descriptor["valid"].sum()),
            "descriptor_invalid_frame_count": int((~descriptor["valid"]).sum()),
            "grasp_position_type": "visual_annotation_estimate_not_robot_FK",
        })
    else:
        summary["processing_stages"] = ["SAM2", "CoTracker3", "RGBD_backprojection"]
    write_json(output / "run_summary.json", summary)
    write_readme(output, False, summary)
    save_provenance(output, config)
    logger.info("完成，输出目录：%s", output)


def main() -> int:
    args = parse_args()
    output = args.output.resolve()
    if output.exists():
        print(f"拒绝覆盖已存在输出目录: {output}", file=sys.stderr)
        return 2
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        print(f"无法创建输出目录: {error}", file=sys.stderr)
        return 2
    logger = logging.getLogger("real_episode")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(output / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    try:
        run(args, output, logger)
        return 0
    except Exception as error:
        logger.exception("运行失败；不使用人工假结果或仿真真值替代")
        write_json(output / "failure.json", {
            "status": "failed", "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc(), "no_synthetic_or_manual_fake_fallback": True})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
