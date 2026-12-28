# 2026-12-09 16:14:56 增加真机SAM 2多点与框提示接口，保留原仿真单点入口。
# 2026-11-10 18:50:00 创建官方SAM 2与CoTracker3懒加载推理接口。
"""真实感知模型封装；不在失败时替换成真值分割或解析跟踪。"""
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


class PerceptionModels:
    def __init__(self, device="cuda"):
        self.device = device
        self._sam = None
        self._tracker = None
        self.segment_seconds = 0.0
        self.track_seconds = 0.0

    def load_sam(self):
        if self._sam is not None:
            return self._sam
        sys.path.insert(0, str(ROOT / "third_party" / "sam2"))
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        model = build_sam2("configs/sam2.1/sam2.1_hiera_b+.yaml",
                           str(ROOT / "checkpoints" / "sam2.1_hiera_base_plus.pt"),
                           device=self.device)
        self._sam = SAM2ImagePredictor(model)
        return self._sam

    def segment(self, rgb, point):
        return self.segment_prompts(rgb, positive_points=[point])

    def segment_prompts(self, rgb, positive_points=(), negative_points=(), box=None):
        """使用真实SAM 2响应人工正点、负点和/或框提示，不做真值回退。"""
        positive = np.asarray(positive_points, np.float32).reshape(-1, 2)
        negative = np.asarray(negative_points, np.float32).reshape(-1, 2)
        if not len(positive) and box is None:
            raise ValueError("SAM 2至少需要一个正提示点或提示框")
        points = np.concatenate([positive, negative], axis=0) if len(positive) + len(negative) else None
        labels = np.concatenate([
            np.ones(len(positive), np.int32), np.zeros(len(negative), np.int32)
        ]) if points is not None else None
        predictor = self.load_sam()
        started = time.perf_counter()
        with torch.inference_mode():
            predictor.set_image(rgb)
            masks, scores, _ = predictor.predict(
                point_coords=points, point_labels=labels,
                box=None if box is None else np.asarray(box, np.float32).reshape(4),
                multimask_output=False)
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.segment_seconds = time.perf_counter() - started
        return masks[0].astype(bool), float(scores[0])

    def load_tracker(self):
        if self._tracker is not None:
            return self._tracker
        sys.path.insert(0, str(ROOT / "third_party" / "co-tracker"))
        from cotracker.predictor import CoTrackerPredictor
        self._tracker = CoTrackerPredictor(
            checkpoint=str(ROOT / "checkpoints" / "scaled_offline.pth"),
            offline=True, v2=False, window_len=60).to(self.device).eval()
        return self._tracker

    def track(self, rgb, pixels, tau0):
        model = self.load_tracker()
        started = time.perf_counter()
        video = torch.from_numpy(rgb).permute(0, 3, 1, 2)[None].float().to(self.device)
        queries = np.column_stack([np.full(len(pixels), tau0), pixels]).astype(np.float32)
        queries = torch.from_numpy(queries)[None].to(self.device)
        with torch.inference_mode():
            tracks, visibility = model(video, queries=queries, backward_tracking=True)
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.track_seconds = time.perf_counter() - started
        return tracks[0].float().cpu().numpy(), visibility[0].float().cpu().numpy()
