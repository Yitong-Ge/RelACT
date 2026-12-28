# 2026-12-09 16:14:56 新增真机参考帧、SAM提示、排除ROI和稀疏左右抓取关键帧OpenCV人工标注界面。
"""OpenCV 人工标注；所有点击均保存为可复核JSON，不生成模型或FK假结果。"""
from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np

from .real_episode import RealEpisodeError


KEY_ENTER = {10, 13}


def require_opencv_gui() -> None:
    build = cv2.getBuildInformation()
    if "GUI:                           NONE" in build:
        raise RealEpisodeError(
            "当前opencv-python-headless构建没有GUI。请在项目虚拟环境安装带GUI的opencv-python后再标注；"
            "inspect-only与单元测试不受影响。")


class AnnotationGUI:
    def __init__(self, episode, models, initial=None):
        require_opencv_gui()
        self.episode = episode
        self.models = models
        self.window = "real_rgbd_annotation"
        self.annotations = deepcopy(initial) if initial else {
            "schema_version": "real_rgbd_visual_annotations_v1",
            "session_id": episode.metadata.get("session_id"),
            "sam_prompts": {"positive_points": [], "negative_points": [], "box": None},
            "exclusion_rois": [], "grasp_keyframes": [], "gravity_up_camera": None,
        }
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)

    def close(self):
        cv2.destroyAllWindows()

    def _image(self, index: int) -> np.ndarray:
        return cv2.cvtColor(self.episode.read_rgb(self.episode.frames[index]), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _label(image, text, y=22):
        cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(image, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA)

    def select_reference(self) -> int:
        index = int(self.annotations.get("reference_frame_index", 0))
        while True:
            frame = self.episode.frames[index]
            image = self._image(index)
            self._label(image, f"REF new={index}/{len(self.episode.frames)-1} source={frame.color_source_frame_number} t={frame.source_time_s:.4f}s")
            self._label(image, "n/right: next  p/left: previous  Enter: select  q: abort", 46)
            cv2.imshow(self.window, image)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("n"), 83, 100):
                index = min(index + 1, len(self.episode.frames) - 1)
            elif key in (ord("p"), 81, 97):
                index = max(index - 1, 0)
            elif key in KEY_ENTER:
                self.annotations["reference_frame_index"] = index
                self.annotations["reference_source_identity"] = frame.color_identity
                return index
            elif key == ord("q"):
                raise RealEpisodeError("用户取消参考帧标注")

    def segment_reference(self, reference: int):
        rgb = self.episode.read_rgb(self.episode.frames[reference])
        base = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        prompts = self.annotations["sam_prompts"]
        state = {"mode": "point", "drag_start": None, "mask": None, "score": None, "dirty": True}

        def mouse(event, x, y, flags, parameter):
            if state["mode"] == "box":
                if event == cv2.EVENT_LBUTTONDOWN:
                    state["drag_start"] = (x, y)
                elif event == cv2.EVENT_LBUTTONUP and state["drag_start"] is not None:
                    x0, y0 = state["drag_start"]
                    if abs(x - x0) >= 2 and abs(y - y0) >= 2:
                        prompts["box"] = [min(x0, x), min(y0, y), max(x0, x), max(y0, y)]
                        state["dirty"] = True
                    state["drag_start"] = None
            elif event == cv2.EVENT_LBUTTONDOWN:
                prompts["positive_points"].append([x, y])
                state["dirty"] = True
            elif event == cv2.EVENT_RBUTTONDOWN:
                prompts["negative_points"].append([x, y])
                state["dirty"] = True

        cv2.setMouseCallback(self.window, mouse)
        while True:
            image = base.copy()
            if state["mask"] is not None:
                tint = np.zeros_like(image)
                tint[:, :, 1] = 180
                image[state["mask"]] = cv2.addWeighted(image, 0.5, tint, 0.5, 0)[state["mask"]]
            for point in prompts["positive_points"]:
                cv2.circle(image, tuple(np.rint(point).astype(int)), 5, (0, 255, 0), -1)
            for point in prompts["negative_points"]:
                cv2.circle(image, tuple(np.rint(point).astype(int)), 5, (0, 0, 255), -1)
            if prompts.get("box") is not None:
                x0, y0, x1, y1 = prompts["box"]
                cv2.rectangle(image, (x0, y0), (x1, y1), (255, 100, 0), 2)
            score = "" if state["score"] is None else f" score={state['score']:.5f}"
            self._label(image, f"SAM {state['mode']}{score}; left:+ / drag box, right:-")
            self._label(image, "p:points b:box r:run u:undo c:clear Enter:accept q:abort", 46)
            cv2.imshow(self.window, image)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("p"):
                state["mode"] = "point"
            elif key == ord("b"):
                state["mode"] = "box"
            elif key == ord("u"):
                if prompts["negative_points"]:
                    prompts["negative_points"].pop()
                elif prompts["positive_points"]:
                    prompts["positive_points"].pop()
                elif prompts.get("box") is not None:
                    prompts["box"] = None
                state["dirty"] = True
            elif key == ord("c"):
                prompts.update(positive_points=[], negative_points=[], box=None)
                state.update(mask=None, score=None, dirty=True)
            elif key == ord("r"):
                state["mask"], state["score"] = self.models.segment_prompts(
                    rgb, prompts["positive_points"], prompts["negative_points"], prompts.get("box"))
                state["dirty"] = False
            elif key in KEY_ENTER and state["mask"] is not None and not state["dirty"]:
                cv2.setMouseCallback(self.window, lambda *args: None)
                return state["mask"], float(state["score"])
            elif key == ord("q"):
                raise RealEpisodeError("用户取消SAM提示标注")

    def edit_exclusion_rois(self, reference: int):
        base = self._image(reference)
        state = {"drag_start": None}
        rois = self.annotations["exclusion_rois"]

        def mouse(event, x, y, flags, parameter):
            if event == cv2.EVENT_LBUTTONDOWN:
                state["drag_start"] = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and state["drag_start"] is not None:
                x0, y0 = state["drag_start"]
                if abs(x - x0) >= 2 and abs(y - y0) >= 2:
                    rois.append([min(x0, x), min(y0, y), max(x0, x) + 1, max(y0, y) + 1])
                state["drag_start"] = None

        cv2.setMouseCallback(self.window, mouse)
        while True:
            image = base.copy()
            for roi in rois:
                x0, y0, x1, y1 = roi
                cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), (0, 0, 255), 2)
            self._label(image, f"EXCLUDE grasp/hand ROIs={len(rois)}; drag rectangle")
            self._label(image, "u:undo c:clear Enter:accept q:abort", 46)
            cv2.imshow(self.window, image)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("u") and rois:
                rois.pop()
            elif key == ord("c"):
                rois.clear()
            elif key in KEY_ENTER:
                cv2.setMouseCallback(self.window, lambda *args: None)
                return
            elif key == ord("q"):
                raise RealEpisodeError("用户取消排除ROI标注")

    def annotate_grasps(self, reference: int):
        index = reference
        partial = {}
        for item in self.annotations.get("grasp_keyframes", []):
            partial[int(item["frame_index"])] = {"left_xy": item["left_xy"], "right_xy": item["right_xy"]}
        state = {"current": index}

        def mouse(event, x, y, flags, parameter):
            current = state["current"]
            item = partial.setdefault(current, {})
            if event == cv2.EVENT_LBUTTONDOWN:
                item["left_xy"] = [x, y]
            elif event == cv2.EVENT_RBUTTONDOWN:
                item["right_xy"] = [x, y]

        cv2.setMouseCallback(self.window, mouse)
        while True:
            index = state["current"]
            image = self._image(index)
            item = partial.get(index, {})
            if "left_xy" in item:
                cv2.circle(image, tuple(item["left_xy"]), 7, (255, 0, 255), -1)
            if "right_xy" in item:
                cv2.circle(image, tuple(item["right_xy"]), 7, (255, 255, 0), -1)
            complete = sum("left_xy" in value and "right_xy" in value for value in partial.values())
            self._label(image, f"GRASP new={index} source={self.episode.frames[index].color_source_frame_number}; complete={complete}")
            self._label(image, "left:L(magenta) right:R(cyan) n/p:navigate u:clear Enter:finish q:abort", 46)
            cv2.imshow(self.window, image)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("n"), 83, 100):
                state["current"] = min(index + 1, len(self.episode.frames) - 1)
            elif key in (ord("p"), 81, 97):
                state["current"] = max(index - 1, 0)
            elif key == ord("u"):
                partial.pop(index, None)
            elif key in KEY_ENTER:
                output = []
                for frame_index in sorted(partial):
                    value = partial[frame_index]
                    if "left_xy" in value and "right_xy" in value:
                        output.append({"frame_index": frame_index,
                                       "source_identity": self.episode.frames[frame_index].color_identity,
                                       "left_xy": value["left_xy"], "right_xy": value["right_xy"]})
                self.annotations["grasp_keyframes"] = output
                cv2.setMouseCallback(self.window, lambda *args: None)
                return
            elif key == ord("q"):
                raise RealEpisodeError("用户取消抓取关键帧标注")

    def run(self):
        reference = self.select_reference()
        _, _ = self.segment_reference(reference)
        self.edit_exclusion_rois(reference)
        self.annotate_grasps(reference)
        self.annotations["annotation_provenance"] = "OpenCV人工点击；左右抓取位置是视觉标注，不是FK"
        self.annotations["interpolation_method"] = "真实color源时间上的左右像素线性插值，范围外无效"
        return self.annotations


def run_annotation(episode, models, initial=None) -> dict:
    gui = AnnotationGUI(episode, models, initial)
    try:
        return gui.run()
    finally:
        gui.close()
