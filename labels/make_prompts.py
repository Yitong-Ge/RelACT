#!/usr/bin/env python3
"""Collect one SAM 2 prompt per coupling interval (Section S.III).

Interactive mode (needs a display): for each interval the reference frame
tau_0 is shown. Left click = positive point, right click = negative point
(e.g. on the hat crown, so that only the brim is kept), 'r' = reset,
Enter/Space = accept, 'q' = quit and save.

Headless mode (--export_only): writes the reference frames as PNG with a pixel
grid and a prompts.json template that can be filled in by hand.

    python3 labels/make_prompts.py --dataset_dir <hdf5 dir> --out prompts_hat.json
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from labels.coupling import coupling_indicator, coupling_intervals, DEFAULT_PINCH


def _grid(img, step=50):
    out = img.copy()
    out[::step, :, :] = (out[::step, :, :] * 0.5 + 127).astype(np.uint8)
    out[:, ::step, :] = (out[:, ::step, :] * 0.5 + 127).astype(np.uint8)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num_episodes", type=int, required=True)
    p.add_argument("--camera", default="head")
    p.add_argument("--export_only", action="store_true")
    p.add_argument("--png_dir", default=None)
    p.add_argument("--h_bar", type=float, default=0.8)
    p.add_argument("--min_switch_s", type=float, default=0.3)
    p.add_argument("--pinch", type=float, nargs=6, default=DEFAULT_PINCH)
    a = p.parse_args()

    prompts = {}
    if os.path.exists(a.out):
        with open(a.out) as f:
            prompts = json.load(f)
    png_dir = a.png_dir or os.path.splitext(a.out)[0] + "_frames"
    os.makedirs(png_dir, exist_ok=True)

    import cv2
    for ep in range(a.num_episodes):
        with h5py.File(os.path.join(a.dataset_dir, f"episode_{ep}.hdf5"), "r") as f:
            c, _, _ = coupling_indicator(f["/observations/hand_state"][:], h_bar=a.h_bar,
                                         min_switch_s=a.min_switch_s, pinch=a.pinch)
            ivs = coupling_intervals(c)
            frames = [f[f"/observations/images/{a.camera}"][s] for s, _ in ivs]
        entry = prompts.get(str(ep), [])
        for k, ((s, e), img) in enumerate(zip(ivs, frames)):
            cv2.imwrite(os.path.join(png_dir, f"ep{ep}_iv{k}_tau{s}.png"), _grid(img)[..., ::-1])
            if any(x["interval"] == k and x.get("points") for x in entry):
                continue
            item = dict(interval=k, tau0=int(s), tau_end=int(e), points=[], labels=[], box=None)
            if not a.export_only:
                pts, lab = [], []
                win = f"episode {ep} interval {k} (tau0={s})"

                def on_mouse(ev, x, y, *_):
                    if ev == cv2.EVENT_LBUTTONDOWN:
                        pts.append([x, y]); lab.append(1)
                    elif ev == cv2.EVENT_RBUTTONDOWN:
                        pts.append([x, y]); lab.append(0)
                cv2.namedWindow(win)
                cv2.setMouseCallback(win, on_mouse)
                while True:
                    vis = img[..., ::-1].copy()
                    for (x, y), l in zip(pts, lab):
                        cv2.circle(vis, (x, y), 5, (0, 255, 0) if l else (0, 0, 255), -1)
                    cv2.imshow(win, vis)
                    key = cv2.waitKey(30) & 0xFF
                    if key in (13, 32):
                        break
                    if key == ord("r"):
                        pts.clear(); lab.clear()
                    if key == ord("q"):
                        cv2.destroyAllWindows()
                        prompts[str(ep)] = entry + [item]
                        with open(a.out, "w") as f:
                            json.dump(prompts, f, indent=1)
                        return
                cv2.destroyWindow(win)
                item["points"], item["labels"] = pts, lab
            entry = [x for x in entry if x["interval"] != k] + [item]
        prompts[str(ep)] = entry
        with open(a.out, "w") as f:
            json.dump(prompts, f, indent=1)
    print("saved", a.out, "| reference frames in", png_dir)


if __name__ == "__main__":
    main()
