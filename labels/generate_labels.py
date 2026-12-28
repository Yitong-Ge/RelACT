#!/usr/bin/env python3
"""Offline pseudo-label generation (Algorithm S1, Section S.III).

For every episode: coupling indicator from the hand joints -> for each coupling
interval: SAM 2 mask at tau_0 (one prompt per interval) -> erosion by k pixels
-> grid sampling of M pixels outside the hand neighbourhoods -> CoTracker over
the interval -> lifting with the aligned depth -> per-step validity and the
deformation descriptor eta = [alpha, beta, theta, kappa, E_tot].

Inputs : HDF5 episodes, prompts.json (labels/make_prompts.py),
         <rgbd_dir>/episode_<i>_rgbd.h5 (labels/extract_rgbd.py)
Output : <out_dir>/episode_<i>_labels.npz  with eta (T,5), c (T,), chi (T,)
         <out_dir>/episode_<i>_report.json and _overview.png for inspection

    python3 labels/generate_labels.py --dataset_dir <hdf5 dir> --rgbd_dir rgbd_out/hat \
        --prompts prompts_hat.json --out_dir labels_out/hat --num_episodes 50
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from labels.coupling import coupling_indicator, coupling_intervals, DEFAULT_PINCH
from labels.descriptor import deformation_descriptor

N_ETA = 5


# --------------------------------------------------------------------------
# geometry helpers (pure numpy, unit-tested)
# --------------------------------------------------------------------------
def erode(mask, k):
    import cv2
    if k <= 0:
        return mask.astype(bool)
    ker = np.ones((2 * k + 1, 2 * k + 1), np.uint8)
    return cv2.erode(mask.astype(np.uint8), ker) > 0


def project(points_base, T_base_cam, K):
    """Pixel coordinates (N, 2) and depth (N,) of base-frame points."""
    T_cam_base = np.linalg.inv(T_base_cam)
    pc = points_base @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
    uv = pc[:, :2] / pc[:, 2:3] * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    return uv, pc[:, 2]


def sample_grid_points(mask, M, hand_px=(), r_h=20.0):
    """Regular grid inside the mask with about M points, excluding discs of
    radius r_h around the hand projections. Returns (N, 2) pixel xy."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 2))
    spacing = max(1.0, np.sqrt(len(xs) / max(M, 1)))
    gx = np.arange(xs.min(), xs.max() + 1, spacing)
    gy = np.arange(ys.min(), ys.max() + 1, spacing)
    X, Y = np.meshgrid(gx, gy)
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    ij = np.round(pts).astype(int)
    ij[:, 0] = np.clip(ij[:, 0], 0, mask.shape[1] - 1)
    ij[:, 1] = np.clip(ij[:, 1], 0, mask.shape[0] - 1)
    pts = pts[mask[ij[:, 1], ij[:, 0]]]
    for h in hand_px:
        if h is not None and np.all(np.isfinite(h)):
            pts = pts[np.linalg.norm(pts - np.asarray(h)[None], axis=1) > r_h]
    if len(pts) > M:                                   # number bounded by M
        idx = np.round(np.linspace(0, len(pts) - 1, M)).astype(int)
        pts = pts[idx]
    return pts


def lift(tracks, vis, depth_of_step, K, T_base_cam, depth_scale, zmin=0.15, zmax=2.5):
    """tracks (T, N, 2) pixel xy, vis (T, N) bool, depth_of_step: list of
    (H, W) uint16 arrays or None. Returns X (T, N, 3) base frame and the
    weights w (T, N) of Eq. (point_weight)."""
    T, N = vis.shape
    X = np.zeros((T, N, 3))
    w = np.zeros((T, N))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    for t in range(T):
        D = depth_of_step[t]
        if D is None or not np.all(np.isfinite(T_base_cam[t])):
            continue
        H, W = D.shape
        px = np.round(tracks[t]).astype(int)
        inside = (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        z = np.zeros(N)
        z[inside] = D[px[inside, 1], px[inside, 0]] * depth_scale
        ok = inside & vis[t] & (z > zmin) & (z < zmax)
        xc = np.stack([(tracks[t, :, 0] - cx) / fx * z, (tracks[t, :, 1] - cy) / fy * z, z], 1)
        X[t] = xc @ T_base_cam[t][:3, :3].T + T_base_cam[t][:3, 3]
        w[t] = ok.astype(float)
    return X, w


def descriptor_sequence(X, w, p_l, p_r, f_min=0.65, g_up=np.array([0.0, 0.0, 1.0])):
    """eta (T, 5) and validity chi (T,) over one coupling interval whose first
    step is the reference. Points without a valid reference are dropped."""
    T, N = w.shape
    ref_ok = w[0] > 0
    eta = np.zeros((T, N_ETA))
    chi = np.zeros(T)
    n_ref = int(ref_ok.sum())
    if n_ref < 6:
        return eta, chi
    x_ref = X[0, ref_ok]
    for t in range(T):
        wt = w[t, ref_ok]
        if wt.sum() / n_ref < f_min:                    # frame invalid
            continue
        d = deformation_descriptor(x_ref, X[t, ref_ok], wt, p_l[t], p_r[t], g_up=g_up)
        eta[t] = [d["alpha"], d["beta"], d["theta"], d["kappa"], d["e_tot"]]
        chi[t] = 1.0
    return eta, chi


def unique_frame_index(frames_hash):
    """Map each step to the index of its distinct frame (the 50 Hz HDF5 holds
    repeated copies of the 30 Hz camera frames)."""
    keep, step_to_u = [], []
    last = None
    for h in frames_hash:
        if h != last:
            keep.append(len(step_to_u))
            last = h
        step_to_u.append(len(keep) - 1)
    return np.asarray(keep), np.asarray(step_to_u)


# --------------------------------------------------------------------------
# foundation models (lazy imports)
# --------------------------------------------------------------------------
class Sam2:
    def __init__(self, model_id, device):
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.pred = SAM2ImagePredictor.from_pretrained(model_id, device=device)

    def __call__(self, img, prompt):
        import torch
        with torch.inference_mode():
            self.pred.set_image(img)
            pts = np.asarray(prompt.get("points") or [], dtype=np.float32)
            lab = np.asarray(prompt.get("labels") or [], dtype=np.int32)
            box = prompt.get("box")
            masks, _, _ = self.pred.predict(
                point_coords=pts if len(pts) else None, point_labels=lab if len(lab) else None,
                box=np.asarray(box, dtype=np.float32) if box else None, multimask_output=False)
        return masks[0] > 0


class CoTrackerOffline:
    """Offline CoTracker3 (Section S.III): the whole interval is tracked at once."""

    def __init__(self, device):
        import torch
        self.torch = torch
        self.device = device
        self.model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_offline").to(device).eval()

    def __call__(self, frames, queries_xy):
        """frames (T, H, W, 3) uint8, queries at frame 0. Returns tracks (T, N, 2), vis (T, N)."""
        torch = self.torch
        video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].float().to(self.device)
        q = np.concatenate([np.zeros((len(queries_xy), 1)), queries_xy], 1)
        q = torch.from_numpy(q).float()[None].to(self.device)
        with torch.inference_mode():
            tracks, vis = self.model(video, queries=q)
        return tracks[0].float().cpu().numpy(), vis[0].cpu().numpy() > 0.5


# --------------------------------------------------------------------------
def process_episode(ep, a, prompts, sam, tracker):
    import hashlib
    with h5py.File(os.path.join(a.dataset_dir, f"episode_{ep}.hdf5"), "r") as f:
        hand_state = f["/observations/hand_state"][:]
        ee = f["/observations/ee_state"][:]
        imgs = f[f"/observations/images/{a.camera}"]
        T = imgs.shape[0]
        c, hl, hr = coupling_indicator(hand_state, dt=a.dt, h_bar=a.h_bar,
                                       min_switch_s=a.min_switch_s, pinch=a.pinch)
        ivs = coupling_intervals(c)
        eta = np.zeros((T, N_ETA))
        chi = np.ones(T)                                   # uncoupled frames: eta = 0, valid
        report = dict(episode=ep, T=int(T), intervals=[])
        rg = h5py.File(os.path.join(a.rgbd_dir, f"episode_{ep}_rgbd.h5"), "r")
        K = rg["K"][:]
        depth_scale = float(rg["depth_scale"][()])
        sdi = rg["step_depth_idx"][:]
        Tbc = rg["T_base_cam"][:]
        p_l, p_r = ee[:, 0:3], ee[:, 7:10]

        for k, (s, e) in enumerate(ivs):
            chi[s:e] = 0.0
            pr = next((x for x in prompts.get(str(ep), []) if x["interval"] == k), None)
            info = dict(interval=k, tau0=int(s), tau_end=int(e))
            if pr is None or not (pr.get("points") or pr.get("box")):
                info["status"] = "no prompt"
                report["intervals"].append(info)
                continue
            img0 = imgs[s]
            mask = erode(sam(img0, pr), a.erode_k)
            hand_px = []
            if np.all(np.isfinite(Tbc[s])):
                uv, _ = project(np.stack([p_l[s], p_r[s]]), Tbc[s], K)
                hand_px = list(uv)
            q = sample_grid_points(mask, a.M, hand_px, a.r_h)
            info["n_points"] = int(len(q))
            if len(q) < 6:
                info["status"] = "too few points"
                report["intervals"].append(info)
                continue
            # track on distinct frames only
            hashes = [hashlib.md5(imgs[t].tobytes()).hexdigest() for t in range(s, e)]
            keep, step_to_u = unique_frame_index(hashes)
            frames = np.stack([imgs[s + i] for i in keep])
            tr_u, vis_u = tracker(frames, q)
            tracks, vis = tr_u[step_to_u], vis_u[step_to_u]
            depth = [rg["depth"][sdi[t]] if sdi[t] >= 0 else None for t in range(s, e)]
            X, w = lift(tracks, vis, depth, K, Tbc[s:e], depth_scale)
            et, ch = descriptor_sequence(X, w, p_l[s:e], p_r[s:e], a.f_min, np.asarray(a.g_up))
            eta[s:e], chi[s:e] = et, ch
            info.update(status="ok", invalid_fraction=float(1 - ch.mean()))
            report["intervals"].append(info)
            if a.save_tracks:
                np.savez_compressed(os.path.join(a.out_dir, f"episode_{ep}_iv{k}_tracks.npz"),
                                    tracks=tracks, vis=vis, X=X, w=w, query=q, mask=mask)
            _overview(a, ep, k, img0, mask, q, et, ch)
        rg.close()

    coupled = c > 0
    inv = float(1 - chi[coupled].mean()) if coupled.any() else 0.0
    report["invalid_fraction_coupled"] = inv
    report["discarded"] = bool(coupled.any() and inv > a.max_invalid)
    if report["discarded"]:                                # episode excluded from L_aux
        chi[:] = 0.0
    np.savez(os.path.join(a.out_dir, f"episode_{ep}_labels.npz"),
             eta=eta.astype(np.float32), c=c.astype(np.float32), chi=chi.astype(np.float32),
             h_l=hl.astype(np.float32), h_r=hr.astype(np.float32))
    with open(os.path.join(a.out_dir, f"episode_{ep}_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"episode {ep}: {len(ivs)} interval(s), invalid coupled fraction {inv:.2f}"
          + ("  -> DISCARDED" if report["discarded"] else ""))
    return report


def _overview(a, ep, k, img0, mask, q, eta, chi):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].imshow(img0)
    ax[0].contour(mask, levels=[0.5], colors="w", linewidths=0.8)
    ax[0].plot(q[:, 0], q[:, 1], ".", ms=2, color="#B64342")
    ax[0].set_axis_off()
    names = ["alpha", "beta", "theta [1/m]", "kappa [1/m]", "E_tot [m]"]
    t = np.arange(len(eta)) * a.dt
    e = np.where(chi[:, None] > 0, eta, np.nan)
    for i in range(N_ETA):
        ax[1].plot(t, e[:, i] / (np.nanstd(e[:, i]) + 1e-9), lw=0.8, label=names[i])
    ax[1].set_xlabel("time in interval [s]")
    ax[1].set_ylabel("component / its std")
    ax[1].legend(fontsize=6, ncol=5, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, f"episode_{ep}_iv{k}_overview.png"), dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--rgbd_dir", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num_episodes", type=int, required=True)
    p.add_argument("--episodes", type=int, nargs="*", default=None)
    p.add_argument("--camera", default="head")
    p.add_argument("--sam2_model", default="facebook/sam2.1-hiera-large")
    p.add_argument("--device", default="cuda")
    # parameters of Section S.III
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--h_bar", type=float, default=0.8)
    p.add_argument("--min_switch_s", type=float, default=0.3)
    p.add_argument("--pinch", type=float, nargs=6, default=DEFAULT_PINCH)
    p.add_argument("--erode_k", type=int, default=5)
    p.add_argument("--M", type=int, default=300)
    p.add_argument("--r_h", type=float, default=20.0)
    p.add_argument("--f_min", type=float, default=0.65)
    p.add_argument("--max_invalid", type=float, default=0.35)
    p.add_argument("--g_up", type=float, nargs=3, default=[0.0, 0.0, 1.0],
                   help="upward vertical in the base frame")
    p.add_argument("--save_tracks", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.prompts) as f:
        prompts = json.load(f)
    sam = Sam2(a.sam2_model, a.device)
    tracker = CoTrackerOffline(a.device)
    eps = a.episodes if a.episodes else range(a.num_episodes)
    reports = [process_episode(ep, a, prompts, sam, tracker) for ep in eps]
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(dict(params=vars(a), episodes=reports,
                       n_discarded=sum(r["discarded"] for r in reports)), f, indent=1)


if __name__ == "__main__":
    main()
