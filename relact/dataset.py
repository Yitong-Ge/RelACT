"""Kuavo HDF5 dataset with RelAct targets and pseudo-labels.

Per episode the following files are used:
    <dataset_dir>/episode_<i>.hdf5          original demonstration (unchanged)
    <label_dir>/episode_<i>_labels.npz      pseudo-labels from labels/generate_labels.py
                                            keys: eta (T,5), c (T,), chi (T,)
Each item is one random time step tau of one episode, as in ACT.
"""
import json
import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .actions import ee_to_internal, build_state, abs_to_rel, POSE_L

N_ETA = 5


def episode_path(dataset_dir, i):
    return os.path.join(dataset_dir, f"episode_{i}.hdf5")


def label_path(label_dir, i):
    return os.path.join(label_dir, f"episode_{i}_labels.npz")


def load_labels(label_dir, i, T, with_chi_c=False):
    """Pseudo-labels of one episode. Without a label file the episode gets
    eta = 0, c = 0 and chi = 0 (excluded from the auxiliary loss).
    chi_c is the validity of the coupling label; it equals chi unless the label
    file provides it (coupling-only labels: chi = 0, chi_c = 1)."""
    z = (np.zeros((T, N_ETA)), np.zeros(T), np.zeros(T))
    if label_dir is None or not os.path.exists(label_path(label_dir, i)):
        return z + (np.zeros(T),) if with_chi_c else z
    d = np.load(label_path(label_dir, i))
    eta, c, chi = d["eta"].astype(np.float64), d["c"].astype(np.float64), d["chi"].astype(np.float64)
    assert len(eta) == T, f"label length {len(eta)} != episode length {T} (episode {i})"
    if not with_chi_c:
        return eta, c, chi
    chi_c = d["chi_c"].astype(np.float64) if "chi_c" in d.files else chi
    return eta, c, chi, chi_c


def _mean_std(x, floor=1e-2):
    return x.mean(0).astype(np.float32), np.clip(x.std(0), floor, None).astype(np.float32)


def compute_stats(dataset_dir, episode_ids, quat_order, label_dir=None, rpr="adaptive"):
    """Standardization statistics of the training set (Section S.VI) and
    the descriptor scale s_eta over valid coupled frames (Sec. III-B)."""
    qpos_all, abs_all, rel_all, eta_valid = [], [], [], []
    for i in episode_ids:
        with h5py.File(episode_path(dataset_dir, i), "r") as f:
            qpos = build_state(f["/observations/ee_state"][:], f["/observations/hand_state"][:], quat_order)
            act = ee_to_internal(f["/action"][:], quat_order)
        qpos_all.append(qpos)
        abs_all.append(act)
        rel_all.append(abs_to_rel(act))
        eta, c, chi = load_labels(label_dir, i, len(act))
        sel = (c > 0.5) & (chi > 0.5)
        if sel.any():
            eta_valid.append(eta[sel])
    qpos_all = np.concatenate(qpos_all)
    abs_all = np.concatenate(abs_all)
    rel_all = np.concatenate(rel_all)
    s = {}
    s["qpos_mean"], s["qpos_std"] = _mean_std(qpos_all)
    s["abs_mean"], s["abs_std"] = _mean_std(abs_all)
    s["rel_mean"], s["rel_std"] = _mean_std(rel_all)
    s["absL_mean"], s["absL_std"] = s["abs_mean"][POSE_L].copy(), s["abs_std"][POSE_L].copy()
    if rpr == "none":
        s["act_mean"], s["act_std"] = s["abs_mean"], s["abs_std"]
    else:
        s["act_mean"], s["act_std"] = s["rel_mean"], s["rel_std"]
    s["n_valid_eta_frames"] = int(sum(len(e) for e in eta_valid))
    if eta_valid:
        s["eta_scale"] = np.clip(np.concatenate(eta_valid).std(0), 1e-6, None).astype(np.float32)
    else:
        s["eta_scale"] = np.ones(N_ETA, dtype=np.float32)
    s["quat_order"] = quat_order
    s["rpr"] = rpr
    return s


class RelActDataset(Dataset):
    def __init__(self, dataset_dir, episode_ids, stats, chunk_size, camera_names=("head",),
                 label_dir=None, quat_order="xyzw"):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.episode_ids = list(episode_ids)
        self.stats = stats
        self.H = chunk_size
        self.camera_names = list(camera_names)
        self.label_dir = label_dir
        self.quat_order = quat_order
        self.rpr = stats["rpr"]
        # labels are small; cache them
        self._labels = {}
        for i in self.episode_ids:
            with h5py.File(episode_path(dataset_dir, i), "r") as f:
                T = f["/action"].shape[0]
            self._labels[i] = load_labels(label_dir, i, T, with_chi_c=True)

    def __len__(self):
        return len(self.episode_ids)

    def __getitem__(self, index):
        i = self.episode_ids[index]
        H = self.H
        with h5py.File(episode_path(self.dataset_dir, i), "r") as f:
            T = f["/action"].shape[0]
            t = np.random.randint(T)
            ee, hand = f["/observations/ee_state"][t], f["/observations/hand_state"][t]
            imgs = [f[f"/observations/images/{c}"][t] for c in self.camera_names]
            act = f["/action"][t:t + H]
        qpos = build_state(ee, hand, self.quat_order)
        act_abs = ee_to_internal(act, self.quat_order)
        target = act_abs if self.rpr == "none" else abs_to_rel(act_abs)
        eta, c, chi, chi_c = (x[t:t + H] for x in self._labels[i])
        c_now = self._labels[i][1][t]

        n = len(act_abs)
        is_pad = np.zeros(H, dtype=bool)
        is_pad[n:] = True

        def pad(x, fill_last=True):
            if n == H:
                return x
            out = np.zeros((H,) + x.shape[1:], dtype=np.float64)
            out[:n] = x
            if fill_last:
                out[n:] = x[-1]
            return out

        s = self.stats
        target_n = (pad(target) - s["act_mean"]) / s["act_std"]
        absL_n = (pad(act_abs[:, POSE_L]) - s["absL_mean"]) / s["absL_std"]
        eta_n = pad(eta, fill_last=False) / s["eta_scale"]
        qpos_n = (qpos - s["qpos_mean"]) / s["qpos_std"]

        image = np.stack(imgs, 0)                                   # (cams, H, W, 3) uint8 RGB
        image = torch.from_numpy(image).float().div_(255.0).permute(0, 3, 1, 2)
        return dict(
            image=image,
            qpos=torch.from_numpy(qpos_n).float(),
            target=torch.from_numpy(target_n).float(),
            target_absL=torch.from_numpy(absL_n).float(),
            eta=torch.from_numpy(eta_n).float(),
            c=torch.from_numpy(pad(c)).float(),
            chi=torch.from_numpy(pad(chi, fill_last=False)).float(),
            chi_c=torch.from_numpy(pad(chi_c, fill_last=False)).float(),
            c_now=torch.tensor(float(c_now)),
            is_pad=torch.from_numpy(is_pad),
        )


def save_stats(stats, path):
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in stats.items()}
    with open(path, "w") as f:
        json.dump(out, f, indent=1)


def load_stats(path):
    with open(path) as f:
        d = json.load(f)
    return {k: (np.asarray(v, dtype=np.float32) if isinstance(v, list) else v) for k, v in d.items()}


def stats_for_policy(stats):
    keys = ("qpos_mean", "qpos_std", "act_mean", "act_std", "abs_mean", "abs_std",
            "absL_mean", "absL_std", "eta_scale")
    return {k: np.asarray(stats[k], dtype=np.float32) for k in keys}
