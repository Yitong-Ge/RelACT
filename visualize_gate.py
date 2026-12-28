#!/usr/bin/env python3
"""Offline inspection of the auxiliary head and the BAF gate on recorded
episodes: gate over time and auxiliary-head accuracy (Section S.IX).

For every step of an episode the trained policy is queried with z = 0 and the
current-step outputs are stored: measured coupling c(tau), predicted coupling
c_hat_1 (next step), gate g_0, and the de-normalized descriptor prediction
eta_hat_0. When pseudo-labels are given, the script also reports
  * the delay between the predicted and the labelled grasp onset,
  * RMSE and Pearson r of eta_hat against the pseudo-labels on valid coupled frames.
Use episodes that were NOT used for training for the accuracy numbers.

    python3 visualize_gate.py --ckpt_dir ckpts/hat_relact --dataset_dir <hdf5 dir> \
        --label_dir labels_out/hat --episodes 0 --out gate_hat
"""
import argparse
import json
import os

import h5py
import numpy as np
import torch

from deploy_relact import load_policy, preprocess
from relact.dataset import load_labels

NAMES = ["alpha", "beta", "theta", "kappa", "E_tot"]


def run_episode(policy, stats, path, labels, device, stride):
    with h5py.File(path, "r") as f:
        ee = f["/observations/ee_state"][:]
        hand = f["/observations/hand_state"][:]
        imgs = f["/observations/images/head"]
        T = len(ee)
        steps = np.arange(0, T, stride)
        rec = dict(step=steps, c_now=[], c_hat=[], gate=[], eta_hat=[],
                   c_hat_chunk=[], gate_chunk=[], c_used_chunk=[])
        eta_lab, c_lab, chi = labels
        for t in steps:
            qn, img = preprocess(ee[t], hand[t], imgs[t], stats, device)
            c_now = float(c_lab[t]) if c_lab is not None else 0.0
            _, out = policy.act(qn, img, torch.tensor([c_now], device=device))
            rec["c_now"].append(c_now)
            rec["c_hat"].append(float(out["c_hat"][0, 1]) if "c_hat" in out else np.nan)
            rec["gate"].append(float(out["gate"][0, 0]) if "gate" in out else np.nan)
            eh = out["eta_hat"][0, 0].cpu().numpy() * stats["eta_scale"] if "eta_hat" in out else np.full(5, np.nan)
            rec["eta_hat"].append(eh)
            H = policy.H
            rec["c_hat_chunk"].append(out["c_hat"][0].cpu().numpy() if "c_hat" in out else np.full(H, np.nan))
            rec["gate_chunk"].append(out["gate"][0].cpu().numpy() if "gate" in out else np.full(H, np.nan))
            rec["c_used_chunk"].append(out["c_used"][0].cpu().numpy() if "c_used" in out else np.full(H, np.nan))
    return {k: np.asarray(v) for k, v in rec.items()}


def horizon_series(rec, k, T):
    """Prediction made at step t for step t+k, placed at t+k."""
    tgt = rec["step"] + k
    keep = tgt < T
    return tgt[keep], rec["c_hat_chunk"][keep, k], rec["gate_chunk"][keep, k]


def onset_delay_targets(tgt, c_lab, c_pred, dt):
    """Signed delay (s) of the first predicted onset relative to each labelled onset."""
    lab_on = np.flatnonzero(np.diff(np.r_[0, (c_lab > 0.5).astype(int)]) == 1)
    pred = (c_pred > 0.5).astype(int)
    pred_on = tgt[np.flatnonzero(np.diff(np.r_[0, pred]) == 1)]
    return [float((pred_on[np.argmin(np.abs(pred_on - i))] - i) * dt) for i in lab_on] if len(pred_on) else []


def onset_delays(steps, c_lab, c_hat, dt):
    lab_on = np.flatnonzero(np.diff(np.r_[0, c_lab[steps] > 0.5].astype(int)) == 1)
    pred_on = np.flatnonzero(np.diff(np.r_[0, c_hat > 0.5].astype(int)) == 1)
    out = []
    for i in lab_on:
        if len(pred_on):
            j = pred_on[np.argmin(np.abs(pred_on - i))]
            out.append(float((steps[j] - steps[i]) * dt))
    return out


def main(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, stats = load_policy(a.ckpt_dir, a.ckpt_name, device)
    os.makedirs(a.out, exist_ok=True)
    summary = {}
    for ep in a.episodes:
        path = os.path.join(a.dataset_dir, f"episode_{ep}.hdf5")
        with h5py.File(path, "r") as f:
            T = f["/action"].shape[0]
        eta_lab, c_lab, chi = load_labels(a.label_dir, ep, T) if a.label_dir else (None, None, None)
        rec = run_episode(policy, stats, path, (eta_lab, c_lab, chi), device, a.stride)
        np.savez(os.path.join(a.out, f"episode_{ep}_gate.npz"), **rec)
        s = dict(w_g=policy.baf.w_g.detach().cpu().tolist() if hasattr(policy, "baf") and hasattr(policy.baf, "w_g") else None)
        if a.label_dir and np.isfinite(rec["c_hat_chunk"]).any():
            s["horizon"] = {}
            for k in a.ks:
                if not 0 <= k < policy.H:
                    continue
                tgt, ck, gk = horizon_series(rec, k, T)
                s["horizon"][str(k)] = dict(
                    onset_delay_s=onset_delay_targets(tgt, c_lab, ck, a.dt),
                    coupling_accuracy=float(np.mean((ck > 0.5) == (c_lab[tgt] > 0.5))),
                    gate_mean_coupled=float(np.nanmean(gk[c_lab[tgt] > 0.5])) if (c_lab[tgt] > 0.5).any() else None,
                    gate_mean_uncoupled=float(np.nanmean(gk[c_lab[tgt] < 0.5])) if (c_lab[tgt] < 0.5).any() else None)
        if a.label_dir:
            st = rec["step"]
            s["onset_delay_s"] = onset_delays(st, c_lab, rec["c_hat"], a.dt)
            sel = (c_lab[st] > 0.5) & (chi[st] > 0.5)
            if sel.sum() > 3:
                s["eta_rmse"] = {n: float(np.sqrt(np.mean((rec["eta_hat"][sel, i] - eta_lab[st][sel, i]) ** 2)))
                                 for i, n in enumerate(NAMES)}
                s["eta_r"] = {n: float(np.corrcoef(rec["eta_hat"][sel, i], eta_lab[st][sel, i])[0, 1])
                              for i, n in enumerate(NAMES)}
                g = rec["gate"][sel]
                s["gate_vs_abs_eta_r"] = {n: float(np.corrcoef(g, np.abs(rec["eta_hat"][sel, i]))[0, 1])
                                          for i, n in enumerate(NAMES)} if np.isfinite(g).all() else None
        summary[str(ep)] = s
        _plot(a, ep, rec, c_lab, eta_lab, chi)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


def _plot(a, ep, rec, c_lab, eta_lab, chi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = rec["step"] * a.dt
    fig, ax = plt.subplots(3, 1, figsize=(7.0, 5.0), sharex=True)
    if c_lab is not None:
        ax[0].plot(t, c_lab[rec["step"]], color="0.5", lw=1, label="measured c")
    ax[0].plot(t, rec["c_hat"], color="#B64342", lw=1, label="predicted c (k=1)")
    ax[0].set_ylabel("coupling"); ax[0].legend(frameon=False, fontsize=7)
    for i, n in enumerate(NAMES[:4]):
        sc = np.nanstd(rec["eta_hat"][:, i]) + 1e-9
        ax[1].plot(t, np.abs(rec["eta_hat"][:, i]) / sc, lw=0.8, label=f"|{n}| pred.")
    ax[1].set_ylabel("|eta_hat| / std"); ax[1].legend(frameon=False, fontsize=6, ncol=4)
    ax[2].plot(t, rec["gate"], color="#4A6A8A", lw=1)
    ax[2].set_ylabel("gate g_0"); ax[2].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"episode_{ep}_gate.pdf"))
    fig.savefig(os.path.join(a.out, f"episode_{ep}_gate.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--ckpt_name", default="policy_last.ckpt")
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--label_dir", default=None)
    p.add_argument("--episodes", type=int, nargs="+", required=True)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--ks", type=int, nargs="+", default=[1, 10, 25, 49],
                   help="prediction horizons (chunk steps) for the coupling/gate analysis")
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--out", required=True)
    main(p.parse_args())