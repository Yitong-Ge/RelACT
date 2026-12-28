#!/usr/bin/env python3
"""Train RelAct (or one of its ablations) on Kuavo HDF5 demonstrations.

Full RelAct (paper defaults):
    python3 train_relact.py --dataset_dir data/hat --ckpt_dir ckpts/hat_relact \
        --label_dir labels_out/hat --episode_ids $(seq 1 50) --seed 0

Ablations (same data and seed):
    ACT                 --rpr none     --baf none     --no_aux --lambda_smooth 0
    + always-relative   --rpr always   --baf none     --no_aux --lambda_smooth 0
    + coupling-adaptive --rpr adaptive --baf none              --lambda_smooth 0
    + fixed-gate BAF    --rpr adaptive --baf fixed             --lambda_smooth 0
    + coupling-only BAF --rpr adaptive --baf coupling          --lambda_smooth 0
    + deform-aware BAF  --rpr adaptive --baf deform            --lambda_smooth 0
    full RelAct         --rpr adaptive --baf deform            --lambda_smooth 0.002
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from relact.dataset import RelActDataset, compute_stats, save_stats, stats_for_policy
from relact.model import RelActConfig, RelActPolicy


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s + worker_id)
    random.seed(s + worker_id)


def main(a):
    set_seed(a.seed)
    if a.episode_ids is not None:
        ids = sorted(a.episode_ids)
    elif a.num_episodes is not None:
        ids = list(range(a.num_episodes))
    else:
        raise SystemExit("specify --episode_ids or --num_episodes")
    if not ids:
        raise SystemExit("at least one training episode is required")
    n_ep = len(ids)
    rng = np.random.RandomState(a.seed)
    if a.val_ratio > 0:
        perm = rng.permutation(ids)
        n_val = max(1, int(round(a.val_ratio * n_ep)))
        val_ids, train_ids = sorted(perm[:n_val].tolist()), sorted(perm[n_val:].tolist())
    else:                                   # paper: all demonstrations are used for training
        train_ids, val_ids = ids, []
    if a.train_subset:                       # data-efficiency study: N in {30, 40}
        train_ids = sorted(rng.choice(train_ids, a.train_subset, replace=False).tolist())

    os.makedirs(a.ckpt_dir, exist_ok=True)
    cfg = RelActConfig(chunk_size=a.chunk_size, hidden_dim=a.hidden_dim,
                       dim_feedforward=a.dim_feedforward, lr=a.lr, lr_backbone=a.lr,
                       enc_layers=a.enc_layers, dec_layers=a.dec_layers, nheads=a.nheads,
                       camera_names=tuple(a.camera_names),
                       rpr=a.rpr, baf=a.baf, use_aux=not a.no_aux,
                       lambda_kl=a.kl_weight, lambda_smooth=a.lambda_smooth,
                       lambda_aux=a.lambda_aux, lambda_c=a.lambda_c, huber_zeta=a.huber_zeta,
                       pretrained_backbone=not a.no_pretrained).validate()
    if cfg.use_aux and not a.label_dir:
        raise SystemExit("--label_dir is required when the auxiliary head is used")

    stats = compute_stats(a.dataset_dir, train_ids, a.quat_order,
                          a.label_dir if cfg.use_aux else None, cfg.rpr)
    if cfg.baf == "deform" and stats["n_valid_eta_frames"] == 0:
        raise SystemExit("baf='deform' needs deformation labels (eta); the label files contain none. "
                         "Use --baf coupling/fixed with coupling-only labels.")
    save_stats(stats, os.path.join(a.ckpt_dir, "stats.json"))
    meta = dict(config=cfg.to_dict(), train_ids=train_ids, val_ids=val_ids, args=vars(a))
    with open(os.path.join(a.ckpt_dir, "run_config.json"), "w") as f:
        json.dump(meta, f, indent=1)

    ds = RelActDataset(a.dataset_dir, train_ids, stats, cfg.chunk_size, cfg.camera_names,
                       a.label_dir if cfg.use_aux else None, a.quat_order)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                    worker_init_fn=worker_init, drop_last=False, pin_memory=True)
    val_dl = None
    if val_ids:
        vds = RelActDataset(a.dataset_dir, val_ids, stats, cfg.chunk_size, cfg.camera_names,
                            a.label_dir if cfg.use_aux else None, a.quat_order)
        val_dl = DataLoader(vds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers,
                            worker_init_fn=worker_init)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = RelActPolicy(cfg, stats_for_policy(stats)).to(dev)
    print(f"added parameters (BAF + abs-left + aux heads): {policy.added_parameter_count()}")
    opt = policy.configure_optimizer()

    log = []
    t0 = time.time()
    for epoch in range(a.num_epochs):
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        epoch_t0 = time.time()
        policy.train()
        acc = {}
        for batch in dl:
            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            losses, _ = policy.compute_loss(batch)
            opt.zero_grad()
            losses["loss"].backward()
            opt.step()
            for k, v in losses.items():
                acc.setdefault(k, []).append(float(v))
        row = {"epoch": epoch, **{f"train_{k}": float(np.mean(v)) for k, v in acc.items()}}
        if val_dl is not None and epoch % a.val_every == 0:
            policy.eval()
            vacc = {}
            with torch.no_grad():
                for batch in val_dl:
                    batch = {k: v.to(dev) for k, v in batch.items()}
                    losses, _ = policy.compute_loss(batch)
                    for k, v in losses.items():
                        vacc.setdefault(k, []).append(float(v))
            row.update({f"val_{k}": float(np.mean(v)) for k, v in vacc.items()})
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        row["epoch_sec"] = time.time() - epoch_t0
        if dev.type == "cuda":
            row["gpu_max_allocated_mb"] = torch.cuda.max_memory_allocated(dev) / 1024 ** 2
            row["gpu_max_reserved_mb"] = torch.cuda.max_memory_reserved(dev) / 1024 ** 2
        log.append(row)
        if epoch % 100 == 0:
            print(f"epoch {epoch:5d}  loss {row['train_loss']:.5f}  "
                  + "  ".join(f"{k[6:]} {v:.4f}" for k, v in row.items()
                              if k.startswith("train_") and k != "train_loss")
                  + f"  ({time.time() - t0:.0f}s)")
        if a.save_every and epoch % a.save_every == 0 and epoch > 0:
            torch.save(policy.state_dict(), os.path.join(a.ckpt_dir, f"policy_epoch_{epoch}.ckpt"))

    # paper: the checkpoint at the end of training is evaluated
    torch.save(policy.state_dict(), os.path.join(a.ckpt_dir, "policy_last.ckpt"))
    with open(os.path.join(a.ckpt_dir, "train_log.json"), "w") as f:
        json.dump(log, f)
    print("saved", os.path.join(a.ckpt_dir, "policy_last.ckpt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", required=True, help="directory containing episode_<i>.hdf5")
    p.add_argument("--camera_names", nargs="+", default=["head"], help="HDF5 image dataset names")
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--label_dir", default=None, help="output directory of labels/generate_labels.py")
    p.add_argument("--quat_order", default="xyzw", choices=["xyzw", "wxyz"],
                   help="quaternion order in the HDF5 files (Kuavo /humanoid_ee_State: xyzw)")
    p.add_argument("--num_episodes", type=int, default=None)
    p.add_argument("--episode_ids", type=int, nargs="+", default=None,
                   help="explicit training episodes, e.g. $(seq 1 50); overrides --num_episodes")
    p.add_argument("--val_ratio", type=float, default=0.0, help="0 = train on all demonstrations (paper)")
    p.add_argument("--val_every", type=int, default=50)
    p.add_argument("--train_subset", type=int, default=0)
    p.add_argument("--rpr", default="adaptive", choices=["none", "always", "adaptive"])
    p.add_argument("--baf", default="deform", choices=["none", "fixed", "coupling", "deform"])
    p.add_argument("--no_aux", action="store_true")
    p.add_argument("--kl_weight", type=float, default=10.0)
    p.add_argument("--lambda_smooth", type=float, default=0.002)
    p.add_argument("--lambda_aux", type=float, default=0.1)
    p.add_argument("--lambda_c", type=float, default=1.0)
    p.add_argument("--huber_zeta", type=float, default=1.0)
    p.add_argument("--chunk_size", type=int, default=50)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--enc_layers", type=int, default=4)
    p.add_argument("--dec_layers", type=int, default=7)
    p.add_argument("--nheads", type=int, default=8)
    p.add_argument("--dim_feedforward", type=int, default=3200)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_epochs", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--no_pretrained", action="store_true", help="do not load ImageNet weights (tests only)")
    main(p.parse_args())
