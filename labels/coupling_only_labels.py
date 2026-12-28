#!/usr/bin/env python3
"""Coupling-only labels for demonstrations without depth.

Writes <out_dir>/episode_<i>_labels.npz with the coupling indicator c from the
hand joint readings (Section S.III) and no deformation labels:
    eta = 0, chi = 0 (eta term excluded), chi_c = 1 (coupling term used).
Sufficient for --rpr adaptive and --baf {fixed, coupling}; not for --baf deform.

    python3 labels/coupling_only_labels.py --dataset_dir <hdf5 dir> --num_episodes 50 --out_dir labels_c/hat
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from labels.coupling import coupling_indicator, coupling_intervals, DEFAULT_PINCH

p = argparse.ArgumentParser()
p.add_argument("--dataset_dir", required=True)
p.add_argument("--num_episodes", type=int, default=None)
p.add_argument("--episode_ids", type=int, nargs="+", default=None)
p.add_argument("--out_dir", required=True)
p.add_argument("--h_bar", type=float, default=0.8)
p.add_argument("--min_switch_s", type=float, default=0.3)
p.add_argument("--pinch", type=float, nargs=6, default=DEFAULT_PINCH)
a = p.parse_args()
if a.episode_ids is None and a.num_episodes is None:
    p.error("specify --episode_ids or --num_episodes")
os.makedirs(a.out_dir, exist_ok=True)
summary = {}
for ep in (a.episode_ids if a.episode_ids else range(a.num_episodes)):
    with h5py.File(os.path.join(a.dataset_dir, f"episode_{ep}.hdf5"), "r") as f:
        hs = f["/observations/hand_state"][:]
    c, hl, hr = coupling_indicator(hs, h_bar=a.h_bar, min_switch_s=a.min_switch_s, pinch=a.pinch)
    T = len(c)
    np.savez(os.path.join(a.out_dir, f"episode_{ep}_labels.npz"),
             eta=np.zeros((T, 5), np.float32), c=c.astype(np.float32),
             chi=np.zeros(T, np.float32), chi_c=np.ones(T, np.float32),
             h_l=hl.astype(np.float32), h_r=hr.astype(np.float32))
    ivs = [(int(s), int(e)) for s, e in coupling_intervals(c)]
    summary[ep] = dict(T=T, intervals=ivs, coupled_fraction=float(c.mean()))
    print(f"ep {ep:3d}  T={T:5d}  coupled {c.mean():.2f}  intervals {ivs}")
with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
    json.dump(dict(params=vars(a), episodes=summary), f, indent=1)
