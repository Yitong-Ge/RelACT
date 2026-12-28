#!/usr/bin/env python3
"""Print the coupling intervals found from the hand joint readings, to check the
closure normalization (pinch posture) and the threshold h_bar before labelling.

    python3 labels/check_coupling.py --dataset_dir <hdf5 dir> --num_episodes 50
"""
import argparse
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from labels.coupling import coupling_indicator, coupling_intervals, DEFAULT_PINCH

p = argparse.ArgumentParser()
p.add_argument("--dataset_dir", required=True)
p.add_argument("--num_episodes", type=int, required=True)
p.add_argument("--h_bar", type=float, default=0.8)
p.add_argument("--pinch", type=float, nargs=6, default=DEFAULT_PINCH)
a = p.parse_args()
for ep in range(a.num_episodes):
    with h5py.File(os.path.join(a.dataset_dir, f"episode_{ep}.hdf5"), "r") as f:
        hs = f["/observations/hand_state"][:]
    c, hl, hr = coupling_indicator(hs, h_bar=a.h_bar, pinch=a.pinch)
    ivs = coupling_intervals(c)
    print(f"ep {ep:3d}  T={len(c):5d}  closure L max {hl.max():.2f}  R max {hr.max():.2f}  "
          f"intervals {[(int(s), int(e)) for s, e in ivs]}")
    if ep == 0:
        print("   hand_state range per joint:", np.round(hs.min(0), 1).tolist(), np.round(hs.max(0), 1).tolist())
