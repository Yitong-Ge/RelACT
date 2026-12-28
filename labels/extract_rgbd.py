#!/usr/bin/env python3
"""Extract aligned depth, intrinsics and camera extrinsics from the original
rosbags for the coupled steps of each HDF5 episode.

The HDF5 files contain only RGB. The offline labels
need the aligned depth and the camera pose in the frame of /humanoid_ee_State.
Because the HDF5 files store no timestamps, every HDF5 RGB frame is matched to
the bag color frame with identical pixels (the HDF5 images are nearest-neighbour
copies of the bag frames, stored losslessly), which gives its exact timestamp.

    pip install rosbags
    python3 labels/extract_rgbd.py --dataset_dir <hdf5 dir> --bag_map bag_map.json \
        --out_dir rgbd_out/hat --base_frame <frame of ee_state> \
        --camera_frame camera_color_optical_frame

bag_map.json: {"0": "/path/episode0.bag", "1": "/path/episode1.bag", ...}
Output per episode: <out_dir>/episode_<i>_rgbd.h5 with
    depth          (N, H, W) uint16   unique depth frames used
    step_depth_idx (T,)      int32    index into depth, -1 outside coupling intervals
    T_base_cam     (T, 4, 4) float64  camera pose in the base frame (NaN where unused)
    color_stamp    (T,)      float64  matched bag timestamp of each HDF5 frame (NaN if unmatched)
    K              (3, 3), depth_scale (scalar)
"""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict, deque
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from labels.coupling import coupling_indicator, coupling_intervals, DEFAULT_PINCH


def _stamp(msg):
    st = msg.header.stamp
    return st.sec + st.nanosec * 1e-9


def _img_array(msg):
    data = np.frombuffer(bytes(msg.data), dtype=np.uint16 if "16" in msg.encoding else np.uint8)
    ch = 1 if msg.encoding in ("16UC1", "mono16", "mono8", "8UC1") else 3
    arr = data.reshape(msg.height, msg.width, ch) if ch == 3 else data.reshape(msg.height, msg.width)
    return arr


def _hash(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


def _quat_to_R(x, y, z, w):
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class TFBuffer:
    """Minimal TF tree: nearest-in-time lookup, composition along the tree."""

    def __init__(self):
        self.static = {}
        self.dyn = defaultdict(list)       # (parent, child) -> [(t, T)]
        self.adj = defaultdict(set)

    def add(self, tf, static):
        tr, rq = tf.transform.translation, tf.transform.rotation
        T = np.eye(4)
        T[:3, :3] = _quat_to_R(rq.x, rq.y, rq.z, rq.w)
        T[:3, 3] = [tr.x, tr.y, tr.z]
        p, c = tf.header.frame_id.lstrip("/"), tf.child_frame_id.lstrip("/")
        if static:
            self.static[(p, c)] = T
        else:
            self.dyn[(p, c)].append((_stamp(tf), T))
        self.adj[p].add(c)
        self.adj[c].add(p)

    def finalize(self):
        for k in self.dyn:
            self.dyn[k].sort(key=lambda x: x[0])
            self.dyn[k] = (np.array([x[0] for x in self.dyn[k]]), [x[1] for x in self.dyn[k]])

    def _edge(self, p, c, t):
        if (p, c) in self.static:
            return self.static[(p, c)]
        ts, Ts = self.dyn[(p, c)]
        i = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1)) if len(ts) > 1 else 0
        if len(ts) > 1 and abs(ts[i - 1] - t) < abs(ts[i] - t):
            i -= 1
        return Ts[i]

    def lookup(self, target, source, t):
        """Pose of `source` in `target` (maps source coordinates to target)."""
        prev = {target: None}
        dq = deque([target])
        while dq:
            f = dq.popleft()
            if f == source:
                break
            for n in self.adj[f]:
                if n not in prev:
                    prev[n] = f
                    dq.append(n)
        if source not in prev:
            raise KeyError(f"no TF path {target} -> {source}; frames: {sorted(self.adj)}")
        path = [source]
        while prev[path[-1]] is not None:
            path.append(prev[path[-1]])
        path = path[::-1]                                    # target ... source
        T = np.eye(4)
        for a, b in zip(path[:-1], path[1:]):
            if (a, b) in self.static or (a, b) in self.dyn:
                T = T @ self._edge(a, b, t)
            else:
                T = T @ np.linalg.inv(self._edge(b, a, t))
        return T


def process_episode(ep, bag, a):
    from rosbags.highlevel import AnyReader
    with h5py.File(os.path.join(a.dataset_dir, f"episode_{ep}.hdf5"), "r") as f:
        hand_state = f["/observations/hand_state"][:]
        imgs = f[f"/observations/images/{a.camera}"]
        T = imgs.shape[0]
        c, _, _ = coupling_indicator(hand_state, dt=a.dt, h_bar=a.h_bar,
                                     min_switch_s=a.min_switch_s, pinch=a.pinch)
        need = np.zeros(T, bool)
        for s, e in coupling_intervals(c):
            need[s:e] = True
        h5_hash = {t: _hash(imgs[t]) for t in np.flatnonzero(need)}

    color, depth_stamps, depth_msgs_idx = {}, [], []
    tf = TFBuffer()
    K = None
    with AnyReader([Path(bag)]) as reader:
        topics = {a.color_topic, a.depth_topic, a.info_topic, "/tf", "/tf_static"}
        conns = [cn for cn in reader.connections if cn.topic in topics]
        # pass 1: color hashes, depth stamps, intrinsics, TF
        for cn, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, cn.msgtype)
            if cn.topic == a.color_topic:
                arr = _img_array(msg)
                st = _stamp(msg)
                color[_hash(arr)] = st
                color[_hash(arr[..., ::-1])] = st          # BGR <-> RGB
            elif cn.topic == a.depth_topic:
                depth_stamps.append(_stamp(msg))
            elif cn.topic == a.info_topic and K is None:
                k = getattr(msg, "K", None)
                if k is None:
                    k = getattr(msg, "k")
                K = np.asarray(k, dtype=np.float64).reshape(3, 3)
            elif cn.topic in ("/tf", "/tf_static"):
                for t_ in msg.transforms:
                    tf.add(t_, static=(cn.topic == "/tf_static"))
        tf.finalize()
        depth_stamps = np.asarray(depth_stamps)

        color_stamp = np.full(T, np.nan)
        for t, h in h5_hash.items():
            color_stamp[t] = color.get(h, np.nan)
        n_need, n_ok = int(need.sum()), int(np.isfinite(color_stamp[need]).sum())
        print(f"episode {ep}: matched {n_ok}/{n_need} coupled frames to bag color frames")
        if n_need and n_ok < a.min_match * n_need:
            raise RuntimeError(f"episode {ep}: too few frames matched; check --color_topic / bag_map")

        # nearest depth frame for every matched step
        step_depth_msg = np.full(T, -1, dtype=np.int64)
        for t in np.flatnonzero(np.isfinite(color_stamp)):
            j = int(np.argmin(np.abs(depth_stamps - color_stamp[t])))
            if abs(depth_stamps[j] - color_stamp[t]) <= a.max_dt:
                step_depth_msg[t] = j
        wanted = sorted(set(step_depth_msg[step_depth_msg >= 0].tolist()))
        pos = {j: n for n, j in enumerate(wanted)}

        # pass 2: read the wanted depth frames
        depth = None
        dconn = [cn for cn in reader.connections if cn.topic == a.depth_topic]
        j = -1
        for cn, _, raw in reader.messages(connections=dconn):
            j += 1
            if j not in pos:
                continue
            arr = _img_array(reader.deserialize(raw, cn.msgtype))
            if depth is None:
                depth = np.zeros((len(wanted),) + arr.shape, dtype=np.uint16)
            depth[pos[j]] = arr

    step_depth_idx = np.array([pos.get(int(j), -1) if j >= 0 else -1 for j in step_depth_msg], np.int32)
    T_base_cam = np.full((T, 4, 4), np.nan)
    for t in np.flatnonzero(step_depth_idx >= 0):
        T_base_cam[t] = tf.lookup(a.base_frame, a.camera_frame, color_stamp[t])

    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"episode_{ep}_rgbd.h5")
    with h5py.File(out, "w") as g:
        g.create_dataset("depth", data=depth if depth is not None else np.zeros((0, 1, 1), np.uint16),
                         compression="gzip", compression_opts=4, chunks=True)
        g["step_depth_idx"] = step_depth_idx
        g["T_base_cam"] = T_base_cam
        g["color_stamp"] = color_stamp
        g["K"] = K if K is not None else np.full((3, 3), np.nan)
        g["depth_scale"] = a.depth_scale
        g.attrs["base_frame"] = a.base_frame
        g.attrs["camera_frame"] = a.camera_frame
    print("saved", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", required=True)
    p.add_argument("--bag_map", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--episodes", type=int, nargs="*", default=None)
    p.add_argument("--camera", default="head")
    p.add_argument("--color_topic", default="/camera/color/image_raw")
    p.add_argument("--depth_topic", default="/camera/aligned_depth_to_color/image_raw")
    p.add_argument("--info_topic", default="/camera/color/camera_info")
    p.add_argument("--base_frame", required=True, help="frame in which /humanoid_ee_State is expressed")
    p.add_argument("--camera_frame", default="camera_color_optical_frame")
    p.add_argument("--depth_scale", type=float, default=0.001)
    p.add_argument("--max_dt", type=float, default=0.02, help="max color-depth stamp gap [s]")
    p.add_argument("--min_match", type=float, default=0.95)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--h_bar", type=float, default=0.8)
    p.add_argument("--min_switch_s", type=float, default=0.3)
    p.add_argument("--pinch", type=float, nargs=6, default=DEFAULT_PINCH)
    a = p.parse_args()
    with open(a.bag_map) as f:
        bag_map = {int(k): v for k, v in json.load(f).items()}
    eps = a.episodes if a.episodes else sorted(bag_map)
    for ep in eps:
        process_episode(ep, bag_map[ep], a)


if __name__ == "__main__":
    main()
