#!/usr/bin/env python3
"""RelAct deployment on the Kuavo 4Pro (Section III-F).

Every h control steps the policy is queried with z = 0 and the executable chunk
Y is executed open-loop for the next h steps (h = 15 by default). With
--temporal_agg the policy is queried at every step and the overlapping chunks
are averaged with exponentially decaying weights, as in ACT. The paper
evaluates RelAct with temporal ensembling, i.e. with --temporal_agg.

    python3 deploy_relact.py --ckpt_dir ckpts/hat_relact --dry_run
    python3 deploy_relact.py --ckpt_dir ckpts/hat_relact --log rollout_03.npz

The current coupling state c(tau) is measured from the hand joint readings
(both normalized closures above h_bar) and debounced causally: a switch counts
only after it has lasted min_switch_s, so it is seen up to min_switch_s late. The
logged ``coupling`` applies the non-causal rule of the offline labels to the whole
rollout instead, and ``coupling_raw`` keeps the unfiltered indicator.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from relact.actions import build_state, internal_to_storage, N_STATE, QL, QR
from relact.dataset import load_stats, stats_for_policy
from relact.model import RelActConfig, RelActPolicy
from labels.coupling import closure_from_hand_state, remove_short_runs, CouplingDebouncer, DEFAULT_PINCH


def load_policy(ckpt_dir, ckpt_name="policy_last.ckpt", device="cuda"):
    with open(os.path.join(ckpt_dir, "run_config.json")) as f:
        meta = json.load(f)
    cd = meta["config"]
    cd["camera_names"] = tuple(cd["camera_names"])
    cd["pretrained_backbone"] = False          # weights come from the checkpoint
    cfg = RelActConfig(**cd)
    if cfg.state_dim != N_STATE:
        raise ValueError(f"checkpoint uses state_dim={cfg.state_dim}, but this code expects {N_STATE} "
                         "(end-effector poses and hand joints); retrain the policy")
    stats = load_stats(os.path.join(ckpt_dir, "stats.json"))
    policy = RelActPolicy(cfg, stats_for_policy(stats))
    sd = torch.load(os.path.join(ckpt_dir, ckpt_name), map_location="cpu")
    policy.load_state_dict(sd)
    policy.to(device).eval()
    return policy, stats


def preprocess(ee_storage, hand_state, image_rgb, stats, device):
    q = build_state(ee_storage, hand_state, stats["quat_order"])
    qn = (q - stats["qpos_mean"]) / stats["qpos_std"]
    qn = torch.from_numpy(qn).float().unsqueeze(0).to(device)
    img = torch.from_numpy(image_rgb).float().div(255.0).permute(2, 0, 1)
    img = img.unsqueeze(0).unsqueeze(0).to(device)       # (1, cams=1, 3, H, W)
    return qn, img


def average_actions(actions, weights):
    """Weighted average of executable actions with sign-aligned quaternions."""
    actions = np.array(actions, dtype=np.float64)
    for s in (QL, QR):
        ref = actions[0, s]
        flip = (actions[:, s] @ ref) < 0
        actions[flip, s] *= -1
    w = np.asarray(weights)[:, None] / np.sum(weights)
    out = (actions * w).sum(0)
    for s in (QL, QR):
        out[s] /= np.linalg.norm(out[s])
    return out


class HandStateListener:
    """Subscribes to the dexterous-hand joint feedback (12 values, left 6 + right 6).
    The message type of /dexhand/state is assumed to be sensor_msgs/JointState;
    adapt ``_cb`` if your driver publishes another type."""

    def __init__(self, topic):
        import rospy
        from sensor_msgs.msg import JointState
        self.state = None
        rospy.Subscriber(topic, JointState, self._cb)

    def _cb(self, msg):
        self.state = np.asarray(msg.position, dtype=np.float64)

    def get(self):
        """Wait for and return a copy of the latest hand joint positions."""
        import rospy
        while self.state is None:
            if rospy.is_shutdown():
                raise KeyboardInterrupt
            rospy.logwarn_throttle(2.0, "waiting for hand joint feedback")
            rospy.sleep(0.001)
        return self.state.copy()


def main(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy, stats = load_policy(a.ckpt_dir, a.ckpt_name, device)
    H = policy.H
    order = stats["quat_order"]
    pinch = np.asarray(a.pinch, dtype=np.float64)

    from relact.kuavo_ros import KuavoROSInterface, clip_action
    import rospy
    robot = KuavoROSInterface()
    hands = HandStateListener(a.hand_state_topic)

    log = dict(t=[], c_now=[], c_used=[], gate=[], eta_hat=[], action=[], ee_state=[], hand_state=[],
               coupling_raw=[])
    chunks = {}                 # start step -> executable chunk (H, 26), storage order
    active, j = None, 0
    step = 0
    period = 1.0 / a.freq
    debounce = CouplingDebouncer(period, a.min_switch_s)
    print("control loop started (Ctrl+C to stop)")
    try:
        while not rospy.is_shutdown():
            t_loop = time.time()
            qpos, image = robot.get_obs()
            hs = hands.get()                    # policy input and measured coupling
            hl, hr = closure_from_hand_state(hs[None], pinch)
            c_raw = float((hl[0] > a.h_bar) and (hr[0] > a.h_bar))
            c_now = debounce.update(c_raw)
            log["ee_state"].append(qpos.copy())
            log["hand_state"].append(hs)
            log["coupling_raw"].append(c_raw)

            query = a.temporal_agg or active is None or j >= a.h
            if query:
                qn, img = preprocess(qpos, hs, image, stats, device)
                Y, out = policy.act(qn, img, torch.tensor([c_now], device=device))
                Y = internal_to_storage(Y[0].cpu().numpy(), order)
                if a.temporal_agg:
                    chunks[step] = Y
                    chunks = {s: c for s, c in chunks.items() if step - s < H}
                else:
                    active, j = Y, 0
                log["t"].append(step)
                log["c_now"].append(c_now)
                for k in ("c_used", "gate", "eta_hat"):
                    v = out.get(k)
                    log[k].append(None if v is None else v[0].cpu().numpy())

            if a.temporal_agg:
                starts = sorted(chunks)                          # oldest first
                acts = [chunks[s][step - s] for s in starts]
                w = np.exp(-a.te_k * np.arange(len(acts)))       # ACT weighting
                action = average_actions(acts, w)
            else:
                action = active[j]
                j += 1

            action = clip_action(action)
            log["action"].append(action)
            if a.dry_run:
                if step % 50 == 0:
                    print(f"[dry_run] step {step}  c_now {c_now:.0f}  left_pos {action[0:3]}")
            else:
                robot.step(action)
            step += 1
            time.sleep(max(0.0, period - (time.time() - t_loop)))
    except KeyboardInterrupt:
        pass
    finally:
        if a.log:
            payload = {k: np.array(v, dtype=object) for k, v in log.items()}
            payload["ee_state"] = np.asarray(log["ee_state"], dtype=np.float64)
            payload["hand_state"] = np.asarray(log["hand_state"], dtype=np.float64)
            raw = np.asarray(log["coupling_raw"], dtype=np.float64)
            payload["coupling_raw"] = raw
            payload["coupling"] = remove_short_runs(raw, debounce.min_len).astype(np.float64)
            np.savez(a.log, **payload)
            print("saved", a.log)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--ckpt_name", default="policy_last.ckpt")
    p.add_argument("--h", type=int, default=15, help="replanning interval in control steps")
    p.add_argument("--temporal_agg", action="store_true")
    p.add_argument("--te_k", type=float, default=0.01)
    p.add_argument("--freq", type=float, default=50.0)
    p.add_argument("--h_bar", type=float, default=0.8, help="closure threshold")
    p.add_argument("--min_switch_s", type=float, default=0.3,
                   help="shortest accepted coupling switch in seconds (0 disables the debouncing)")
    p.add_argument("--pinch", type=float, nargs=6, default=DEFAULT_PINCH)
    p.add_argument("--hand_state_topic", default="/dexhand/state")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--log", default=None,
                   help="save per-step ee_state/coupling/action and query diagnostics to this .npz")
    main(p.parse_args())
