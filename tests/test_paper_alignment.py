"""Proprioception, decoder output, point tracker, IK rate, and online coupling follow the paper."""
import os
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from labels import generate_labels
from labels.coupling import CouplingDebouncer, remove_short_runs
from relact.actions import build_state, internal_to_storage
from relact.dataset import RelActDataset, compute_stats
from relact.kuavo_ros import KuavoROSInterface
from relact.model import RelActPolicy
from test_relact import fake_batch, fake_stats, make_fake_dataset, rand_abs, tiny_cfg


def test_all_decoder_layers_receive_gradient():
    p = RelActPolicy(tiny_cfg(dec_layers=3), fake_stats())
    p.compute_loss(fake_batch())[0]["loss"].backward()
    for layer in p.transformer.decoder.layers:
        assert layer.linear1.weight.grad.abs().sum() > 0


def test_offline_tracker_receives_whole_interval(monkeypatch):
    calls = {}

    class Model:
        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, video, queries):
            calls["video"], calls["queries"] = video, queries
            t, n = video.shape[1], queries.shape[1]
            return queries[:, None, :, 1:].expand(1, t, n, 2), torch.ones(1, t, n, dtype=torch.bool)

    def load(repo, name):
        calls["name"] = name
        return Model()

    monkeypatch.setattr(torch.hub, "load", load)
    xy = np.array([[3.0, 4.0], [5.0, 6.0]])
    tracks, vis = generate_labels.CoTrackerOffline("cpu")(np.zeros((7, 8, 10, 3), np.uint8), xy)
    assert calls["name"] == "cotracker3_offline"
    assert calls["video"].shape == (1, 7, 3, 8, 10)
    assert torch.all(calls["queries"][..., 0] == 0)
    assert tracks.shape == (7, 2, 2) and np.allclose(tracks[-1], xy)
    assert vis.dtype == bool and vis.shape == (7, 2)


def test_ik_is_solved_at_every_step(monkeypatch):
    monkeypatch.setitem(sys.modules, "rospy", SimpleNamespace(logwarn_throttle=lambda *a: None))
    robot = KuavoROSInterface.__new__(KuavoROSInterface)
    robot.latest_q_arm = None
    answers = iter([[1.0], [2.0], None, [4.0]])
    sent = []
    robot.call_ik = lambda target: next(answers)
    robot.publish_arm_joints = sent.append
    robot.publish_hand = lambda cmd: None
    for _ in range(4):
        robot.step(np.zeros(26))
    assert sent == [[1.0], [2.0], [2.0], [4.0]]          # a failed IK repeats the last target


def test_online_coupling_ignores_short_switches():
    raw = np.array([0] * 30 + [1] * 5 + [0] * 20 + [1] * 60 + [0] * 3 + [1] * 40 + [0] * 40)
    d = CouplingDebouncer(dt=0.02, min_switch_s=0.3)
    online = np.array([d.update(x) for x in raw])
    offline = remove_short_runs(raw, 15)
    assert np.flatnonzero(np.diff(offline)).tolist() == [54, 157]
    assert np.flatnonzero(np.diff(online)).tolist() == [54 + 14, 157 + 14]
    d = CouplingDebouncer(min_switch_s=0.0)
    assert np.array_equal([d.update(x) for x in raw], raw)


def test_state_holds_poses_and_hand_joints(tmp_path):
    a = rand_abs(4)
    s = build_state(internal_to_storage(a, "xyzw")[:, :14], a[:, 14:], "xyzw")
    assert np.allclose(s, a)
    with pytest.raises(ValueError):
        build_state(a[:, :14], a[:, 14:20], "wxyz")
    d, l = make_fake_dataset(str(tmp_path))
    st = compute_stats(d, [0, 1, 2], "xyzw", l, "adaptive")
    item = RelActDataset(d, [0], st, 10, ("head",), l, "xyzw")[0]
    with h5py.File(os.path.join(d, "episode_0.hdf5"), "r") as f:
        hand = f["/observations/hand_state"][:]
    got = item["qpos"].numpy() * st["qpos_std"] + st["qpos_mean"]
    assert got.shape == (26,)
    # the synthetic hands are closed exactly on the coupled steps
    assert np.allclose(got[14:], hand[15] if item["c_now"] > 0.5 else hand[0], atol=1e-3)


def test_hand_joints_change_the_prediction():
    torch.manual_seed(0)
    p = RelActPolicy(tiny_cfg(), fake_stats()).eval()
    assert p.input_proj_robot_state.weight.shape[1] == 26
    b = fake_batch()
    moved = b["qpos"].clone()
    moved[:, 14:] += 1.0
    y0, _ = p.act(b["qpos"], b["image"], b["c_now"])
    y1, _ = p.act(moved, b["image"], b["c_now"])
    assert not torch.allclose(y0, y1)
