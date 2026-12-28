"""CPU tests for the RelAct implementation.  Run:  python3 -m pytest -q tests
They check the equations of Section III against independent computations."""
import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from relact import quat as Q
from relact.actions import abs_to_rel, rel_to_abs, ee_to_internal, internal_to_storage, PL, QL, PR, QR
from relact.model import RelActConfig, RelActPolicy, BimanualActionFusion
from relact.dataset import compute_stats, RelActDataset, stats_for_policy
from labels.coupling import remove_short_runs, coupling_indicator, coupling_intervals, closure_from_hand_state
from labels.generate_labels import sample_grid_points, lift, descriptor_sequence, unique_frame_index, project

rng = np.random.default_rng(0)


def rand_quat(n):
    q = rng.normal(size=(n, 4))
    return Q.np_canonicalize(q)


def rand_abs(n):
    a = np.zeros((n, 26))
    a[:, PL] = rng.normal(size=(n, 3)) * 0.2 + [0.4, 0.15, 0.9]
    a[:, PR] = rng.normal(size=(n, 3)) * 0.2 + [0.4, -0.15, 0.9]
    a[:, QL], a[:, QR] = rand_quat(n), rand_quat(n)
    a[:, 14:] = rng.uniform(0, 100, size=(n, 12))
    return a


# ---------------------------------------------------------------- quaternions
def test_quat_torch_matches_numpy():
    a, b = rand_quat(50), rand_quat(50)
    v = rng.normal(size=(50, 3))
    assert np.allclose(Q.mul(torch.tensor(a), torch.tensor(b)).numpy(), Q.np_mul(a, b))
    assert np.allclose(Q.rotate(torch.tensor(a), torch.tensor(v)).numpy(), Q.np_rotate(a, v))


def test_slerp_limits_and_shorter_arc():
    a, b = torch.tensor(rand_quat(20)), torch.tensor(rand_quat(20))
    assert torch.allclose(Q.slerp(a, b, torch.zeros(20, 1)), a, atol=1e-6)
    end = Q.slerp(a, b, torch.ones(20, 1))
    assert torch.allclose(end.abs(), b.abs(), atol=1e-6)            # b or -b
    mid = Q.slerp(a, b, torch.full((20, 1), 0.5))
    ang = lambda x, y: 2 * torch.acos((x * y).sum(-1).abs().clamp(max=1))
    assert torch.allclose(ang(a, mid), ang(mid, b), atol=1e-5)       # midpoint
    assert torch.all(ang(a, b) <= np.pi + 1e-6)


def test_storage_order_roundtrip():
    a = rand_abs(10)
    s = internal_to_storage(a, "xyzw")
    assert np.allclose(np.abs(ee_to_internal(s, "xyzw")), np.abs(a))


# ---------------------------------------------------------------- RPR mapping
def test_rel_map_definition_and_inverse():
    a = rand_abs(100)
    r = abs_to_rel(a)
    # dq = conj(q_R) q_L,  dp = R_R^T (p_L - p_R)
    dq = Q.np_canonicalize(Q.np_mul(Q.np_conj(a[:, QR]), a[:, QL]))
    assert np.allclose(r[:, QL], dq)
    assert np.allclose(r[:, PL], Q.np_rotate(Q.np_conj(a[:, QR]), a[:, PL] - a[:, PR]))
    back = rel_to_abs(r)
    assert np.allclose(back[:, PL], a[:, PL])
    assert np.allclose(np.abs((back[:, QL] * a[:, QL]).sum(-1)), 1.0)   # same rotation
    # Proposition S1: inter-hand distance = |dp|
    assert np.allclose(np.linalg.norm(a[:, PL] - a[:, PR], axis=1), np.linalg.norm(r[:, PL], axis=1))


# ---------------------------------------------------------------- model
def tiny_cfg(**kw):
    base = dict(hidden_dim=32, dim_feedforward=64, enc_layers=1, dec_layers=1, nheads=4,
                chunk_size=10, pretrained_backbone=False, lr=1e-4, lr_backbone=1e-4)
    base.update(kw)
    return RelActConfig(**base)


def fake_stats(rpr="adaptive"):
    a = rand_abs(500)
    r = abs_to_rel(a)
    act = a if rpr == "none" else r
    s = dict(qpos_mean=a.mean(0), qpos_std=a.std(0) + 1e-2,
             act_mean=act.mean(0), act_std=act.std(0) + 1e-2,
             abs_mean=a.mean(0), abs_std=a.std(0) + 1e-2,
             absL_mean=a[:, :7].mean(0), absL_std=a[:, :7].std(0) + 1e-2,
             eta_scale=np.ones(5))
    return {k: np.asarray(v, np.float32) for k, v in s.items()}


def fake_batch(B=3, H=10, img=(48, 64)):
    return dict(image=torch.rand(B, 1, 3, *img), qpos=torch.randn(B, 26),
                target=torch.randn(B, H, 26), target_absL=torch.randn(B, H, 7),
                eta=torch.randn(B, H, 5), c=torch.randint(0, 2, (B, H)).float(),
                chi=torch.ones(B, H), c_now=torch.tensor([0.0, 1.0, 1.0][:B]),
                is_pad=torch.zeros(B, H, dtype=torch.bool))


MODES = [("none", "none", False), ("always", "none", False), ("always", "fixed", False),
         ("adaptive", "none", True), ("adaptive", "fixed", True), ("adaptive", "coupling", True),
         ("adaptive", "deform", True), ("always", "deform", True)]


@pytest.mark.parametrize("rpr,baf,aux", MODES)
def test_forward_backward_all_modes(rpr, baf, aux):
    torch.manual_seed(0)
    p = RelActPolicy(tiny_cfg(rpr=rpr, baf=baf, use_aux=aux), fake_stats(rpr))
    b = fake_batch()
    b["is_pad"][0, 7:] = True
    losses, out = p.compute_loss(b)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert out["Y"].shape == (3, 10, 26)
    p.eval()
    Y, _ = p.act(b["qpos"], b["image"], b["c_now"])
    assert torch.isfinite(Y).all()
    assert torch.allclose(Y[..., QL].norm(dim=-1), torch.ones(3, 10), atol=1e-5)


def test_current_step_uses_measured_coupling():
    p = RelActPolicy(tiny_cfg(), fake_stats())
    b = fake_batch()
    out = p.forward_chunk(b["qpos"], b["image"], b["c_now"], b["target"], b["is_pad"])
    assert torch.equal(out["c_used"][:, 0], b["c_now"])
    assert torch.allclose(out["c_used"][:, 1:], out["c_hat"][:, 1:])


def test_blend_limits():
    """c = 1 -> always-relative reconstruction; c = 0 -> absolute branch."""
    p = RelActPolicy(tiny_cfg(baf="none"), fake_stats())
    fused = torch.randn(2, 10, 26)
    absL = torch.randn(2, 10, 7)
    y1 = p._reconstruct(fused, absL, torch.ones(2, 10))
    y0 = p._reconstruct(fused, absL, torch.zeros(2, 10))
    r = fused * p.act_std + p.act_mean
    qr = Q.normalize(r[..., QR])
    assert torch.allclose(y1[..., PL], Q.rotate(qr, r[..., PL]) + r[..., PR], atol=1e-5)
    a = absL * p.absL_std + p.absL_mean
    assert torch.allclose(y0[..., PL], a[..., 0:3], atol=1e-5)
    assert torch.allclose((y0[..., QL] * Q.normalize(a[..., 3:7])).sum(-1).abs(), torch.ones(2, 10), atol=1e-5)
    # right arm and hands are untouched by the blend
    assert torch.allclose(y1[..., 7:10], y0[..., 7:10]) and torch.allclose(y1[..., 14:], y0[..., 14:])


def test_dataset_target_roundtrip_through_reconstruction():
    """Feeding the standardized relative target through the reconstruction
    with c = 1 recovers the absolute demonstration (P^-1 o P = id)."""
    st = fake_stats()
    p = RelActPolicy(tiny_cfg(baf="none"), st)
    a = rand_abs(10)
    r_n = (abs_to_rel(a) - st["act_mean"]) / st["act_std"]
    y = p._reconstruct(torch.tensor(r_n, dtype=torch.float32)[None], torch.randn(1, 10, 7), torch.ones(1, 10))[0].double().numpy()
    assert np.allclose(y[:, PL], a[:, PL], atol=1e-4)
    assert np.allclose(np.abs((y[:, QL] * a[:, QL]).sum(-1)), 1.0, atol=1e-5)


def test_gate_initialization_and_coupling_factor():
    baf = BimanualActionFusion(10, "deform")
    c = torch.rand(2, 10)
    g = baf.gate(c, torch.rand(2, 10, 5))
    assert torch.allclose(g.squeeze(-1), 0.5 * c)                    # Remark S3
    fixed = BimanualActionFusion(10, "fixed").gate()
    assert torch.allclose(fixed, torch.full((1, 10, 1), 0.5))
    # c = 0 disables the residual
    a = torch.randn(2, 10, 26)
    out, _ = baf(a, torch.zeros(2, 10), torch.rand(2, 10, 5))
    assert torch.allclose(out, a)


def test_baf_changes_only_left_arm():
    baf = BimanualActionFusion(10, "fixed")
    a = torch.randn(2, 10, 26)
    out, _ = baf(a)
    right = list(range(7, 14)) + list(range(20, 26))
    assert torch.allclose(out[..., right], a[..., right])


def test_stop_gradient_on_auxiliary_outputs():
    """Action losses must not reach the auxiliary head (Sec. III-F)."""
    p = RelActPolicy(tiny_cfg(lambda_aux=0.0, lambda_smooth=1.0), fake_stats())
    with torch.no_grad():                          # make the gate depend on eta
        p.baf.w_g.fill_(0.5)
    losses, _ = p.compute_loss(fake_batch())
    losses["loss"].backward()
    assert p.aux_head.weight.grad is None or torch.count_nonzero(p.aux_head.weight.grad) == 0
    assert torch.count_nonzero(p.baf.w_g.grad) > 0                 # gate weights do learn
    assert torch.count_nonzero(p.abs_left_head.weight.grad) > 0


def test_aux_loss_trains_aux_head():
    p = RelActPolicy(tiny_cfg(), fake_stats())
    losses, _ = p.compute_loss(fake_batch())
    losses["aux"].backward()
    assert torch.count_nonzero(p.aux_head.weight.grad) > 0


def test_smoothness_loss_properties():
    p = RelActPolicy(tiny_cfg(), fake_stats())
    t = torch.linspace(0, 1, 10)[None, :, None]
    y = torch.randn(1, 1, 26) + t * torch.randn(1, 1, 26)           # linear in time
    y[..., QL] = Q.normalize(torch.tensor([1.0, 0, 0, 0])).expand(1, 10, 4)
    y[..., QR] = y[..., QL]
    pad = torch.zeros(1, 10, dtype=torch.bool)
    assert p._smooth_loss(y, pad) < 1e-10
    # a sign flip of a quaternion in the chunk is not penalized
    y2 = y.clone()
    y2[:, 5, 3:7] *= -1
    assert torch.allclose(p._smooth_loss(y2, pad), p._smooth_loss(y, pad), atol=1e-8)
    # padded steps are excluded
    y3 = y.clone()
    y3[:, 8:] += 5.0
    pad3 = pad.clone(); pad3[:, 8:] = True
    assert p._smooth_loss(y3, pad3) < 1e-10


def test_added_parameter_budget_paper_size():
    """Section III-D/III-F: BAF < 2e3 and all additions < 1e4 parameters at d_m = 512."""
    baf = BimanualActionFusion(50, "deform")
    n_baf = sum(x.numel() for x in baf.parameters())
    n_heads = (512 * 7 + 7) + (512 * 6 + 6)
    assert n_baf < 2000 and n_baf + n_heads < 10000, (n_baf, n_heads)


# ---------------------------------------------------------------- dataset
def make_fake_dataset(tmp, n_ep=3, T=40, img=(48, 64)):
    d = os.path.join(tmp, "hdf5"); l = os.path.join(tmp, "labels")
    os.makedirs(d); os.makedirs(l)
    for i in range(n_ep):
        a = rand_abs(T)
        a[:, QL] = a[0, QL]; a[:, QR] = a[0, QR]
        s = internal_to_storage(a, "xyzw")
        with h5py.File(os.path.join(d, f"episode_{i}.hdf5"), "w") as f:
            f["/action"] = s
            f["/observations/ee_state"] = s[:, :14]
            f["/observations/images/head"] = rng.integers(0, 255, (T, *img, 3), dtype=np.uint8)
            hs = np.zeros((T, 12)); hs[10:30] = [100, 15, 65, 95, 95, 95] * 2
            f["/observations/hand_state"] = hs
        c = np.zeros(T); c[10:30] = 1
        eta = np.zeros((T, 5)); eta[10:30] = rng.normal(size=(20, 5))
        np.savez(os.path.join(l, f"episode_{i}_labels.npz"), eta=eta, c=c, chi=np.ones(T))
    return d, l


def test_dataset_items(tmp_path):
    d, l = make_fake_dataset(str(tmp_path))
    st = compute_stats(d, [0, 1, 2], "xyzw", l, "adaptive")
    ds = RelActDataset(d, [0, 1, 2], st, 10, ("head",), l, "xyzw")
    it = ds[0]
    assert it["target"].shape == (10, 26) and it["eta"].shape == (10, 5)
    assert it["image"].shape == (1, 3, 48, 64)
    assert st["eta_scale"].shape == (5,)


def test_train_script_runs(tmp_path):
    d, l = make_fake_dataset(str(tmp_path))
    ck = os.path.join(str(tmp_path), "ck")
    cmd = [sys.executable, os.path.join(ROOT, "train_relact.py"), "--ckpt_dir", ck,
           "--dataset_dir", d, "--label_dir", l, "--num_episodes", "3", "--num_epochs", "2",
           "--hidden_dim", "32", "--dim_feedforward", "64", "--enc_layers", "1", "--dec_layers", "1",
           "--nheads", "4", "--chunk_size", "10", "--batch_size", "2", "--workers", "0",
           "--no_pretrained", "--save_every", "0"]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert os.path.exists(os.path.join(ck, "policy_last.ckpt"))
    # reload exactly as the deployment script does
    sys.path.insert(0, ROOT)
    from deploy_relact import load_policy, preprocess
    pol, st = load_policy(ck, device="cpu")
    with h5py.File(os.path.join(d, "episode_0.hdf5"), "r") as f:
        q, h, im = (f["/observations/ee_state"][5], f["/observations/hand_state"][5],
                    f["/observations/images/head"][5])
    qn, img = preprocess(q, h, im, st, "cpu")
    assert qn.shape == (1, 26)
    Y, _ = pol.act(qn, img, torch.tensor([1.0]))
    assert Y.shape == (1, 10, 26)
    out = os.path.join(str(tmp_path), "gate")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "visualize_gate.py"), "--ckpt_dir", ck,
                        "--dataset_dir", d, "--label_dir", l, "--episodes", "0", "--out", out],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.load(open(os.path.join(out, "summary.json")))["0"]
    assert "eta_rmse" in s and len(s["w_g"]) == 5


# ---------------------------------------------------------------- labels
def test_coupling_and_short_runs():
    c = np.array([0] * 20 + [1] * 5 + [0] * 3 + [1] * 30 + [0] * 20)
    out = remove_short_runs(c, 15)
    assert coupling_intervals(out) == [(28, 58)] or coupling_intervals(out) == [(20, 58)]
    hs = np.zeros((10, 12)); hs[:, :6] = [100, 15, 65, 95, 95, 95]
    hl, hr = closure_from_hand_state(hs)
    assert np.allclose(hl, 1) and np.allclose(hr, 0)


def test_grid_sampling_respects_mask_and_hands():
    m = np.zeros((100, 150), bool); m[20:80, 30:130] = True
    pts = sample_grid_points(m, 300, hand_px=[np.array([30, 50])], r_h=20)
    assert 200 < len(pts) <= 300
    assert np.all(np.linalg.norm(pts - [30, 50], axis=1) > 20)
    ij = np.round(pts).astype(int)
    assert m[ij[:, 1], ij[:, 0]].all()


def test_lift_and_descriptor_recover_bending():
    """Synthetic towel with known curvature seen by a pinhole camera."""
    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.0]])
    T_base_cam = np.eye(4)
    T_base_cam[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])   # looking down
    T_base_cam[:3, 3] = [0, 0, 1.0]
    u, v = np.meshgrid(np.linspace(-0.15, 0.15, 15), np.linspace(-0.08, 0.08, 9))
    u, v = u.ravel(), v.ravel()
    kappa = 3.0
    P0 = np.stack([u, v, np.zeros_like(u)], 1)
    P1 = np.stack([u, v, 0.5 * kappa * u ** 2], 1)
    p_l, p_r = np.array([[0.2, 0, 0.0]] * 2), np.array([[-0.2, 0, 0.0]] * 2)
    tracks, depth = [], []
    for P in (P0, P1):
        uvp, z = project(P, T_base_cam, K)
        tracks.append(uvp)
        D = np.zeros((480, 640), np.uint16)
        ij = np.round(uvp).astype(int)
        D[ij[:, 1], ij[:, 0]] = np.round(z * 1000)
        depth.append(D)
    X, w = lift(np.array(tracks), np.ones((2, len(u)), bool), depth, K,
                np.stack([T_base_cam] * 2), 0.001)
    eta, chi = descriptor_sequence(X, w, p_l, p_r)
    assert chi.all()
    assert abs(eta[1, 3] - kappa) < 0.15 * kappa, eta[1]
    assert np.allclose(eta[0], 0, atol=1e-6)


def test_unique_frames():
    keep, s2u = unique_frame_index(["a", "a", "b", "b", "b", "c"])
    assert keep.tolist() == [0, 2, 5] and s2u.tolist() == [0, 0, 1, 1, 1, 2]


def test_tf_buffer_composition():
    from labels.extract_rgbd import TFBuffer
    from types import SimpleNamespace as NS

    def tfmsg(p, c, t, xyz, q):
        return NS(header=NS(frame_id=p, stamp=NS(sec=int(t), nanosec=int((t % 1) * 1e9))), child_frame_id=c,
                  transform=NS(translation=NS(x=xyz[0], y=xyz[1], z=xyz[2]),
                               rotation=NS(x=q[0], y=q[1], z=q[2], w=q[3])))
    b = TFBuffer()
    s = np.sqrt(0.5)
    b.add(tfmsg("base", "torso", 0, [0, 0, 1], [0, 0, s, s]), static=True)        # 90 deg about z
    b.add(tfmsg("torso", "cam", 1.0, [1, 0, 0], [0, 0, 0, 1]), static=False)
    b.finalize()
    T = b.lookup("base", "cam", 1.0)
    assert np.allclose(T[:3, 3], [0, 1, 1])
    Tinv = b.lookup("cam", "base", 1.0)
    assert np.allclose(T @ Tinv, np.eye(4))


def test_coupling_only_labels_train_coupling_gate(tmp_path):
    """chi = 0, chi_c = 1: the eta term is off, the coupling term is on."""
    p = RelActPolicy(tiny_cfg(baf="coupling"), fake_stats())
    b = fake_batch()
    b["chi"] = torch.zeros(3, 10)
    b["chi_c"] = torch.ones(3, 10)
    losses, _ = p.compute_loss(b)
    assert float(losses["aux_eta"]) == 0.0 and float(losses["aux_c"]) > 0
    losses["loss"].backward()
    g = p.aux_head.weight.grad
    assert torch.count_nonzero(g[:5]) == 0 and torch.count_nonzero(g[5]) > 0


def test_deform_gate_refuses_labels_without_eta(tmp_path):
    d, l = make_fake_dataset(str(tmp_path))
    for f in os.listdir(l):
        z = dict(np.load(os.path.join(l, f)))
        z["chi"] = np.zeros_like(z["chi"]); z["chi_c"] = np.ones_like(z["c"])
        np.savez(os.path.join(l, f), **z)
    base = [sys.executable, os.path.join(ROOT, "train_relact.py"), "--dataset_dir", d, "--label_dir", l,
            "--num_episodes", "3", "--num_epochs", "1", "--hidden_dim", "32", "--dim_feedforward", "64",
            "--enc_layers", "1", "--dec_layers", "1", "--nheads", "4", "--chunk_size", "10",
            "--batch_size", "2", "--workers", "0", "--no_pretrained", "--save_every", "0"]
    r = subprocess.run(base + ["--ckpt_dir", os.path.join(str(tmp_path), "a"), "--baf", "deform"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0 and "deformation labels" in (r.stderr + r.stdout)
    r = subprocess.run(base + ["--ckpt_dir", os.path.join(str(tmp_path), "b"), "--baf", "coupling"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
