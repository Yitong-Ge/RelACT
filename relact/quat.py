"""Quaternion utilities used by RelAct.

Internal convention: Hamilton quaternions in (w, x, y, z) order.
The storage order of the HDF5 files is converted once, in ``relact.actions``.

All torch functions are differentiable and operate on the last dimension.
"""
import numpy as np
import torch

EPS = 1e-8


# --------------------------------------------------------------------------
# numpy (data preprocessing)
# --------------------------------------------------------------------------
def np_to_wxyz(q, order):
    """Convert quaternions from storage order ('xyzw' or 'wxyz') to wxyz."""
    if order == "wxyz":
        return q.copy()
    if order == "xyzw":
        return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)
    raise ValueError(order)


def np_from_wxyz(q, order):
    if order == "wxyz":
        return q.copy()
    if order == "xyzw":
        return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)
    raise ValueError(order)


def np_normalize(q):
    return q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), EPS, None)


def np_canonicalize(q):
    """Nonnegative scalar part (Section S.VI)."""
    q = np_normalize(q)
    return np.where(q[..., :1] < 0, -q, q)


def np_conj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def np_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def np_rotate(q, v):
    """Rotate vectors v by unit quaternions q (wxyz)."""
    qv = np.concatenate([np.zeros_like(v[..., :1]), v], axis=-1)
    return np_mul(np_mul(q, qv), np_conj(q))[..., 1:]


# --------------------------------------------------------------------------
# torch (model)
# --------------------------------------------------------------------------
def normalize(q):
    return q / q.norm(dim=-1, keepdim=True).clamp_min(EPS)


def conj(q):
    return q * q.new_tensor([1.0, -1.0, -1.0, -1.0])


def mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def rotate(q, v):
    """Rotate vectors v (..., 3) by unit quaternions q (..., 4), wxyz."""
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def slerp(q0, q1, t):
    """Spherical linear interpolation along the shorter arc.

    q0, q1: (..., 4) unit quaternions; t: (..., 1) in [0, 1].
    Returns q0 at t = 0 and q1 (or -q1) at t = 1. Falls back to normalized
    linear interpolation when the two quaternions are nearly parallel, which
    keeps the gradient finite.
    """
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot.clamp(max=1.0 - 1e-6))
    sin_theta = torch.sin(theta)
    near = dot > 0.9995
    safe_sin = torch.where(near, torch.ones_like(sin_theta), sin_theta)
    w0 = torch.sin((1.0 - t) * theta) / safe_sin
    w1 = torch.sin(t * theta) / safe_sin
    out_slerp = w0 * q0 + w1 * q1
    out_lerp = (1.0 - t) * q0 + t * q1
    return normalize(torch.where(near, out_lerp, out_slerp))


def align_sequence(q):
    """Flip signs along dim -2 so that consecutive quaternions have a
    nonnegative inner product (used before finite differences, Sec. III-E).
    q: (..., H, 4). The flips are computed without gradient and applied as a
    sign multiplication, so the result stays differentiable in q.
    """
    with torch.no_grad():
        dots = (q[..., 1:, :] * q[..., :-1, :]).sum(-1)          # (..., H-1)
        flips = (dots < 0).to(q.dtype)
        # cumulative parity of flips
        parity = torch.cumsum(flips, dim=-1) % 2
        sign = torch.cat([torch.ones_like(parity[..., :1]), 1.0 - 2.0 * parity], dim=-1)
    return q * sign.unsqueeze(-1)
