"""Action layout and the relative pose mapping P (Eq. rel_map / rel_inverse).

Absolute action a (n_a = 26):
    [p_L(0:3), q_L(3:7), p_R(7:10), q_R(10:14) | g_L(14:20), g_R(20:26)]
Relative action a~ = P(a):
    [dp(0:3),  dq(3:7),  p_R(7:10), q_R(10:14) | g_L(14:20), g_R(20:26)]
with dq = conj(q_R) * q_L and dp = R_R^T (p_L - p_R).

All quaternions are stored internally in wxyz order and canonicalized to a
nonnegative scalar part (Section S.VI of the supplementary material).
"""
import numpy as np

from . import quat as Q

N_A = 26
N_G = 12
N_ARM = 7 + N_G // 2          # 13
N_EE = 14
N_STATE = N_EE + N_G          # 26: end-effector poses and hand joint positions

PL, QL, PR, QR = slice(0, 3), slice(3, 7), slice(7, 10), slice(10, 14)
GL, GR = slice(14, 20), slice(20, 26)
POSE_L = slice(0, 7)

# index lists used to split an action into the two arms (no parameters)
LEFT_IDX = list(range(0, 7)) + list(range(14, 20))
RIGHT_IDX = list(range(7, 14)) + list(range(20, 26))
QUAT_SLICES = (QL, QR)


def ee_to_internal(arr, quat_order):
    """Convert ee-pose quaternions of an (..., 14) or (..., 26) array from the
    storage order to canonical wxyz."""
    out = np.array(arr, dtype=np.float64, copy=True)
    for s in QUAT_SLICES:
        out[..., s] = Q.np_canonicalize(Q.np_to_wxyz(out[..., s], quat_order))
    return out


def build_state(ee_state, hand_state, quat_order):
    """Proprioception of the policy, (..., 26): the two end-effector poses
    (canonical wxyz) followed by the left and right hand joint positions."""
    ee = np.asarray(ee_state, dtype=np.float64)
    hand = np.asarray(hand_state, dtype=np.float64)
    if ee.shape[-1] != N_EE or hand.shape[-1] != N_G:
        raise ValueError(f"expected {N_EE} end-effector and {N_G} hand values, "
                         f"got {ee.shape[-1]} and {hand.shape[-1]}")
    return np.concatenate([ee_to_internal(ee, quat_order), hand], axis=-1)


def internal_to_storage(arr, quat_order):
    out = np.array(arr, dtype=np.float64, copy=True)
    for s in QUAT_SLICES:
        out[..., s] = Q.np_from_wxyz(Q.np_normalize(out[..., s]), quat_order)
    return out


def abs_to_rel(a):
    """P: absolute -> relative action (numpy, internal wxyz)."""
    a = np.asarray(a, dtype=np.float64)
    out = a.copy()
    qr = Q.np_normalize(a[..., QR])
    ql = Q.np_normalize(a[..., QL])
    out[..., QL] = Q.np_canonicalize(Q.np_mul(Q.np_conj(qr), ql))
    out[..., PL] = Q.np_rotate(Q.np_conj(qr), a[..., PL] - a[..., PR])
    return out


def rel_to_abs(r):
    """P^{-1}: relative -> absolute action (numpy, internal wxyz)."""
    r = np.asarray(r, dtype=np.float64)
    out = r.copy()
    qr = Q.np_normalize(r[..., QR])
    dq = Q.np_normalize(r[..., QL])
    out[..., QL] = Q.np_canonicalize(Q.np_mul(qr, dq))
    out[..., PL] = Q.np_rotate(qr, r[..., PL]) + r[..., PR]
    return out
