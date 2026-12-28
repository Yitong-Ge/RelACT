"""Deformation descriptor of Section III-B (Definition 2).

Identical to the implementation used in the controlled validation
(validation/controlled/descriptor.py). Inputs are the tracked object points at
the reference step tau_0 and at the current step, a weight per point, and the
two end-effector positions, all in the robot base frame (metres).
"""
import numpy as np

G_UP = np.array([0.0, 0.0, 1.0])


def weighted_kabsch(x_ref, x, w):
    """argmin_{R,t} sum_j w_j ||x_j - (R x_ref_j + t)||^2  (Eq. kabsch)."""
    sw = w.sum()
    c_ref = (w[:, None] * x_ref).sum(0) / sw
    c = (w[:, None] * x).sum(0) / sw
    h = (w[:, None] * (x_ref - c_ref)).T @ (x - c)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, c - r @ c_ref


def grasp_frame(p_l, p_r, g_up=G_UP):
    """Q = [e1, e2, e3] of Eq. (grasp_frame)."""
    e1 = (p_l - p_r) / np.linalg.norm(p_l - p_r)
    e3 = g_up - (g_up @ e1) * e1
    e3 /= np.linalg.norm(e3)
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3], axis=1)


def _wls(a, b, w):
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(a * sw[:, None], b * sw, rcond=None)
    return coef


def deformation_descriptor(x_ref, x, w, p_l, p_r, rigid="kabsch", g_up=G_UP):
    """Return dict with alpha, beta, theta, kappa, e_tot (Definition 2).

    rigid: "kabsch" (as in the paper) or "translation" (ablation: centroid
    alignment only, no rotation removal).
    """
    keep = w > 0
    x_ref, x, w = x_ref[keep], x[keep], w[keep]
    if rigid == "kabsch":
        r_opt, t_opt = weighted_kabsch(x_ref, x, w)
    else:
        sw = w.sum()
        r_opt = np.eye(3)
        t_opt = (w[:, None] * x).sum(0) / sw - (w[:, None] * x_ref).sum(0) / sw
    x_al = x_ref @ r_opt.T + t_opt                     # aligned reference
    res = x - x_al                                      # Eq. (residual)
    e_tot = np.sqrt((w * (res ** 2).sum(1)).sum() / w.sum())   # Eq. (etot)

    q = grasp_frame(p_l, p_r, g_up)
    o = 0.5 * (p_l + p_r)
    rt = res @ q                                        # residuals in grasp frame
    uv = (x_al - o) @ q[:, :2]
    uv -= (w[:, None] * uv).sum(0) / w.sum()            # weighted centering
    u, v = uv[:, 0], uv[:, 1]

    a_in = np.stack([u, v], axis=1)                     # Eq. (inplane), no offset
    g_row1 = _wls(a_in, rt[:, 0], w)
    g_row2 = _wls(a_in, rt[:, 1], w)
    alpha = g_row1[0]
    beta = 0.5 * (g_row1[1] + g_row2[0])
    g_sym = np.array([[alpha, beta], [beta, g_row2[1]]])
    sv = np.linalg.svd(np.eye(2) + g_sym, compute_uv=False)
    ovalization = 1.0 - sv[1] / sv[0]          # anisotropy of the in-plane stretch

    a_out = np.stack([np.ones_like(u), u, v, 0.5 * u ** 2, u * v], axis=1)  # Eq. (outplane)
    c_out = _wls(a_out, rt[:, 2], w)
    kappa, theta = c_out[3], c_out[4]
    return dict(alpha=alpha, beta=beta, theta=theta, kappa=kappa, e_tot=e_tot,
                g22=g_row2[1], ovalization=ovalization)


def ring_moment_descriptor(x_ref, x, w, p_l, p_r, g_up=G_UP):
    """BASELINE for the hat brim (not used by RelAct): second-moment ellipse.

    Kept only to compare against the displacement-field fit, which is used for
    all objects including the hat brim.

    The ellipse is the weighted second-moment ellipse of the brim points in
    the best-fitting plane of the current points. Using the same weights at
    tau_0 and tau makes it exactly equivariant to an in-plane affine
    deformation, irrespective of which points are visible.
    Returns alpha_h (relative change of the extent along e1) and the change
    of the ovalization 1 - b/a.
    """
    keep = w > 0
    x_ref, x, w = x_ref[keep], x[keep], w[keep]
    r_opt, t_opt = weighted_kabsch(x_ref, x, w)
    x_al = x_ref @ r_opt.T + t_opt

    sw = w.sum()
    c = (w[:, None] * x).sum(0) / sw
    cov = ((w[:, None] * (x - c)).T @ (x - c)) / sw
    _, evec = np.linalg.eigh(cov)
    n = evec[:, 0]                                      # plane normal
    e1 = (p_l - p_r) / np.linalg.norm(p_l - p_r)
    d1 = e1 - (e1 @ n) * n
    d1 /= np.linalg.norm(d1)
    d2 = np.cross(n, d1)
    basis = np.stack([d1, d2], axis=1)

    def moments(pts):
        cc = (w[:, None] * pts).sum(0) / sw
        y = (pts - cc) @ basis
        return (w[:, None] * y).T @ y / sw

    s_ref, s_cur = moments(x_al), moments(x)
    alpha_h = np.sqrt(s_cur[0, 0] / s_ref[0, 0]) - 1.0

    def oval(s):
        lam = np.linalg.eigvalsh(s)
        return 1.0 - np.sqrt(lam[0] / lam[1])

    return dict(alpha_h=alpha_h, d_oval=oval(s_cur) - oval(s_ref))
