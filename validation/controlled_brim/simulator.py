"""Synthetic RGB-D observations of a grasped deformable object with known
deformation, for validating the deformation descriptor.

Geometry: robot base frame with x forward, y left, z up. A head-mounted RGB-D
camera (D435i-like intrinsics) looks down at the workspace. The object is held
by two hands at the ends of its grasp axis, which is aligned with world y
(left hand at +y). Between the reference step tau_0 and the current step the
object undergoes a random rigid motion plus a known small-strain deformation.

Sources of error: tracker pixel noise, depth noise growing with distance
squared, random depth dropout, occlusion of a contiguous region (e.g., by an
arm), object tilt relative to gravity, forward-kinematics noise of the hand
positions, and nuisance deformations (transverse Poisson strain, in-plane
rotation, initial sag).
"""
from dataclasses import dataclass, field, replace
import numpy as np

FX = FY = 605.0
CX, CY = 320.0, 240.0
IMG_W, IMG_H = 640, 480
CAM_POS = np.array([0.0, 0.0, 1.45])
LOOK_AT = np.array([0.45, 0.0, 0.92])


def _camera_rotation():
    z = LOOK_AT - CAM_POS
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)        # columns: camera axes in world


R_WC = _camera_rotation()


def rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * k @ k


def rpy(roll, pitch, yaw):
    return rot([0, 0, 1], yaw) @ rot([0, 1, 0], pitch) @ rot([1, 0, 0], roll)


@dataclass
class Config:
    shape: str = "sheet"            # "sheet" or "ring"
    length: float = 0.40            # sheet extent along the grasp axis [m]
    width: float = 0.30             # sheet extent across the grasp axis [m]
    ring_r_in: float = 0.10         # hat brim inner / outer radius [m]
    ring_r_out: float = 0.16
    n_points: int = 150             # M
    hand_radius: float = 0.05       # r_h, exclusion radius around the hands
    depth_noise: float = 0.002      # depth std at 0.6 m [m]; scales with z^2
    pixel_noise: float = 1.0        # tracker std [px]
    dropout: float = 0.05           # random invalid-depth fraction
    occlusion: float = 0.20         # occluded area fraction (current frame)
    tilt_deg: float = 8.0           # max object tilt about x and y [deg]
    motion_yaw_deg: float = 25.0    # rigid motion between tau_0 and tau
    motion_tilt_deg: float = 10.0
    motion_trans: float = 0.15
    fk_noise: float = 0.001         # hand-position noise [m]
    use_weights: bool = True        # ablation: ignore visibility
    use_depth: bool = True          # ablation: constant-depth lifting
    noise_free: bool = False


@dataclass
class Truth:
    alpha: float = 0.0
    beta: float = 0.0
    theta: float = 0.0
    kappa: float = 0.0
    # ring only
    alpha_h: float = 0.0
    bulge: float = 0.75             # transverse expansion per unit axial compression

    def ovalization(self):
        s = sorted([1 + self.alpha_h, 1 - self.bulge * self.alpha_h])
        return 1.0 - s[0] / s[1]


# Ranges of the ground-truth components (uniform, symmetric where meaningful)
RANGES = dict(alpha=0.08, beta=0.05, theta=1.5, kappa=4.0)


def sample_truth(rng, shape="sheet"):
    if shape == "sheet":
        return Truth(*(rng.uniform(-RANGES[k], RANGES[k]) for k in ("alpha", "beta", "theta", "kappa")))
    return Truth(alpha_h=rng.uniform(-0.15, 0.05), bulge=rng.uniform(0.5, 1.0))


def _material_points(cfg, rng):
    """Sample tracked material points (U, V) on a regular grid, excluding the
    hand neighbourhoods, then subsample to M points."""
    if cfg.shape == "sheet":
        lu, lv = cfg.length, cfg.width
        hands = np.array([[lu / 2, 0.0], [-lu / 2, 0.0]])
        span_u, span_v = lu, lv
    else:
        r = cfg.ring_r_out
        hands = np.array([[r, 0.0], [-r, 0.0]])
        span_u = span_v = 2 * r
    n_grid = 40
    gu, gv = np.meshgrid(np.linspace(-span_u / 2, span_u / 2, n_grid),
                         np.linspace(-span_v / 2, span_v / 2, n_grid))
    pts = np.stack([gu.ravel(), gv.ravel()], axis=1)
    if cfg.shape == "ring":
        rad = np.linalg.norm(pts, axis=1)
        pts = pts[(rad >= cfg.ring_r_in) & (rad <= cfg.ring_r_out)]
    d_hand = np.min(np.linalg.norm(pts[:, None, :] - hands[None], axis=2), axis=1)
    pts = pts[d_hand > cfg.hand_radius]
    idx = rng.choice(len(pts), size=min(cfg.n_points, len(pts)), replace=False)
    return pts[idx], hands


def _shape(uv, truth, cfg, kappa0, nuis, deformed):
    """Object-frame 3D coordinates of material points (small-strain model)."""
    u, v = uv[:, 0], uv[:, 1]
    if cfg.shape == "sheet":
        if deformed:
            g = np.array([[truth.alpha, truth.beta], [truth.beta, nuis["eps_v"]]])
            om = nuis["omega"]
            disp = uv @ g.T + om * np.stack([-v, u], axis=1)
            z = 0.5 * (kappa0 + truth.kappa) * u ** 2 + truth.theta * u * v
        else:
            disp = np.zeros_like(uv)
            z = 0.5 * kappa0 * u ** 2
        xy = uv + disp
    else:
        e0 = nuis["e0"]
        a0 = np.diag([1 + e0, 1 - e0])
        if deformed:
            a = np.diag([1 + truth.alpha_h, 1 - nuis["bulge"] * truth.alpha_h]) @ a0
        else:
            a = a0
        xy = uv @ a.T
        z = 0.5 * kappa0 * (uv[:, 0] ** 2) * 0.3
    return np.stack([xy[:, 0], xy[:, 1], z], axis=1)


def _object_to_world(cfg, rng):
    # material U -> world +y, V -> world -x, normal -> world z
    base = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = np.deg2rad(cfg.tilt_deg)
    r0 = rpy(rng.uniform(-t, t), rng.uniform(-t, t), rng.uniform(-np.deg2rad(15), np.deg2rad(15))) @ base
    c0 = LOOK_AT + rng.uniform(-0.05, 0.05, 3) * np.array([1, 1, 0.4])
    return r0, c0


def _rigid_motion(cfg, rng):
    ty, tt = np.deg2rad(cfg.motion_yaw_deg), np.deg2rad(cfg.motion_tilt_deg)
    rm = rpy(rng.uniform(-tt, tt), rng.uniform(-tt, tt), rng.uniform(-ty, ty))
    tm = rng.uniform(-cfg.motion_trans, cfg.motion_trans, 3) * np.array([1.0, 1.0, 0.5])
    return rm, tm


def _observe(xw, cfg, rng, visible):
    """Project to the camera, add tracker and depth noise, lift back to 3D."""
    xc = (xw - CAM_POS) @ R_WC
    z = xc[:, 2]
    px = np.stack([FX * xc[:, 0] / z + CX, FY * xc[:, 1] / z + CY], axis=1)
    n = len(xw)
    valid = np.ones(n, bool)
    if not cfg.noise_free:
        px = px + rng.normal(0, cfg.pixel_noise, px.shape)
        z = z + rng.normal(0, 1, n) * cfg.depth_noise * (z / 0.6) ** 2
        valid &= rng.uniform(size=n) > cfg.dropout
    occl = ~visible
    if occl.any() and not cfg.use_weights:
        # tracker hallucinates occluded points; depth is that of the occluder
        px[occl] += rng.normal(0, 5.0, (occl.sum(), 2))
        z[occl] -= rng.uniform(0.05, 0.15, occl.sum())
    inside = (px[:, 0] >= 0) & (px[:, 0] < IMG_W) & (px[:, 1] >= 0) & (px[:, 1] < IMG_H)
    valid &= inside
    if not cfg.use_depth:
        z = np.full(n, np.median(z[valid & visible]))
    xc_hat = np.stack([(px[:, 0] - CX) / FX * z, (px[:, 1] - CY) / FY * z, z], axis=1)
    return xc_hat @ R_WC.T + CAM_POS, valid


def simulate(cfg, truth, rng):
    """Return (x_ref, x, w, p_l, p_r, x_ref_true, x_true) for one trial."""
    uv, hands = _material_points(cfg, rng)
    nuis = dict(eps_v=-0.3 * truth.alpha + rng.normal(0, 0.01),
                omega=rng.uniform(-0.03, 0.03),
                e0=rng.uniform(0.0, 0.03), bulge=truth.bulge)
    kappa0 = rng.uniform(-3.0, 0.0)
    r0, c0 = _object_to_world(cfg, rng)
    rm, tm = _rigid_motion(cfg, rng)

    def to_world(p_obj, moved):
        xw = p_obj @ r0.T + c0
        if moved:
            xw = (xw - c0) @ rm.T + c0 + tm
        return xw

    x_ref_true = to_world(_shape(uv, truth, cfg, kappa0, nuis, False), False)
    x_true = to_world(_shape(uv, truth, cfg, kappa0, nuis, True), True)
    hands_cur = to_world(_shape(hands, truth, cfg, kappa0, nuis, True), True)
    p_l, p_r = hands_cur[0], hands_cur[1]
    if not cfg.noise_free:
        p_l = p_l + rng.normal(0, cfg.fk_noise, 3)
        p_r = p_r + rng.normal(0, cfg.fk_noise, 3)

    # contiguous occlusion in the current frame: a disc in material coordinates
    visible = np.ones(len(uv), bool)
    if cfg.occlusion > 0:
        area = cfg.length * cfg.width if cfg.shape == "sheet" else np.pi * (cfg.ring_r_out ** 2 - cfg.ring_r_in ** 2)
        rad = np.sqrt(cfg.occlusion * area / np.pi)
        centre = uv[rng.integers(len(uv))]
        visible = np.linalg.norm(uv - centre, axis=1) > rad

    x_ref, v_ref = _observe(x_ref_true, replace(cfg, use_weights=True), rng, np.ones(len(uv), bool))
    x, v_cur = _observe(x_true, cfg, rng, visible)
    w = (v_ref & v_cur).astype(float)
    if cfg.use_weights:
        w *= visible
    return x_ref, x, w, p_l, p_r, x_ref_true, x_true
