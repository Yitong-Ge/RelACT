# 2026-11-13 16:19:46 直接实测确认原XPBD三角形即为+z上表面，撤销16:16:23的试反转；动力学始终未变；此前于15:26:03完成标量内联优化。
"""统一质量网格上的XPBD布料；弯曲采用共享边有符号二面角约束。"""
import math

import numpy as np
from numba import njit

from .physics import hand_trajectory


@njit(inline="always")
def _dihedral_scalar(x, i0, i1, i2, i3):
    """无二面角临时数组的梯度计算，返回角度及12个梯度分量。"""
    p0x, p0y, p0z = x[i0, 0], x[i0, 1], x[i0, 2]
    ex = x[i1, 0] - p0x
    ey = x[i1, 1] - p0y
    ez = x[i1, 2] - p0z
    cx = x[i2, 0] - p0x
    cy = x[i2, 1] - p0y
    cz = x[i2, 2] - p0z
    dx = x[i3, 0] - p0x
    dy = x[i3, 1] - p0y
    dz = x[i3, 2] - p0z
    edge_length = math.sqrt(ex * ex + ey * ey + ez * ez)
    r1x, r1y, r1z = ey * cz - ez * cy, ez * cx - ex * cz, ex * cy - ey * cx
    r2x, r2y, r2z = dy * ez - dz * ey, dz * ex - dx * ez, dx * ey - dy * ex
    area1 = math.sqrt(r1x * r1x + r1y * r1y + r1z * r1z)
    area2 = math.sqrt(r2x * r2x + r2y * r2y + r2z * r2z)
    if edge_length < 1e-12 or area1 < 1e-12 or area2 < 1e-12:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    n1x, n1y, n1z = r1x / area1, r1y / area1, r1z / area1
    n2x, n2y, n2z = r2x / area2, r2y / area2, r2z / area2
    ehx, ehy, ehz = ex / edge_length, ey / edge_length, ez / edge_length
    dot = min(1.0, max(-1.0, n1x * n2x + n1y * n2y + n1z * n2z))
    crossx = n1y * n2z - n1z * n2y
    crossy = n1z * n2x - n1x * n2z
    crossz = n1x * n2y - n1y * n2x
    sine = crossx * ehx + crossy * ehy + crossz * ehz
    angle = math.atan2(sine, dot)
    ax = dot * (n2y * ehz - n2z * ehy) - sine * n2x
    ay = dot * (n2z * ehx - n2x * ehz) - sine * n2y
    az = dot * (n2x * ehy - n2y * ehx) - sine * n2z
    bx = dot * (ehy * n1z - ehz * n1y) - sine * n1x
    by = dot * (ehz * n1x - ehx * n1z) - sine * n1y
    bz = dot * (ehx * n1y - ehy * n1x) - sine * n1z
    g2x = (ay * ez - az * ey) / area1
    g2y = (az * ex - ax * ez) / area1
    g2z = (ax * ey - ay * ex) / area1
    g1ax = (cy * az - cz * ay) / area1
    g1ay = (cz * ax - cx * az) / area1
    g1az = (cx * ay - cy * ax) / area1
    g0ax = (ey * az - ez * ay - cy * az + cz * ay) / area1
    g0ay = (ez * ax - ex * az - cz * ax + cx * az) / area1
    g0az = (ex * ay - ey * ax - cx * ay + cy * ax) / area1
    g3x = (ey * bz - ez * by) / area2
    g3y = (ez * bx - ex * bz) / area2
    g3z = (ex * by - ey * bx) / area2
    g1bx = (by * dz - bz * dy) / area2
    g1by = (bz * dx - bx * dz) / area2
    g1bz = (bx * dy - by * dx) / area2
    g0bx = (by * ez - bz * ey + dy * bz - dz * by) / area2
    g0by = (bz * ex - bx * ez + dz * bx - dx * bz) / area2
    g0bz = (bx * ey - by * ex + dx * by - dy * bx) / area2
    return (angle, g0ax + g0bx, g0ay + g0by, g0az + g0bz,
            g1ax + g1bx, g1ay + g1by, g1az + g1bz,
            g2x, g2y, g2z, g3x, g3y, g3z)


@njit
def dihedral_and_gradients(p0, p1, p2, p3):
    """测试用数组接口；正式核使用同一标量实现。"""
    x = np.stack((p0, p1, p2, p3))
    values = _dihedral_scalar(x, 0, 1, 2, 3)
    return (values[0], np.array(values[1:4]), np.array(values[4:7]),
            np.array(values[7:10]), np.array(values[10:13]))


@njit
def xpbd_substep(x, velocity, previous, distance_lambda, bend_lambda,
                 ia, ib, rest, bend0, bend1, bend2, bend3,
                 fixed_mask, fixed_targets, coupled, max_strain, compression_min,
                 bending_compliance, iterations, damping, dt, table_z):
    """执行一个XPBD子步；固定点逆质量为零，其余点采用统一质量权重。"""
    previous[:] = x
    distance_lambda[:] = 0.0
    bend_lambda[:] = 0.0
    drag = math.exp(-damping * dt)
    alpha_bend = bending_compliance / (dt * dt)
    for i in range(x.shape[0]):
        for axis in range(3):
            velocity[i, axis] *= drag
        velocity[i, 2] -= 9.81 * dt
        x[i, 0] += velocity[i, 0] * dt
        x[i, 1] += velocity[i, 1] * dt
        x[i, 2] += velocity[i, 2] * dt
    if coupled:
        for i in range(fixed_mask.shape[0]):
            if fixed_mask[i]:
                x[i, 0] = fixed_targets[i, 0]
                x[i, 1] = fixed_targets[i, 1]
                x[i, 2] = fixed_targets[i, 2]
    for _ in range(iterations):
        for edge in range(ia.shape[0]):
            a, b = ia[edge], ib[edge]
            dx = x[b, 0] - x[a, 0]
            dy = x[b, 1] - x[a, 1]
            dz = x[b, 2] - x[a, 2]
            distance = max(math.sqrt(dx * dx + dy * dy + dz * dz), 1e-12)
            upper = rest[edge] * (1.0 + max_strain)
            lower = rest[edge] * compression_min
            if distance > upper:
                constraint = distance - upper
                sign = 1.0
            elif distance < lower:
                constraint = lower - distance
                sign = -1.0
            else:
                continue
            wa = 0.0 if coupled and fixed_mask[a] else 1.0
            wb = 0.0 if coupled and fixed_mask[b] else 1.0
            denominator = wa + wb
            if denominator == 0.0:
                continue
            delta_lambda = -constraint / denominator
            distance_lambda[edge] += delta_lambda
            fa = -wa * delta_lambda * sign / distance
            fb = wb * delta_lambda * sign / distance
            x[a, 0] += fa * dx
            x[a, 1] += fa * dy
            x[a, 2] += fa * dz
            x[b, 0] += fb * dx
            x[b, 1] += fb * dy
            x[b, 2] += fb * dz
        for constraint_index in range(bend0.shape[0]):
            i0, i1 = bend0[constraint_index], bend1[constraint_index]
            i2, i3 = bend2[constraint_index], bend3[constraint_index]
            values = _dihedral_scalar(x, i0, i1, i2, i3)
            w0 = 0.0 if coupled and fixed_mask[i0] else 1.0
            w1 = 0.0 if coupled and fixed_mask[i1] else 1.0
            w2 = 0.0 if coupled and fixed_mask[i2] else 1.0
            w3 = 0.0 if coupled and fixed_mask[i3] else 1.0
            denominator = alpha_bend
            for vertex in range(4):
                weight = (w0 if vertex == 0 else w1 if vertex == 1 else
                          w2 if vertex == 2 else w3)
                base = 1 + 3 * vertex
                denominator += weight * (values[base] ** 2 + values[base + 1] ** 2 +
                                         values[base + 2] ** 2)
            if denominator < 1e-20:
                continue
            delta_lambda = (-values[0] - alpha_bend * bend_lambda[constraint_index]) / denominator
            bend_lambda[constraint_index] += delta_lambda
            for axis in range(3):
                x[i0, axis] += w0 * delta_lambda * values[1 + axis]
                x[i1, axis] += w1 * delta_lambda * values[4 + axis]
                x[i2, axis] += w2 * delta_lambda * values[7 + axis]
                x[i3, axis] += w3 * delta_lambda * values[10 + axis]
        if coupled:
            for i in range(fixed_mask.shape[0]):
                if fixed_mask[i]:
                    x[i, 0] = fixed_targets[i, 0]
                    x[i, 1] = fixed_targets[i, 1]
                    x[i, 2] = fixed_targets[i, 2]
    for i in range(x.shape[0]):
        if x[i, 2] < table_z:
            x[i, 2] = table_z
        for axis in range(3):
            velocity[i, axis] = (x[i, axis] - previous[i, axis]) / dt
        if x[i, 2] <= table_z + 1e-12 and previous[i, 2] <= table_z + 1e-12:
            velocity[i, 0] *= 0.90
            velocity[i, 1] *= 0.90


class XPBDCloth:
    """25×13cm折叠毛巾中面网格；抓取片之外的顶点全部自由。"""

    def __init__(self, cfg):
        self.cfg = cfg
        u = np.linspace(-cfg.length / 2, cfg.length / 2, cfg.nx)
        v = np.linspace(-cfg.width / 2, cfg.width / 2, cfg.ny)
        gu, gv = np.meshgrid(u, v, indexing="ij")
        self.uv = np.stack([gu.ravel(), gv.ravel()], axis=1)
        self.n = len(self.uv)
        self.base = np.array([[0.0, -1.0, 0.0],
                              [1.0, 0.0, 0.0],
                              [0.0, 0.0, 1.0]])
        initial = np.column_stack([self.uv, np.zeros(self.n)]) @ self.base.T
        initial += np.array([0.45, 0.0, cfg.midplane_height])
        self.initial = initial
        self._triangles = self._make_triangles()
        self._make_distance_constraints()
        self._make_bending_constraints()
        self._make_grasp()
        self.previous = np.empty_like(initial)
        self.distance_lambda = np.empty(len(self.ia), dtype=np.float64)
        self.bend_lambda = np.empty(len(self.bend0), dtype=np.float64)
        self.fixed_targets = np.zeros_like(initial)

    def _make_triangles(self):
        cfg = self.cfg
        a = (np.arange(cfg.nx - 1)[:, None] * cfg.ny +
             np.arange(cfg.ny - 1)[None, :]).ravel()
        return np.stack([
            np.stack([a, a + cfg.ny, a + 1], axis=1),
            np.stack([a + 1, a + cfg.ny, a + cfg.ny + 1], axis=1)
        ], axis=1).reshape(-1, 3)

    def _make_distance_constraints(self):
        cfg = self.cfg
        springs = []
        for i in range(cfg.nx):
            for j in range(cfg.ny):
                a = i * cfg.ny + j
                for di, dj, kind in ((1, 0, 0), (0, 1, 0), (1, 1, 1), (1, -1, 1)):
                    if i + di < cfg.nx and 0 <= j + dj < cfg.ny:
                        springs.append((a, (i + di) * cfg.ny + j + dj, kind))
        springs = np.asarray(springs, dtype=np.int32)
        self.ia, self.ib, self.kind = springs.T
        self.rest = np.linalg.norm(self.initial[self.ib] - self.initial[self.ia], axis=1)
        self.limit_ia, self.limit_ib, self.limit_rest = self.ia, self.ib, self.rest

    def _make_bending_constraints(self):
        edge_triangles = {}
        for triangle in self._triangles:
            for local in range(3):
                a, b = triangle[local], triangle[(local + 1) % 3]
                opposite = triangle[(local + 2) % 3]
                key = tuple(sorted((int(a), int(b))))
                edge_triangles.setdefault(key, []).append(int(opposite))
        pairs = [(a, b, opposite[0], opposite[1])
                 for (a, b), opposite in edge_triangles.items() if len(opposite) == 2]
        pairs = np.asarray(pairs, dtype=np.int32)
        self.bend0, self.bend1, self.bend2, self.bend3 = pairs.T

    def _make_grasp(self):
        cfg = self.cfg
        side = np.where(self.uv[:, 0] > 0, 0, 1)
        du = cfg.length / (cfg.nx - 1)
        dv = cfg.width / (cfg.ny - 1)
        end_distance = cfg.length / 2 - np.abs(self.uv[:, 0])
        near_end = end_distance <= cfg.grasp_grid_intervals_u * du + 1e-8
        near_middle = np.abs(self.uv[:, 1]) <= cfg.grasp_grid_intervals_v * dv / 2 + 1e-8
        self.pin_mask = near_end & near_middle
        self.pin_side = side[self.pin_mask]
        pin_center_u = np.where(self.pin_side == 0, 1, -1) * cfg.initial_grasp_spacing / 2
        self.pin_local = np.column_stack([
            self.uv[self.pin_mask, 0] - pin_center_u,
            self.uv[self.pin_mask, 1], np.zeros(self.pin_mask.sum())])

    def triangles(self):
        return self._triangles.copy()

    def _targets(self, centers, rotations):
        return centers[self.pin_side] + np.einsum("nij,nj->ni", rotations[self.pin_side], self.pin_local)

    def substep(self, x, velocity, fixed_mask, fixed_targets, coupled, spacing, table_z):
        cfg = self.cfg
        self.fixed_targets.fill(0.0)
        self.fixed_targets[fixed_mask] = fixed_targets
        max_strain = max(cfg.strain_limit, (spacing - cfg.length) / cfg.length)
        xpbd_substep(x, velocity, self.previous, self.distance_lambda, self.bend_lambda,
                     self.ia, self.ib, self.rest,
                     self.bend0, self.bend1, self.bend2, self.bend3,
                     fixed_mask, self.fixed_targets, coupled, max_strain, cfg.compression_min,
                     cfg.bending_compliance, cfg.xpbd_iterations, cfg.xpbd_damping,
                     1.0 / cfg.physics_hz, table_z)

    def simulate(self):
        cfg = self.cfg
        n_control = int(round(cfg.duration * cfg.control_hz))
        sub = cfg.physics_hz // cfg.control_hz
        assert sub * cfg.control_hz == cfg.physics_hz
        assert cfg.physics_hz % cfg.fps == 0
        record_every = cfg.physics_hz // cfg.fps
        x = self.initial.copy()
        velocity = np.zeros_like(x)
        frames, hand_frames, rotation_frames, coupled = [], [], [], []
        global_step = 0

        def record(t, centers, rotations):
            if not np.isfinite(x).all():
                raise RuntimeError(f"XPBD布料积分在 t={t:.4f}s 发散")
            frames.append(x.copy())
            hand_frames.append(centers.copy())
            rotation_frames.append(rotations.copy())
            coupled.append(float(0.6 - 1e-9 <= t < 5.45))

        centers, rotations = hand_trajectory(cfg, 0.0)
        record(0.0, centers, rotations)
        previous_centers, previous_rotations = centers.copy(), rotations.copy()
        for control in range(n_control):
            t = (control + 1) / cfg.control_hz
            centers, rotations = hand_trajectory(cfg, t)
            is_coupled = 0.6 - 1e-9 <= t < 5.45
            targets = self._targets(centers, rotations)
            start_targets = self._targets(previous_centers, previous_rotations)
            for substep in range(sub):
                fraction = (substep + 1) / sub
                current_centers = previous_centers + (centers - previous_centers) * fraction
                current_rotations = previous_rotations + (rotations - previous_rotations) * fraction
                current_targets = start_targets + (targets - start_targets) * fraction
                spacing = np.linalg.norm(current_centers[0] - current_centers[1])
                self.substep(x, velocity, self.pin_mask, current_targets, is_coupled,
                             spacing, cfg.midplane_height)
                global_step += 1
                if global_step % record_every == 0:
                    record(global_step / cfg.physics_hz, current_centers, current_rotations)
            previous_centers, previous_rotations = centers.copy(), rotations.copy()
        return (np.asarray(frames), np.asarray(hand_frames), np.asarray(rotation_frames),
                np.asarray(coupled), np.arange(len(frames), dtype=float) / cfg.fps)
