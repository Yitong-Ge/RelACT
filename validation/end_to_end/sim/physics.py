# 2026-11-13 15:17:54 正式回合切换为XPBD候选并保留旧质点弹簧类用于第一轮诊断复核；此前于13:35:24修复压缩约束冲突。
"""双手脚本轨迹驱动的质点-弹簧布料；不作为解析形变发生器。

质点只受重力、结构/剪切/弯曲弹簧、阻尼、桌面碰撞及抓取约束。
手部协调误差通过约束位置/姿态注入，网格形变由积分自然产生。
"""
import numpy as np
from numba import njit

from .config import EpisodeConfig


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@njit(cache=True)
def _project_strains_jit(x, ia, ib, rest, pin_mask, is_coupled, max_strain, iterations=100):
    """逐边PBD投影；固定抓取点逆质量为零，避免NumPy高级索引开销。"""
    for _ in range(iterations):
        for edge in range(len(ia)):
            a, b = ia[edge], ib[edge]
            dx, dy, dz = x[b, 0] - x[a, 0], x[b, 1] - x[a, 1], x[b, 2] - x[a, 2]
            distance = max(np.sqrt(dx * dx + dy * dy + dz * dz), 1e-12)
            if distance > rest[edge] * (1.0 + max_strain):
                excess = distance - rest[edge] * (1.0 + max_strain)
            else:
                continue
            wa = 0.0 if is_coupled and pin_mask[a] else 1.0
            wb = 0.0 if is_coupled and pin_mask[b] else 1.0
            denom = wa + wb
            if denom == 0.0:
                continue
            scale = excess / (distance * denom)
            x[a, 0] += wa * scale * dx
            x[a, 1] += wa * scale * dy
            x[a, 2] += wa * scale * dz
            x[b, 0] -= wb * scale * dx
            x[b, 1] -= wb * scale * dy
            x[b, 2] -= wb * scale * dz


@njit(cache=True)
def _project_bending_jit(x, ia, ib, rest, pin_mask, is_coupled, min_ratio, iterations=30):
    """弯曲弹簧对应弦长设置下限，等效于离散步的有限弯曲刚度。"""
    for _ in range(iterations):
        for edge in range(len(ia)):
            a, b = ia[edge], ib[edge]
            dx, dy, dz = x[b, 0] - x[a, 0], x[b, 1] - x[a, 1], x[b, 2] - x[a, 2]
            distance = max(np.sqrt(dx * dx + dy * dy + dz * dz), 1e-12)
            deficit = distance - rest[edge] * min_ratio
            if deficit >= 0.0:
                continue
            wa = 0.0 if is_coupled and pin_mask[a] else 1.0
            wb = 0.0 if is_coupled and pin_mask[b] else 1.0
            denom = wa + wb
            if denom == 0.0:
                continue
            scale = deficit / (distance * denom)
            x[a, 0] += wa * scale * dx
            x[a, 1] += wa * scale * dy
            x[a, 2] += wa * scale * dz
            x[b, 0] -= wb * scale * dx
            x[b, 1] -= wb * scale * dy
            x[b, 2] -= wb * scale * dz


def hand_trajectory(cfg, t):
    """50 Hz控制脚本：接近→τ0抓取→抬起→搬运→放下→松开。"""
    base = np.array([[0.0, -1.0, 0.0],
                     [1.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0]])  # 局部u/v/n -> 世界-y/+x/+z
    center = np.array([0.45, 0.0, cfg.midplane_height])
    yaw = 0.0
    if t < 0.6:
        approach = 1.0 - smooth01(t / 0.6)
    else:
        approach = 0.0
    lift = smooth01((t - 0.6) / 1.0) - smooth01((t - 4.4) / 0.8)
    center[2] += 0.07 * lift
    transport = smooth01((t - 1.6) / 2.8)
    center += np.array([0.22, -0.10, 0.0]) * transport
    yaw = np.deg2rad(25.0) * transport
    rot_base = rotation([0, 0, 1], yaw) @ base
    e1, e2, en = rot_base[:, 0], rot_base[:, 1], rot_base[:, 2]
    # 抓起前手中心位于离散抓取片中心；抬起时平滑形成搬运阶段的自然松弛。
    spacing_blend = smooth01((t - 0.6) / 1.0)
    spacing = cfg.initial_grasp_spacing + (cfg.grasp_spacing - cfg.initial_grasp_spacing) * spacing_blend
    centers = np.stack([center + e1 * spacing / 2,
                        center - e1 * spacing / 2])
    rotations = np.stack([rot_base, rot_base])
    if t < 0.6:
        centers[0] += approach * (0.06 * e1 + 0.10 * en)
        centers[1] += approach * (-0.06 * e1 + 0.10 * en)
    # 搬运阶段平滑注入三种协调误差，保持幅度到回合末端。
    ramp = smooth01((t - 1.6) / 2.2)
    if cfg.failure == "distance":
        centers[0] += e1 * cfg.amplitude * ramp / 2
        centers[1] -= e1 * cfg.amplitude * ramp / 2
    elif cfg.failure == "lateral":
        centers[1] += e2 * cfg.amplitude * ramp
        rotations[0] = rotations[0] @ rotation([1, 0, 0], -cfg.roll * ramp / 2)
        rotations[1] = rotations[1] @ rotation([1, 0, 0], cfg.roll * ramp / 2)
    elif cfg.failure == "jitter" and 1.6 <= t <= 4.8:
        # 10 Hz位于任务要求的5–15 Hz范围；两手反相以激发高频形变。
        wave = cfg.amplitude * np.sin(2 * np.pi * 10.0 * (t - 1.6))
        centers[0] += en * wave
        centers[1] -= en * wave
    return centers, rotations


class MassSpringCloth:
    """规则四边形网格的显式半隐式Euler积分，含固定抓取顶点。"""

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
        iu, iv = np.meshgrid(np.arange(cfg.nx), np.arange(cfg.ny), indexing="ij")
        index = (iu * cfg.ny + iv).ravel()
        springs = []
        for di, dj, kind in [(1, 0, 0), (0, 1, 0), (1, 1, 1), (1, -1, 1),
                             (2, 0, 2), (0, 2, 2), (4, 0, 2), (0, 4, 2),
                             (8, 0, 2), (0, 8, 2), (16, 0, 2), (0, 16, 2), (32, 0, 2)]:
            i0, j0 = iu.ravel(), iv.ravel()
            valid = (i0 + di < cfg.nx) & (j0 + dj >= 0) & (j0 + dj < cfg.ny)
            a = index[valid]
            b = ((i0[valid] + di) * cfg.ny + j0[valid] + dj)
            k = np.full(len(a), kind)
            springs.append(np.column_stack([a, b, k]))
        springs = np.asarray(springs[0] if len(springs) == 1 else np.concatenate(springs), dtype=float)
        self.ia = springs[:, 0].astype(np.int32)
        self.ib = springs[:, 1].astype(np.int32)
        self.kind = springs[:, 2].astype(np.int32)
        delta = initial[self.ib] - initial[self.ia]
        self.rest = np.linalg.norm(delta, axis=1)
        self.stiffness = np.choose(self.kind, [60.0, 35.0, cfg.bending_stiffness])
        self.damping = np.choose(self.kind, [0.030, 0.020, 0.008])
        # 离散为最接近3x6cm的局部矩形片；每手6x15个顶点，其余顶点自由。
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
        limited = self.kind < 2
        self.limit_ia, self.limit_ib = self.ia[limited], self.ib[limited]
        self.limit_rest = self.rest[limited]
        bending = self.kind == 2
        self.bend_ia, self.bend_ib = self.ia[bending], self.ib[bending]
        self.bend_rest = self.rest[bending]

    def _project_strains(self, x, is_coupled, grasp_spacing):
        """PBD伸长投影：悬挂保持低应变，拉开时仅允许跨越布料原长所需应变。"""
        max_strain = max(self.cfg.strain_limit,
                         (grasp_spacing - self.cfg.length) / self.cfg.length)
        for _ in range(10):
            _project_strains_jit(x, self.limit_ia, self.limit_ib, self.limit_rest,
                                 self.pin_mask, is_coupled, max_strain, iterations=10)
            _project_bending_jit(x, self.bend_ia, self.bend_ib, self.bend_rest,
                                 self.pin_mask, is_coupled, self.cfg.bending_min, iterations=3)
        _project_strains_jit(x, self.limit_ia, self.limit_ib, self.limit_rest,
                             self.pin_mask, is_coupled, max_strain, iterations=100)

    def triangles(self):
        a = (np.arange(self.cfg.nx - 1)[:, None] * self.cfg.ny +
             np.arange(self.cfg.ny - 1)[None, :]).ravel()
        return np.stack([np.stack([a, a + self.cfg.ny, a + 1], axis=1),
                         np.stack([a + 1, a + self.cfg.ny, a + self.cfg.ny + 1], axis=1)], axis=1).reshape(-1, 3)

    def _targets(self, centers, rotations):
        return centers[self.pin_side] + np.einsum("nij,nj->ni", rotations[self.pin_side], self.pin_local)

    def simulate(self):
        cfg = self.cfg
        n_control = int(round(cfg.duration * cfg.control_hz))
        sub = cfg.physics_hz // cfg.control_hz
        assert sub * cfg.control_hz == cfg.physics_hz
        assert cfg.physics_hz % cfg.fps == 0
        record_every = cfg.physics_hz // cfg.fps
        dt = 1.0 / cfg.physics_hz
        x = self.initial.copy()
        velocity = np.zeros_like(x)
        mass = cfg.cloth_mass / self.n
        frames, hand_frames, rotation_frames, coupled = [], [], [], []
        global_step = 0

        def record(t, centers, rotations):
            if not np.isfinite(x).all():
                raise RuntimeError(f"布料积分在 t={t:.4f}s 发散")
            frames.append(x.copy())
            hand_frames.append(centers.copy())
            rotation_frames.append(rotations.copy())
            coupled.append(float(0.6 - 1e-9 <= t < 5.45))

        centers, rotations = hand_trajectory(cfg, 0.0)
        record(0.0, centers, rotations)
        previous_centers, previous_rotations = hand_trajectory(cfg, 0.0)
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
                delta = x[self.ib] - x[self.ia]
                distance = np.maximum(np.linalg.norm(delta, axis=1), 1e-12)
                direction = delta / distance[:, None]
                relative_v = np.sum((velocity[self.ib] - velocity[self.ia]) * direction, axis=1)
                magnitude = self.stiffness * (distance - self.rest) + self.damping * relative_v
                spring_f = magnitude[:, None] * direction
                force = np.zeros_like(x)
                np.add.at(force, self.ia, spring_f)
                np.add.at(force, self.ib, -spring_f)
                force[:, 2] -= mass * 9.81
                # 低 Reynolds 数空气阻力；抑制不物理的高频数值振荡。
                force -= cfg.air_damping * velocity
                velocity += (force / mass) * dt
                previous_x = x.copy()
                x += velocity * dt
                if is_coupled:
                    x[self.pin_mask] = current_targets
                self._project_strains(x, is_coupled, np.linalg.norm(centers[0] - centers[1]))
                # 桌面碰撞与约束后速度更新，避免位置投影向系统注入能量。
                contact = x[:, 2] < cfg.midplane_height
                x[contact, 2] = cfg.midplane_height
                velocity = (x - previous_x) / dt
                velocity[contact, :2] *= 0.90
                global_step += 1
                if global_step % record_every == 0:
                    record_t = global_step / cfg.physics_hz
                    record(record_t, current_centers, current_rotations)
            previous_centers, previous_rotations = centers.copy(), rotations.copy()
        return (np.asarray(frames), np.asarray(hand_frames), np.asarray(rotation_frames),
                np.asarray(coupled), np.arange(len(frames), dtype=float) / cfg.fps)


def create_cloth(cfg):
    """正式回合使用XPBD；延迟导入避免与手部轨迹定义循环依赖。"""
    from .xpbd import XPBDCloth
    return XPBDCloth(cfg)


def simulate_episode(cfg):
    """返回30 Hz网格真值；托盘仅做刚体运动，是零形变对照。"""
    cloth = create_cloth(cfg)
    if cfg.object_type == "tray":
        frames, hands, rotations = [], [], []
        nominal = EpisodeConfig(failure="normal")
        for frame in range(cfg.n_frames):
            t = frame / cfg.fps
            centers, rots = hand_trajectory(cfg, t)
            nominal_centers, nominal_rots = hand_trajectory(nominal, t)
            local = np.column_stack([cloth.uv, np.zeros(len(cloth.uv))])
            frames.append(local @ nominal_rots[0].T + nominal_centers.mean(axis=0))
            hands.append(centers)
            rotations.append(rots)
        coupled = ((times := np.arange(cfg.n_frames) / cfg.fps) >= 0.6) & (times < 5.45)
        coupled = coupled.astype(float)
        return np.asarray(frames), np.asarray(hands), np.asarray(rotations), coupled, times
    return cloth.simulate()
