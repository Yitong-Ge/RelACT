# 2026-11-12 10:14:21 遮挡手臂改为从左右手外侧进入，不再横穿布料中央；此前于2026-11-11 23:39:57缓存桌面背景。
"""确定性的三角形光栅化器：透视纹理、双面布料、手部遮挡和深度噪声。"""
import numpy as np
from numba import njit

from .config import IMG_H, IMG_W, project
from .texture import make_texture


def cuboid(center, rotation, size, color, object_id):
    local = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    vertices = local * (np.asarray(size) / 2) @ np.asarray(rotation).T + center
    faces = np.array([[0, 1, 2], [1, 3, 2], [4, 6, 5], [5, 6, 7],
                      [0, 4, 1], [1, 4, 5], [2, 3, 6], [3, 7, 6],
                      [0, 2, 4], [2, 6, 4], [1, 5, 3], [3, 5, 7]], dtype=np.int32)
    return vertices, faces, np.tile(np.asarray(color, float), (len(faces), 1)), np.full(len(faces), object_id, np.int32)


def cylinder(a, b, radius, color, object_id=4, sides=20):
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = b - a
    axis /= np.linalg.norm(axis)
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(axis, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    angles = np.arange(sides) * 2 * np.pi / sides
    ring = radius * (np.cos(angles)[:, None] * e1 + np.sin(angles)[:, None] * e2)
    vertices = np.concatenate([a + ring, b + ring])
    faces = []
    for i in range(sides):
        j = (i + 1) % sides
        faces.extend([[i, j, sides + i], [j, sides + j, sides + i]])
    faces = np.asarray(faces, np.int32)
    return vertices, faces, np.tile(np.asarray(color, float), (len(faces), 1)), np.full(len(faces), object_id, np.int32)


@njit(cache=True)
def _rasterize(vertices, triangles, uv, tri_colors, tri_objects, cloth_tri_count,
               texture, cam_pos, r_wc, fx, fy, cx, cy, lighting_side, scale,
               initial_rgb, initial_depth, initial_semantic):
    n = vertices.shape[0]
    sfx, sfy = fx * scale, fy * scale
    scx, scy = (cx + 0.5) * scale - 0.5, (cy + 0.5) * scale - 0.5
    projected = np.empty((n, 3), np.float64)
    for i in range(n):
        d = vertices[i] - cam_pos
        xc = d[0] * r_wc[0, 0] + d[1] * r_wc[1, 0] + d[2] * r_wc[2, 0]
        yc = d[0] * r_wc[0, 1] + d[1] * r_wc[1, 1] + d[2] * r_wc[2, 1]
        zc = d[0] * r_wc[0, 2] + d[1] * r_wc[1, 2] + d[2] * r_wc[2, 2]
        projected[i, 0] = sfx * xc / zc + scx
        projected[i, 1] = sfy * yc / zc + scy
        projected[i, 2] = zc
    h, w = IMG_H * scale, IMG_W * scale
    if initial_depth is None:
        zbuf = np.full((h, w), np.inf, np.float64)
        semantic = np.zeros((h, w), np.int32)
        color_map = np.zeros((h, w, 3), np.float64)
    else:
        zbuf = np.where(initial_depth > 0, initial_depth, np.inf).astype(np.float64)
        semantic = initial_semantic.copy()
        color_map = initial_rgb.astype(np.float64)
    tri_map = np.full((h, w), -1, np.int32)
    bary_map = np.zeros((h, w, 3), np.float32)
    light = np.array([-0.3, -0.4, 1.0])
    if lighting_side:
        light = np.array([-1.0, 0.15, 0.35])
    light /= np.sqrt(np.sum(light * light))
    for ti in range(triangles.shape[0]):
        ids = triangles[ti]
        p0, p1, p2 = projected[ids[0]], projected[ids[1]], projected[ids[2]]
        if p0[2] <= 0.01 or p1[2] <= 0.01 or p2[2] <= 0.01:
            continue
        minx = max(0, int(np.floor(min(p0[0], p1[0], p2[0]))))
        maxx = min(w - 1, int(np.ceil(max(p0[0], p1[0], p2[0]))))
        miny = max(0, int(np.floor(min(p0[1], p1[1], p2[1]))))
        maxy = min(h - 1, int(np.ceil(max(p0[1], p1[1], p2[1]))))
        if minx > maxx or miny > maxy:
            continue
        den = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(den) < 1e-12:
            continue
        world0, world1, world2 = vertices[ids[0]], vertices[ids[1]], vertices[ids[2]]
        normal = np.cross(world1 - world0, world2 - world0)
        normal /= max(np.sqrt(np.sum(normal * normal)), 1e-12)
        diffuse = abs(normal[0] * light[0] + normal[1] * light[1] + normal[2] * light[2])
        shade = (0.30 if lighting_side else 0.48) + (0.70 if lighting_side else 0.52) * diffuse
        for py in range(miny, maxy + 1):
            for px in range(minx, maxx + 1):
                xx, yy = px + 0.5, py + 0.5
                l0 = ((p1[1] - p2[1]) * (xx - p2[0]) + (p2[0] - p1[0]) * (yy - p2[1])) / den
                l1 = ((p2[1] - p0[1]) * (xx - p2[0]) + (p0[0] - p2[0]) * (yy - p2[1])) / den
                l2 = 1.0 - l0 - l1
                if l0 < -1e-8 or l1 < -1e-8 or l2 < -1e-8:
                    continue
                invz = l0 / p0[2] + l1 / p1[2] + l2 / p2[2]
                depth = 1.0 / invz
                if depth >= zbuf[py, px]:
                    continue
                zbuf[py, px] = depth
                semantic[py, px] = tri_objects[ti]
                base = tri_colors[ti].copy()
                if ti < cloth_tri_count:
                    q0, q1, q2 = l0 / p0[2] / invz, l1 / p1[2] / invz, l2 / p2[2] / invz
                    tu = q0 * uv[ids[0], 0] + q1 * uv[ids[1], 0] + q2 * uv[ids[2], 0]
                    tv = q0 * uv[ids[0], 1] + q1 * uv[ids[1], 1] + q2 * uv[ids[2], 1]
                    tx = min(texture.shape[1] - 1, max(0, int((tu % 1.0) * texture.shape[1])))
                    ty = min(texture.shape[0] - 1, max(0, int((tv % 1.0) * texture.shape[0])))
                    for c in range(3):
                        base[c] = texture[ty, tx, c]
                    tri_map[py, px] = ti
                    bary_map[py, px, 0] = q0
                    bary_map[py, px, 1] = q1
                    bary_map[py, px, 2] = q2
                for c in range(3):
                    color_map[py, px, c] = min(255.0, max(0.0, base[c] * shade))
    rgb = np.empty((h, w, 3), np.uint8)
    depth_out = np.zeros((h, w), np.float32)
    for py in range(h):
        for px in range(w):
            if np.isfinite(zbuf[py, px]):
                depth_out[py, px] = zbuf[py, px]
                for c in range(3):
                    rgb[py, px, c] = int(color_map[py, px, c])
            else:
                rgb[py, px, 0] = 214
                rgb[py, px, 1] = 219
                rgb[py, px, 2] = 224
    return rgb, depth_out, semantic, tri_map, bary_map


def downsample_render(rendered, scale):
    """RGB按3×3面积平均；深度/语义/材质对应取原像素中心样本。"""
    rgb, depth, semantic, tri_map, bary = rendered
    if scale == 1:
        return rendered
    rgb = rgb.astype(np.float64).reshape(IMG_H, scale, IMG_W, scale, 3).mean(axis=(1, 3))
    center = slice(scale // 2, None, scale)
    return (rgb, depth[center, center], semantic[center, center],
            tri_map[center, center], bary[center, center])


class Renderer:
    def __init__(self, cfg, cloth):
        self.cfg = cfg
        self.cloth = cloth
        self.texture = make_texture(cfg.texture, seed=1000 + cfg.seed)
        self.cloth_triangles = cloth.triangles().astype(np.int32)
        self.cloth_uv = np.column_stack([cloth.uv[:, 0] / cfg.length + 0.5,
                                         cloth.uv[:, 1] / cfg.width + 0.5])
        from .config import CAM_POS, R_WC, FX, FY, CX, CY
        background = cuboid(np.array([0.43, 0.0, 0.875]), np.eye(3), [1.25, 1.20, 0.05],
                            [142, 148, 151], 2)
        self.background = _rasterize(
            background[0], background[1], np.zeros((len(background[0]), 2)),
            background[2], background[3], 0, self.texture, CAM_POS, R_WC,
            FX, FY, CX, CY, cfg.lighting == "side", cfg.ssaa, None, None, None)[:3]

    def render(self, vertices, hands, hand_rotations):
        cfg = self.cfg
        cloth_color = np.tile(np.array([166.0, 102.0, 61.0]), (len(self.cloth_triangles), 1))
        parts = [(vertices, self.cloth_triangles, cloth_color,
                  np.ones(len(self.cloth_triangles), np.int32))]
        # 托盘使用相同网格但灰色材质；固定桌面已预计算。
        if cfg.object_type == "tray":
            parts[0] = (vertices, self.cloth_triangles,
                        np.tile(np.array([105.0, 125.0, 138.0]), (len(self.cloth_triangles), 1)),
                        np.ones(len(self.cloth_triangles), np.int32))
        # 固定桌面已在__init__中按相同高分辨率内参预计算。
        for i in range(2):
            center = hands[i] + hand_rotations[i][:, 2] * 0.025
            parts.append(cuboid(center, hand_rotations[i], [0.070, 0.085, 0.045],
                                [62, 68, 76] if i == 0 else [78, 83, 90], 3))
        if cfg.occlusion != "none":
            start, end = ((1.6, 4.9) if cfg.occlusion == "severe" else (2.25, 4.1))
            t = getattr(self, "_current_t", 3.0)
            if start <= t <= end:
                # 两条手臂分别由左右手外侧进入，只覆盖端部，不横跨布料中央。
                for i in range(2):
                    outward = hand_rotations[i][:, 0] * (1.0 if i == 0 else -1.0)
                    normal = hand_rotations[i][:, 2]
                    a = hands[i] + outward * 0.035 + normal * 0.15
                    b = hands[i] + outward * (0.23 if cfg.occlusion == "severe" else 0.18) + normal * 0.02
                    radius = 0.048 if cfg.occlusion == "severe" else 0.028
                    parts.append(cylinder(a, b, radius, [92, 99, 108], 4))
        all_vertices = np.concatenate([p[0] for p in parts]).astype(np.float64)
        offset = 0
        all_triangles, all_colors, all_objects = [], [], []
        for part_vertices, triangles, colors, objects in parts:
            all_triangles.append(triangles + offset)
            all_colors.append(colors)
            all_objects.append(objects)
            offset += len(part_vertices)
        all_triangles = np.concatenate(all_triangles).astype(np.int32)
        uv = np.zeros((len(all_vertices), 2), np.float64)
        uv[:len(vertices)] = self.cloth_uv
        from .config import CAM_POS, R_WC, FX, FY, CX, CY
        rendered = _rasterize(all_vertices, all_triangles, uv,
                              np.concatenate(all_colors).astype(np.float64),
                              np.concatenate(all_objects).astype(np.int32),
                              len(self.cloth_triangles), self.texture,
                              CAM_POS, R_WC, FX, FY, CX, CY, cfg.lighting == "side", cfg.ssaa,
                              self.background[0], self.background[1], self.background[2])
        return downsample_render(rendered, cfg.ssaa)


def add_depth_noise(depth, mask, rng, sigma=0.002, dropout=0.05, edge_dropout=True):
    """论文传感模型：σ(z)=2 mm×(z/0.6 m)^2，另加5%随机空洞。"""
    valid = depth > 0
    noisy = depth.astype(np.float32).copy()
    noise = rng.normal(size=depth.shape) * sigma * (depth / 0.6) ** 2
    noisy[valid] += noise[valid].astype(np.float32)
    holes = (rng.random(depth.shape) < dropout) & valid
    if edge_dropout:
        edge = mask.copy()
        edge[1:, :] |= mask[1:, :] != mask[:-1, :]
        edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
        holes |= edge & (rng.random(depth.shape) < 0.25)
    noisy[holes] = 0.0
    noisy[noisy < 0] = 0.0
    return noisy


def points_visibility(points, depth, semantic, tolerance=0.009):
    """真值可见性：投影必须在图内，且不能被更近的手/手臂/桌面遮挡。"""
    p = project(points)
    visible = np.zeros(len(points), bool)
    for i, (x, y, z) in enumerate(p):
        ix, iy = int(np.floor(x)), int(np.floor(y))
        if not (0 <= ix < IMG_W and 0 <= iy < IMG_H and z > 0):
            continue
        for yy in range(max(0, iy - 1), min(IMG_H, iy + 2)):
            for xx in range(max(0, ix - 1), min(IMG_W, ix + 2)):
                if semantic[yy, xx] == 1 and abs(float(depth[yy, xx]) - z) < tolerance:
                    visible[i] = True
                    break
            if visible[i]:
                break
    return visible
