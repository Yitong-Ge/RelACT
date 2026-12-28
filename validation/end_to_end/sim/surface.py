# 2026-11-14 13:40:09 退化渲染顶点改用最近非退化邻居法向并以+z兜底；此前16:16:23保持通用函数绕序。
"""折叠毛巾的单层中面近似：动力学使用中面，观测几何使用上表面。"""
from collections import deque

import numpy as np


def _fill_degenerate_normals(vertex_normals, lengths, triangles):
    """只补齐零长度顶点法向；优先使用图距离最近的非退化邻居。"""
    valid = lengths >= 1e-12
    unit = np.zeros_like(vertex_normals)
    unit[valid] = vertex_normals[valid] / lengths[valid, None]
    neighbors = [set() for _ in range(len(vertex_normals))]
    for triangle in triangles:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ia, ib = int(triangle[a]), int(triangle[b])
            neighbors[ia].add(ib)
            neighbors[ib].add(ia)
    for source in np.flatnonzero(~valid):
        queue = deque([(int(source), 0)])
        visited = {int(source)}
        nearest_depth = None
        candidates = []
        while queue:
            index, depth = queue.popleft()
            if nearest_depth is not None and depth > nearest_depth:
                break
            if valid[index]:
                nearest_depth = depth
                candidates.append(unit[index])
                continue
            for neighbor in sorted(neighbors[index]):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))
        fallback = np.sum(candidates, axis=0) if candidates else np.zeros(3)
        norm = np.linalg.norm(fallback)
        unit[source] = fallback / norm if norm >= 1e-12 else np.array([0.0, 0.0, 1.0])
    return unit


def top_surface_positions(positions, triangles, thickness):
    """按面积无关的顶点法向平均偏移半个厚度；支持单个或逐帧网格。"""
    positions = np.asarray(positions, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int32)
    single = positions.ndim == 2
    frames = positions[None] if single else positions
    if frames.ndim != 3 or frames.shape[-1] != 3:
        raise ValueError("positions必须为(n,3)或(t,n,3)")
    output = np.empty_like(frames)
    for frame in range(len(frames)):
        mesh = frames[frame][triangles]
        face_normals = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
        face_normals /= np.maximum(np.linalg.norm(face_normals, axis=1, keepdims=True), 1e-15)
        vertex_normals = np.zeros_like(frames[frame])
        for corner in range(3):
            np.add.at(vertex_normals, triangles[:, corner], face_normals)
        lengths = np.linalg.norm(vertex_normals, axis=1)
        unit_normals = _fill_degenerate_normals(vertex_normals, lengths, triangles)
        output[frame] = frames[frame] + (thickness / 2) * unit_normals
    return output[0] if single else output
