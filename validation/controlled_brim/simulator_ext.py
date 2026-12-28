# 2026-12-15 18:57:43 新增帽檐四分量与精确大形变生成器；复用冻结的默认 RGB-D 噪声流程，不修改原模拟器。
"""补充实验的独立几何生成器。

A：ring 材料点集使用与 sheet 相同的四分量小形变场。
B：sheet 使用弧长不变弯曲、截面扭转、轴向拉伸和剪切的精确映射。
两个生成器都复用 simulator.py 的采样、相机、噪声、遮挡和刚体运动函数。
"""
from dataclasses import replace

import numpy as np

from simulator import (
    RANGES,
    Truth,
    _material_points,
    _object_to_world,
    _observe,
    _rigid_motion,
    sample_truth,
)


def _observe_pair(cfg, rng, uv, hands, shape_fn):
    """共用默认观测流程；shape_fn(uv, deformed) 返回物体坐标。"""
    r0, c0 = _object_to_world(cfg, rng)
    rm, tm = _rigid_motion(cfg, rng)

    def to_world(p_obj, moved):
        xw = p_obj @ r0.T + c0
        if moved:
            xw = (xw - c0) @ rm.T + c0 + tm
        return xw

    x_ref_true = to_world(shape_fn(uv, False), False)
    x_true = to_world(shape_fn(uv, True), True)
    hands_cur = to_world(shape_fn(hands, True), True)
    p_l, p_r = hands_cur[0], hands_cur[1]
    if not cfg.noise_free:
        p_l = p_l + rng.normal(0, cfg.fk_noise, 3)
        p_r = p_r + rng.normal(0, cfg.fk_noise, 3)

    visible = np.ones(len(uv), bool)
    if cfg.occlusion > 0:
        if cfg.shape == "sheet":
            area = cfg.length * cfg.width
        else:
            area = np.pi * (cfg.ring_r_out ** 2 - cfg.ring_r_in ** 2)
        rad = np.sqrt(cfg.occlusion * area / np.pi)
        centre = uv[rng.integers(len(uv))]
        visible = np.linalg.norm(uv - centre, axis=1) > rad

    x_ref, v_ref = _observe(
        x_ref_true, replace(cfg, use_weights=True), rng, np.ones(len(uv), bool)
    )
    x, v_cur = _observe(x_true, cfg, rng, visible)
    w = (v_ref & v_cur).astype(float)
    if cfg.use_weights:
        w *= visible
    return dict(
        x_ref=x_ref,
        x=x,
        w=w,
        p_l=p_l,
        p_r=p_r,
        x_ref_true=x_ref_true,
        x_true=x_true,
        uv=uv,
        visible=visible,
    )


def simulate_ring_four_component(cfg, truth, rng):
    """在 ring 点集上施加 sheet 的 g 与面外二次场。

    形变场为 g=[[alpha,beta],[beta,eps_v]]，
    z=0.5*(kappa0+kappa)*u^2+theta*u*v；参考帧仅含 kappa0 初始弧面。
    """
    if cfg.shape != "ring":
        raise ValueError("simulate_ring_four_component 要求 cfg.shape='ring'")
    uv, hands = _material_points(cfg, rng)
    nuis = dict(
        eps_v=-0.3 * truth.alpha + rng.normal(0, 0.01),
        omega=rng.uniform(-0.03, 0.03),
        e0=rng.uniform(0.0, 0.03),
    )
    kappa0 = rng.uniform(-3.0, 0.0)

    def shape(points, deformed):
        u, v = points[:, 0], points[:, 1]
        if deformed:
            g = np.array([[truth.alpha, truth.beta], [truth.beta, nuis["eps_v"]]])
            om = nuis["omega"]
            disp = points @ g.T + om * np.stack([-v, u], axis=1)
            z = 0.5 * (kappa0 + truth.kappa) * u ** 2 + truth.theta * u * v
        else:
            disp = np.zeros_like(points)
            z = 0.5 * kappa0 * u ** 2
        xy = points + disp
        return np.stack([xy[:, 0], xy[:, 1], z], axis=1)

    result = _observe_pair(cfg, rng, uv, hands, shape)
    result["v_span"] = float(np.ptp(uv[:, 1]))
    return result


def exact_large_deformation(points, truth, cfg):
    """精确映射：拉伸/剪切 -> 弧长不变圆柱弯曲 -> 截面扭转。

    s=(1+alpha)*u+beta*v。
    x=sin(kappa*s)/kappa，弯曲 z=(1-cos(kappa*s))/kappa；
    y=v*cos(theta*s)，扭转 z=v*sin(theta*s) 与弯曲 z 相加。
    kappa=0 时使用对应的零曲率极限 x=s、弯曲 z=0。
    """
    points = np.asarray(points, dtype=float)
    u, v = points[:, 0], points[:, 1]
    s = (1.0 + truth.alpha) * u + truth.beta * v
    if truth.kappa == 0.0:
        x = s
        z_bend = np.zeros_like(s)
    else:
        x = np.sin(truth.kappa * s) / truth.kappa
        z_bend = (1.0 - np.cos(truth.kappa * s)) / truth.kappa
    phase = truth.theta * s
    y = v * np.cos(phase)
    z = z_bend + v * np.sin(phase)
    return np.stack([x, y, z], axis=1)


def simulate_exact_large_deformation(cfg, truth, rng):
    """精确大形变 sheet 的一次观测；不添加原小形变模型的 nuisance。"""
    if cfg.shape != "sheet":
        raise ValueError("精确大形变实验使用 sheet")
    uv, hands = _material_points(cfg, rng)

    def shape(points, deformed):
        return exact_large_deformation(points, truth if deformed else Truth(), cfg)

    result = _observe_pair(cfg, rng, uv, hands, shape)
    result["v_span"] = float(np.ptp(uv[:, 1]))
    return result


def sample_four_component_truth(rng):
    """严格使用原 RANGES 和均匀分布。"""
    return sample_truth(rng, "sheet")


def amplitude_to_truth(component, amplitude, length):
    """将扫描幅度转换为描述子真值分量。

    theta/kappa 的幅度分别为两端相对转角和总圆心角（度），除以长度 L。
    alpha/beta 的幅度直接为无量纲应变。
    """
    values = {key: 0.0 for key in ("alpha", "beta", "theta", "kappa")}
    if component in ("theta", "kappa"):
        values[component] = float(np.deg2rad(amplitude) / length)
    else:
        values[component] = float(amplitude)
    return Truth(**values), values[component]


def arc_length_diagnostics(uv, truth, cfg):
    """返回中心线数值弧长，供生成器自检；不改变实验数据。"""
    order = np.argsort(uv[:, 0])
    line = uv[order]
    line = line[np.isclose(line[:, 1], 0.0)]
    if len(line) < 2:
        line = np.column_stack([np.linspace(-cfg.length / 2, cfg.length / 2, 1001),
                                np.zeros(1001)])
    xyz = exact_large_deformation(line, truth, cfg)
    return float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum())
