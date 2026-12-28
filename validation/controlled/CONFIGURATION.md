# 新毛巾受控验证配置表

状态：**草案，未运行**。权威机器可读配置为 `experiment_config.json`；每个设置在该文件中都有 `value/source/reference`。本表是人工核对视图。

## 1. 来源标签

- **可核验代码/配置**：能在 A 或 C 的现有代码中直接核对。仅说明该来源可核验，不表示它是历史 B 的配置。
- **论文声明**：来自当前论文文字或表格，不能视为已核验的历史可执行配置。
- **本次新设计**：为使新实验明确、可保存和可审查而在本次确定的值或规则。

## 2. 几何、形变与运动

| 配置键 | 新实验值 | 来源 | 说明 |
|---|---|---|---|
| `model.formulation` | 面内仿射＋面外二次解析模型 | 本次新设计 | 形式参考 A；不是历史 B 生成器 |
| `object.length_m` | 0.25 m | 论文声明 | 当前论文毛巾长度 |
| `object.width_m` | 0.13 m | 论文声明 | 当前论文折叠毛巾宽度 |
| `object.hand_radius_m` | 0.05 m | 论文声明 | 避手半径；新尺寸下的影响见第 6 节 |
| `object.hand_u_half_span_fraction` | 0.5 | 本次新设计 | 手部材料坐标为 `(±length/2,0)=(-0.125,0)/(0.125,0)` |
| `object.grid_nu` | 81 | 本次新设计 | u 方向候选网格数 |
| `object.grid_nv` | 43 | 本次新设计 | v 方向候选网格数 |
| `deformation.alpha_half_range` | 0.08 | 论文声明 | α∈[-0.08,0.08] |
| `deformation.beta_half_range` | 0.05 | 论文声明 | β∈[-0.05,0.05] |
| `deformation.theta_half_range` | 3.0 m⁻¹ | 论文声明 | θ∈[-3,3] m⁻¹ |
| `deformation.kappa_half_range` | 8.0 m⁻¹ | 论文声明 | κ∈[-8,8] m⁻¹ |
| `reference_sag.kappa0_min_per_m` | -3.0 m⁻¹ | 本次新设计 | 参考 A 分布；不是 B 已知值 |
| `reference_sag.kappa0_max_per_m` | 0.0 m⁻¹ | 本次新设计 | `kappa0~U[-3,0]` |
| `nuisance.poisson_alpha_coefficient` | -0.3 | 本次新设计 | `eps_v=-0.3*alpha+noise` |
| `nuisance.transverse_noise_std` | 0.01 | 本次新设计 | 横向 nuisance 正态扰动标准差 |
| `nuisance.inplane_rotation_half_range_rad` | 0.03 rad | 本次新设计 | `omega~U[-0.03,0.03]` |
| `motion.reference_tilt_half_range_deg` | 8° | 论文声明 | 参考物体 roll/pitch 各轴随机半宽 |
| `motion.reference_yaw_half_range_deg` | 15° | 本次新设计 | 论文未给该值 |
| `motion.current_roll_pitch_half_range_deg` | 10° | 论文声明 | 当前相对参考的 roll/pitch 半宽 |
| `motion.current_yaw_half_range_deg` | 25° | 论文声明 | 当前相对参考的 yaw 半宽 |
| `motion.current_translation_xy_half_range_m` | 0.15 m | 本次新设计 | 将论文 translation up to 0.15 m 明确为 x/y 各轴半宽 |
| `motion.current_translation_z_half_range_m` | 0.075 m | 本次新设计 | z 轴半宽为 x/y 的一半 |
| `motion.reference_center_xy_half_range_m` | 0.05 m | 本次新设计 | 参考中心 x/y 随机半宽 |
| `motion.reference_center_z_half_range_m` | 0.02 m | 本次新设计 | 参考中心 z 随机半宽 |

参考和当前解析形状为：

\[
(x^{ref},y^{ref},z^{ref})=(u,v,\tfrac12\kappa_0u^2),
\]

\[
\begin{aligned}
x&=(1+\alpha)u+(\beta-\omega)v,\\
y&=(\beta+\omega)u+(1+\epsilon_v)v,\\
z&=\tfrac12(\kappa_0+\kappa)u^2+\theta uv.
\end{aligned}
\]

这是本次明确采用的新几何定义，不是对历史 B 未知公式的断言。

## 3. 相机与观测

| 配置键 | 新实验值 | 来源 | 说明 |
|---|---|---|---|
| `camera.image_width_px` | 640 | 论文声明 | C 也有相同值 |
| `camera.image_height_px` | 480 | 论文声明 | C 也有相同值 |
| `camera.fx_px` | 605 px | 论文声明 | C 也有相同值 |
| `camera.fy_px` | 605 px | 论文声明 | C 也有相同值 |
| `camera.cx_px` | 320 px | 可核验代码/配置 | 采用 C `sim/config.py` 的明确值 |
| `camera.cy_px` | 240 px | 可核验代码/配置 | 采用 C 的明确值 |
| `camera.position_m` | `[0,0,1.45]` | 可核验代码/配置 | 采用 C 外参；不是 B 历史外参证明 |
| `camera.look_at_m` | `[0.45,0,0.92]` | 可核验代码/配置 | 采用 C 外参 |
| `camera.min_positive_depth_m` | 0.05 m | 本次新设计 | 新增正深度与有限性检查 |
| `noise.depth_sigma_at_reference_m` | 0.002 m | 论文声明 | `sigma(z)=0.002*(z/0.6)^2` |
| `noise.depth_reference_distance_m` | 0.6 m | 论文声明 | 深度噪声参考距离 |
| `noise.pixel_sigma_px` | 1.0 px | 论文声明 | 参考和当前投影均加独立跟踪噪声 |
| `noise.dropout_fraction` | 0.05 | 论文声明 | 参考和当前各自独立 dropout |
| `noise.occlusion_fraction` | 0.20 | 论文声明 | 当前帧材料坐标连续圆盘近似面积比例 |
| `noise.fk_position_sigma_m` | 0.001 m | 论文声明 | 双手当前位置各坐标独立 FK 噪声 |
| `noise.no_visibility_pixel_sigma_px` | 5 px | 本次新设计 | 仅 w/o visibility weights 中遮挡点额外像素扰动 |
| `noise.no_visibility_depth_shift_min_m` | 0.05 m | 本次新设计 | 遮挡点向遮挡者移近的下限 |
| `noise.no_visibility_depth_shift_max_m` | 0.15 m | 本次新设计 | 遮挡点向遮挡者移近的上限 |
| `noise_free.disable_occlusion` | true | 本次新设计 | noise-free 同时关闭遮挡 |

Noise-free 的完整定义为：像素噪声、深度噪声、dropout、FK 噪声均为零，遮挡为零；主 default/noise-free 对比仍保留参考 sag、nuisance 和随机刚体运动。Selectivity 与 detection 的 nuisance=off 在实验矩阵中单独指定，不被 noise-free 开关隐式控制。

## 4. 采样与有效点

| 配置键 | 新实验值 | 来源 | 说明 |
|---|---|---|---|
| `sampling.n_points` | M=150 | 论文声明 | 默认采样点数 |
| `sampling.sample_without_replacement` | true | 本次新设计 | 避手候选网格中无放回采样 |
| `sampling.resample_after_occlusion` | false | 本次新设计 | 先采样再遮挡/dropout；不为补足 M 而重采样 |
| `validity.min_valid_points` | 12 | 本次新设计 | 低于 12 直接记失败 |
| `validity.min_inplane_rank` | 2 | 本次新设计 | 加权 `[u,v]` 的最低秩 |
| `validity.min_outplane_rank` | 5 | 本次新设计 | 加权 `[1,u,v,u²/2,uv]` 的最低秩 |
| `validity.min_reference_3d_rank` | 2 | 本次新设计 | 加权参考点云至少为二维 |
| `validity.allow_retries` | false | 本次新设计 | 不剔除、不换 seed、不重试 |

完整有效性规则：

1. 材料候选点必须满足到两手材料坐标的欧氏距离严格大于 5 cm。
2. 参考和当前观测均要求像素有限、位于 640×480 图像内、深度有限且大于 0.05 m，并未被 dropout。
3. Full 的权重为 `valid_reference & valid_current & visible_current` 的二值权重。
4. w/o visibility weights 使用 `valid_reference & valid_current`，遮挡点保留但其像素/深度按遮挡者模型受污染。
5. 有效点少于 12、抓取轴退化、重力投影退化、矩阵秩不足、NaN/Inf 或拟合异常都保存为失败。
6. 不在遮挡后补充采样，不剔除失败 trial，不重试。汇总指标只用 `status=ok`，但必须同时显示 `n_trials_requested/n_successful/n_failed/failure_counts`，并标记 `partial_with_failures`。

## 5. 统计、seed 与运行

| 配置键 | 新实验值 | 来源 | 说明 |
|---|---|---|---|
| `metrics.nrmse_denominator` | `half_range/sqrt(3)` | 本次新设计 | 理论均匀真值标准差；公式参考 A |
| `metrics.selectivity_normalizer` | 响应分量自身正半宽 | 本次新设计 | 正负激励分开，不符号对齐 |
| `metrics.detection_sigma_multiplier` | 2 | 论文声明 | 检测限为 2σ |
| `metrics.detection_std_ddof` | 1 | 本次新设计 | 使用成功 trial 的样本标准差 |
| `runtime.seed_root` | 20261206 | 本次新设计 | 新实验根 seed |
| `runtime.trials_per_cell` | 400 | 论文声明 | 作为新计划数，不是历史运行证明 |

每个 trial 的 128-bit seed 为：

```text
SHA256("controlled-towel-v1|{seed_root}|{seed_stream}|{trial_index}") 的前 32 个十六进制字符
```

`seed_root`、`seed_stream`、`trial_index` 和派生 `seed_hex` 全部落盘。相同 `seed_stream` 提供共同随机流标识，但不把不同 M 或不同观测分支宣称为严格相同样本。

## 6. 5 cm 避手与 M=150 的新尺寸检查

- 网格间距约为 `du=0.25/80=3.125 mm`、`dv=0.13/42≈3.095 mm`。
- 两手位于 `u=±0.125 m, v=0`。半径 5 cm 的圆在各自端边界内近似为半圆；由于宽度 0.13 m 大于直径 0.10 m，两个排除区合计面积近似 `πr²≈0.007854 m²`，占毛巾面积 `0.0325 m²` 的 **24.2%**。
- 更严格的无需面积近似的保障：中央区域 `-0.075<u<0.075` 中任意点到两手水平距离都大于 0.05 m。81 列网格中该区域至少有 47 列，乘 43 行得到 **2021 个保证候选点**。
- 因而 M=150 只占该保障集合的约 7.4%，M=300 约占 14.8%；实际可用候选点只会更多，精确数量由每个 trial 保存。
- 默认条件下，用独立近似仅作量级检查：`150×0.95²×0.8≈108` 个有效点，高于下限 12。该计算不是实验结果，连续遮挡和图像边界会产生相关性。
- M=25 在同一近似下约为 18 个有效点，接近下限；高点数/遮挡组合可能失败，这些失败是实验结果的一部分，不能隐藏。
- **结论：5 cm＋M=150 在解析采样中几何可行，但避手区域占比大且偏保守。** v1 固定该论文声明值以隔离其他因素，不自动声称它对真实 SAM 掩码同样合理。C 的 M=300 候选不足发生在分割/腐蚀后，不能直接用于判断本解析网格。

## 7. 帽檐边界

本配置只有 0.25×0.13 m 毛巾薄片，没有环形几何、帽檐真值、矩椭圆基线或帽檐遮挡矩阵。任何帽檐实验都必须另建配置、矩阵和结果目录；本毛巾实验不能自动作为帽檐证据。
