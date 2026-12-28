<!-- 2026-12-14 23:13:47 CST 新建Δκ_ref、新FK参考量统计与导出；上游目录只读。 -->
# dual1214_ep0001：Δκ_ref、新 FK 参考量与 figure_export

本目录只汇报数值、定义与诊断依据，不判定验证成功或失败，不包含最终论文图。所有已有主分析、κ分析、FK、标注和RGB-D目录均未覆盖。

## 1. 固定口径

- 608帧，参考idx158；`band`为idx158固定的33点受力带，`all`为100点。零滞后，不平滑、不补深度、不插值原始深度、不剔除离群点。
- 排除idx500–607（含端点），原因：人工判定释放段（保守取500，手部指令仍为非零）。
- idx481–499不在该排除段内，但超出最后活动锚点idx480，按真实源时间不外插，因此没有有效视觉描述子；`analysis_included=True`不等于描述子拟合有效。
- 三组：`all_valid`、`droop_idx132_264`、`low_twist_abs_lt15deg`。低扭转仍用旧字段`|fk_relative_twist_delta_deg|<15°`，是全时段事后子集，不与下垂段取交集。
- 从κ_ref减去同一常数得到Δκ_ref，不改变Pearson或Spearman；脚本逐组做了数值一致性核对。

### κ

- 两种Δ分别计算`Δκ_ref(t)=κ_ref(t)-κ_ref(idx158)`；主Δ和全程中位数Δ不相互替换。
- 只对`band_kappa`报告`band_kappa/Δκ_ref`；比值仅在本组有效帧中取`Δκ_ref>1 m^-1`，IQR=Q3−Q1。
- OLS为`band_kappa=slope*Δκ_ref+intercept`，使用本组全部band有效帧，不套用比值的>1阈值。

### 新 FK 扭转与剪切

```text
a(t)=normalize(p_L(t)-p_R(t))
R_rel(t)=R_R(t)^T R_L(t)
ΔR(t)=R_rel(158)^T R_rel(t)
φ(t)=Log(ΔR(t))  （主值旋转矢量）
ψ(t)=[R_R(t)φ(t)]·a(t)
新θ参考=ψ(t)/d(t)
q(t)=R_R(t)^T[p_L(t)-p_R(t)]
Δq(t)=q(t)-q(158)
lateral=Δq-[Δq·q_hat]q_hat, q_hat=q(158)/||q(158)||
新β无符号参考=||lateral||/d(t)
e_y=normalize(local_y-[local_y·q_hat]q_hat), local_y=[0,1,0]
e_z=q_hat×e_y
新β有符号相关参考=(lateral·e_y)/d(t)
```

β相关方向在看到新统计结果前固定为`e_y`：它继承URDF右掌局部+y在`q(158)`垂面的投影；`e_z`仅补全右手正交基并同时导出。没有按相关高低选方向。相机—机器人外参未验证，因此不宣称该符号已与视觉β完成物理配准。

## 2. Bootstrap

- 每个统计量5000次，NumPy PCG64，seed=20261214；真实源时间`floor(t/1s)`非重叠块，先筛选组与拟合有效性，再对非空秒块有放回抽样，块内配对观测一起保留。
- 区间为5000次统计量的2.5%/97.5%百分位。Spearman每次重算平均秩；回归每次重新估计斜率和截距；比值每次在重采样后的样本内重新应用`Δκ_ref>1`。
- 两种Δ共用同一次κ块抽样；新旧θ/β共用同一次相应点集块抽样。RNG顺序：先κ三组，再θ/β三组、每组band后all。L、Δ、锚点、点集、分组与时间窗固定不重采样。
- 下垂段κ–FK伸缩量结果直接保留既有κ分析的点估计和区间，并核对点估计；没有为凑一致而改随机调用顺序。

## 3. figure_export 文件

### `timeseries.csv`

608行，UTF-8 BOM。空数值表示无效/不可用，布尔与原因列保留区分。

| 字段 | 含义/单位 |
|---|---|
| `t`, `idx` | 真实相机源时间（s）、原始记录索引 |
| `analysis_included`, `analysis_excluded` | 是否未被用户排除段排除；不代表拟合成功 |
| `analysis_valid_both` | 未排除且band/all均拟合成功 |
| `band/all_alpha,kappa,theta,beta` | 视觉描述子；α/β无量纲，κ/θ单位m^-1 |
| `band/all_fit_success`, `*_invalid_reason` | 各点集拟合状态及失败原因 |
| `fk_relative_extension` | `(d(t)-d(158))/d(158)`，无量纲 |
| `fk_d_m`, `d_grip_m`, `d_grip_full_median_m` | FK掌心距离及两种Δ下布侧弦长估计，m |
| `kappa_ref_m^-1`, `delta_kappa_ref_m^-1` | 主Δ绝对圆弧曲率及相对idx158变化，m^-1 |
| `*_full_median_m^-1` | 全程中位数Δ的对应曲率量，m^-1 |
| `new_twist_psi_rad/deg` | 新扭转ψ，rad或° |
| `new_twist_over_d_rad_per_m` | 新θ参考ψ/d，rad/m |
| `new_shear_m`, `new_shear_over_d` | 新侧向模长（m）及除以d（无量纲） |
| `new_shear_y/z_m`, `new_shear_y/z_over_d` | 两个右掌垂直方向有符号分量（m）及除以d |
| `old_*` | 旧扭转/剪切参考量及低扭转分组字段，供对照 |

### `keyframes/`

包含idx103、158、185、211。每帧`rgb.png`、`tracking_points.csv`（100点二维像素、模型可见性、深度有效性、descriptor有效性、force_band/droop分组、位掩码）和`anchors.json`（两个布侧锚点像素及深度有效性）；仅idx158附`sam_mask.png`，其他帧不冒用参考掩码。

### `stats.json`

保存全部κ比值/回归及区间、新旧θ/β三组相关及区间、下垂段κ–FK伸缩量核对、输入SHA256、逐点来源统计与跳变清单。

## 4. 角度诊断

`diagnostics/twist_reference_diagnostic.png`与`shear_reference_diagnostic.png`仅为诊断图；`timeseries.csv`和`rotation_continuity_all_adjacent.csv`是表数据对应。超过20°的并集逐对列于`angle_jumps_gt20deg.csv`，RGB对照在`angle_rgb_pairs/`；若无阈值跳变，仍导出旧/新各自最大相邻变化各一对。

等价连续Log分支只用于卷绕诊断，主统计始终按用户定义使用主值φ。超过20°不自动等于卷绕，需同时检查R_rel和左右掌的相邻测地步长及RGB。

## 5. 锚点来源与限制

- 活动锚点18帧；帧级用户确认15帧，逐点混合复核3帧（idx300/340/365）。36个活动点中：用户修正2点，用户确认助手建议2点，助手视觉标注且未单独用户确认2点（idx300 R、idx365 L），其余30点为用户确认状态。
- idx500、515、532、560、607旧锚点归档且不参与分析；最终四点及逐点来源完整保存在上游标注和`stats.json`。
- FK来自URDF和实测臂关节角，不是独立实测手掌位姿；布侧锚点是视觉估计，不是FK。
- 圆弧模型不是独立物理曲率真值；三组不是独立重复实验。所有结果只用于汇报关联与模型对照。
