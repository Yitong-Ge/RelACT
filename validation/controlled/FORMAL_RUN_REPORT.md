# 0.25 × 0.13 m 毛巾解析受控验证：正式运行报告

生成时间：2026-12-06T18:34:25+08:00

## 1. 实验身份与边界

本报告对应 `controlled_towel_analytic_025x013_v1`，是**本次新配置下的受控验证**，不是历史 B 链结果复现，也不是对原论文数值的拟合或复现。

- 毛巾尺寸：0.25 × 0.13 m。
- 本次运行没有以接近历史论文数字为目标，没有根据论文数值调参、改 seed、增删 trials。
- 正式运行期间未修改实验代码；正式输出未补点、未静默重试、未覆盖。
- 历史记录中无法确认的内容仍记为未知，本报告不推断旧版 B 数据。
- 本次工作未修改论文。

实验根目录：

```text
<LOCAL_ROOT>/synthetic_validation/controlled_towel_formal_20261206_161955
```

## 2. 冻结配置与正式矩阵

冻结文件位于 `frozen/`，完整配置、矩阵和方案文档分别为：

- `frozen/experiment_config.json`
- `frozen/experiment_matrix.csv`
- `frozen/CONFIGURATION.md`
- `frozen/EXPERIMENT_PLAN.md`
- `frozen/CODE_DIFF.md`

正式规模共 **49 条件 × 400 trials = 19,600 trials**：

| 条件族 | 条件数 |
|---|---:|
| Default | 1 |
| Noise-free | 1 |
| 正负端点 selectivity | 16 |
| 深度噪声扫描 | 6 |
| 像素噪声扫描 | 6 |
| 遮挡扫描 | 6 |
| 点数扫描 | 7 |
| 零形变检测统计 | 3 |
| 消融 | 3 |
| **合计** | **49** |

扫描设置：

- 深度噪声（0.6 m 参考距离）：0、0.001、0.002、0.004、0.006、0.008 m。
- 像素噪声：0、0.5、1、2、3、4 px。
- 遮挡比例：0、0.1、0.2、0.3、0.4、0.5。
- 采样点数 M：25、50、75、100、150、200、300。

默认设置为 M=150、避手半径 5 cm、像素噪声 1 px、0.6 m 处深度噪声 2 mm、dropout 5%、遮挡 20%、FK 噪声 1 mm、候选网格 81 × 43。

### 2.1 冻结 SHA-256

以下哈希在正式运行后再次通过 `freeze_manifest.sha256` 核验：

```text
2a8092af6d13734b4b66640cb3000b10376c8353957ac31ad37606a11f9d5383  descriptor.py
9b093d89f29b4e0e1776474707acff34bfa3d20734105ec0235bfb2632da14fd  config.py
c9297ba4ad474da449c93fd9cee4de5ad2e40e3ff7604f69577d34d910a1c451  conditions.py
9294c79e0f93dae9eb4a72085971460abe56cd926ccb0900e6187dfe865f4208  simulator.py
5e97fcc10e78d3dcd58dafc777be1c475970708cabece5d4eb245f88fffd259f  metrics.py
134dc2ca6257be085145a56eea18bc8dfe83f850aa4111a472acc07215d34e15  run_experiments.py
10cbc8c0865be8b028a37d470b210d86785c6726c4d0a669fa26439403e036f2  experiment_config.json
7bffcbd5bdc4ef655a876b029c6f176c828218b1d363c44eac92be8b3fbb6a09  experiment_matrix.csv
a23aaf94250a9f53031a592980142245a848e2372b6c6c3093e8260b129265b8  requirements.txt
e8d9a9a53d2733695047e1ed9ce85ef430fb4544ff6bbee1333fd256983bfac6  README.md
aec96aa11305bf3c91cbee5fd9fc31db443de74658061ccdd0a51faac0f108a8  CONFIGURATION.md
6081f2a8832d1d787ce8a7d72648cb8f5acc603e08ffb98872e534c038e4bb75  EXPERIMENT_PLAN.md
47f954e8d1fb65fe92fde3ac4c74d2768fd66b798177f3f9703a8bc1dbe8d739  CODE_DIFF.md
d97db0695e0df6387b4a1af6d917a5d1fb6bea35eeebd92b3d6e2291adc4a995  DRAFT_MANIFEST.sha256
```

六个 Python 源码文件及配置、矩阵的哈希与最小测试实际运行版本一致。

## 3. 运行环境、耗时与输出

### 3.1 环境

- 平台：Linux x86_64，glibc 2.39。
- Python：CPython 3.12.3。
- NumPy：2.2.6。
- NumPy 构建依赖中的 BLAS/LAPACK：scipy-openblas / OpenBLAS 0.3.29，`USE64BITINT`，`MAX_THREADS=64`。
- 逻辑 CPU：32；进程 CPU affinity：0–31。
- `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`NUMEXPR_NUM_THREADS`、`VECLIB_MAXIMUM_THREADS`、`BLIS_NUM_THREADS` 均未显式设置，记录值为 `null`。
- `threadpoolctl` 未安装，未记录实际加载线程池列表；因此不把本次运行称为固定单线程运行。
- 绘图环境：Matplotlib 3.11.2。

环境原始记录：`launch_environment.json`、`run/environment.json`。运行命令、完整日志和时间记录分别见 `capture_launch.py`、`console.log`、`run/run.log`、`time_resources.txt`。

### 3.2 实际耗时与资源

正式运行元数据：

- 开始：2026-12-06T18:16:54+08:00。
- 结束：2026-12-06T18:17:22+08:00。
- 状态：`completed`。
- 退出状态：0。
- 重试策略：`none`。

`/usr/bin/time` 实测：

| 指标 | 数值 |
|---|---:|
| Wall time | 27.64 s |
| User CPU | 30.06 s |
| System CPU | 0.11 s |
| CPU 使用率 | 109% |
| 最大 RSS | 45,464 KiB |

目录大小按 `du -sb` 统计：

| 目录 | 大小 | 文件数 |
|---|---:|---:|
| `run/` | 20,560,688 bytes | 205 |
| `analysis_v2/` | 765,899 bytes | 14 |
| `preview_v5/` | 1,706,695 bytes | 14 |

独立复核第二次成功运行耗时 9.26 s，最大 RSS 124,128 KiB，退出状态 0，详见 `validation_time_resources_v2.txt`。

## 4. 完整性、统计口径与独立复核

### 4.1 请求、成功与失败

| 指标 | 数量 |
|---|---:|
| 请求 trials | 19,600 |
| 成功 trials | 19,598 |
| 失败 trials | 2 |
| 总失败率 | 0.010204% |

两个失败均属于 `sweep_n_points_025`，状态均为 `insufficient_valid_points`：

| Trial | Seed | n_sampled | n_valid | n_occluded | 原因 |
|---:|---|---:|---:|---:|---|
| 42 | `df1647f52c775722645e077cc9b37ca6` | 25 | 10 | 14 | 有效点 10 低于下限 |
| 332 | `48457a5cb84c60e7e1823068f184db89` | 25 | 9 | 15 | 有效点 9 低于下限 |

因此 M=25 条件为 398/400 成功，失败率 0.5%；其余 48 个条件均为 400/400 成功。失败记录保留在逐 trial JSONL/NPZ、`analysis_v2/failure_records.csv` 和汇总中，没有更换 seed、重试或补点。无 `unexpected_error`。

### 4.2 统计口径

- RMSE、nRMSE、bias、Pearson r 等误差指标仅使用 `status==ok` 的 trials。
- 失败率以该条件全部请求 trials 为分母，而不是仅使用成功样本。
- 随机真值分量归一化：`nRMSE_k = RMSE_k / (R_k / sqrt(3))`。
- Selectivity：`C_ij = mean(eta_hat_i) / R_i`；行是响应分量，列是激励分量。
- 正负端点分别统计，保留符号，不取绝对值、不翻号、不对称化。
- 零形变 SD 使用 `std(ddof=1)`；`2×SD` 仅描述离散度，**不是已经验证的检测阈值**。

### 4.3 独立复核结果

`validate_formal.py` 从逐 trial JSONL/NPZ 独立重算请求数、成功数、失败数、RMSE、nRMSE、bias、Pearson r、零形变统计、selectivity 和逐条件诊断，NPZ 使用 `allow_pickle=False`。

最终结果：

- **2,709 / 2,709 项检查通过**。
- `checks_failed = 0`，`status = passed`。
- 49 条件、19,600 请求、19,598 成功、2 失败均与原始记录一致。
- `run/output_manifest.sha256` 的 204 个条目已逐文件复核；最终交付前再次执行整表校验通过。
- 独立复核器 SHA-256：`be02d2da2bad8a6eb179d06900c338f8064253fa0503bd9ac934a76d628b524b`。

完整检查清单见 `analysis_v2/independent_validation.json`，独立汇总见 `analysis_v2/independent_summaries.json`。

## 5. 正式结果

### 5.1 Default 与 noise-free

四分量 nRMSE 与 Pearson r：

| 条件 | 指标 | α | β | θ | κ |
|---|---|---:|---:|---:|---:|
| Default | nRMSE | 8.763831% | 13.942100% | 9.646530% | 4.296507% |
| Default | Pearson r | 0.9967608 | 0.9911634 | 0.9954415 | 0.9990680 |
| Noise-free | nRMSE | 4.841308% | 5.448998% | 5.397535% | 1.969317% |
| Noise-free | Pearson r | 0.9995379 | 0.9986069 | 0.9985620 | 0.9998364 |

`E_tot`：

| 条件 | RMSE | Bias | Pearson r |
|---|---:|---:|---:|
| Default | 1.270537 mm | 1.151584 mm | 0.992983 |
| Noise-free | 约 1.06×10⁻¹⁴ mm | 数值误差量级 | 约 1 |

这些数值仅描述本次配置和随机样本，不与历史论文目标值做调参或合格性匹配。

### 5.2 四类扫描

下表为四分量 nRMSE（%）；每行同时列出成功数和失败率。完整 RMSE、bias、Pearson r、`E_tot` 和归一化分母见 `analysis_v2/sweep_metrics.csv`。

| 条件 | 成功/请求 | α | β | θ | κ | 失败率 |
|---|---:|---:|---:|---:|---:|---:|
| depth 0 mm | 400/400 | 7.8344 | 9.8645 | 5.8952 | 2.2948 | 0% |
| depth 1 mm | 400/400 | 8.1028 | 10.5388 | 6.7394 | 2.8897 | 0% |
| depth 2 mm | 400/400 | 8.6929 | 12.4627 | 8.7397 | 4.1941 | 0% |
| depth 4 mm | 400/400 | 10.6079 | 18.6852 | 14.1671 | 7.4818 | 0% |
| depth 6 mm | 400/400 | 13.1676 | 26.9340 | 20.2854 | 11.1383 | 0% |
| depth 8 mm | 400/400 | 16.1299 | 36.8478 | 26.6875 | 15.0398 | 0% |
| pixel 0 px | 400/400 | 7.1460 | 11.3125 | 8.2280 | 3.8183 | 0% |
| pixel 0.5 px | 400/400 | 7.2047 | 11.5392 | 8.4216 | 3.8602 | 0% |
| pixel 1 px | 400/400 | 8.1915 | 12.9689 | 8.7802 | 4.0286 | 0% |
| pixel 2 px | 400/400 | 12.2288 | 18.1462 | 9.8971 | 4.6992 | 0% |
| pixel 3 px | 400/400 | 18.0385 | 24.7906 | 11.3942 | 5.7242 | 0% |
| pixel 4 px | 400/400 | 25.2044 | 32.0384 | 13.1742 | 7.0283 | 0% |
| occlusion 0% | 400/400 | 7.9347 | 11.5138 | 8.1027 | 3.6733 | 0% |
| occlusion 10% | 400/400 | 8.4658 | 12.4045 | 8.5375 | 3.9269 | 0% |
| occlusion 20% | 400/400 | 9.1539 | 12.8993 | 9.3671 | 4.1766 | 0% |
| occlusion 30% | 400/400 | 10.1570 | 14.2304 | 10.1838 | 4.4056 | 0% |
| occlusion 40% | 400/400 | 12.1545 | 15.7965 | 11.0906 | 4.6416 | 0% |
| occlusion 50% | 400/400 | 14.0270 | 18.1430 | 12.6069 | 5.1428 | 0% |
| M=25 | 398/400 | 22.3055 | 34.7366 | 29.2187 | 16.1794 | 0.5% |
| M=50 | 400/400 | 14.4077 | 23.3430 | 17.1038 | 8.9152 | 0% |
| M=75 | 400/400 | 11.6638 | 18.4144 | 11.1725 | 6.2112 | 0% |
| M=100 | 400/400 | 10.1100 | 16.5698 | 10.6955 | 5.2945 | 0% |
| M=150 | 400/400 | 9.2187 | 13.8864 | 8.9840 | 4.4562 | 0% |
| M=200 | 400/400 | 7.0630 | 11.1926 | 8.3161 | 3.7386 | 0% |
| M=300 | 400/400 | 6.8170 | 10.5308 | 7.4907 | 3.3068 | 0% |

M=25 行的误差仅来自 398 个成功 trials，两个失败没有被插值、替换或从失败率分母中删除。

### 5.3 扫描默认点与主 default 的关系

四个默认点分别为：

- `sweep_depth_noise_0002`
- `sweep_pixel_noise_10`
- `sweep_occlusion_20`
- `sweep_n_points_150`

它们与主 `default` 的 resolved config 相同，trial indices 也相同，但 seed stream 不同：

| 条件 | Seed stream |
|---|---|
| 主 default | `main` |
| 深度扫描 | `sweep_depth_noise` |
| 像素扫描 | `sweep_pixel_noise` |
| 遮挡扫描 | `sweep_occlusion` |
| 点数扫描 | `sweep_n_points` |

派生规则为：

```text
SHA256("controlled-towel-v1|seed_root|seed_stream|trial_index")[:32]
seed_root = 20261206
```

因此四个扫描默认点与主 default 的派生 seed 和随机样本不同，数值不要求一致，也未进行手工对齐。逐项比较见 `analysis_v2/default_point_comparison.csv` 和 `.json`。

### 5.4 Signed selectivity

每组均由 1,600/1,600 个成功 trials 构成。下表对角线顺序均为 `[α, β, θ, κ]`；最大非对角项按绝对值选取，但表中保留其原始符号。

| 组别 | 对角线 | 最大绝对非对角项 | 位置与 signed 值 |
|---|---|---:|---|
| Noise-free，正端点 | [0.999896, 0.999203, 1.000336, 0.992115] | 0.050139 | 响应 α、激励 β：+0.050139 |
| Noise-free，负端点 | [-1.000031, -0.999182, -1.000387, -0.992759] | 0.050230 | 响应 α、激励 β：+0.050230 |
| Default，正端点 | [0.995117, 0.995230, 0.998371, 0.993355] | 0.046970 | 响应 α、激励 β：+0.046970 |
| Default，负端点 | [-1.003596, -0.996702, -0.999975, -0.990960] | 0.047537 | 响应 α、激励 β：+0.047537 |

完整 4 × 4 矩阵和原始均值矩阵见 `analysis_v2/selectivity_recomputed.json`；表格视图见 `analysis_v2/selectivity_matrices.csv`。

### 5.5 零形变统计

默认 2 mm 深度噪声条件：

| 分量 | Mean | SD | RMSE | 2×SD | 报告单位 |
|---|---:|---:|---:|---:|---|
| α | −0.0394075 | 0.2780409 | 0.2804753 | 0.5560818 | percent |
| β | −0.0327027 | 0.3252979 | 0.3265327 | 0.6505958 | percent |
| θ | 0.0041287 | 0.1223049 | 0.1222217 | 0.2446098 | m⁻¹ |
| κ | 0.0043299 | 0.1760879 | 0.1759209 | 0.3521757 | m⁻¹ |

α、β 的 native unit 为 dimensionless，报告时乘以 100 转为 percent；θ、κ 不做该缩放。1、2、4 mm 三组完整结果见 `analysis_v2/detection_metrics.csv`。所有行的 `validated_detection_threshold` 均为 `false`。

### 5.6 消融

| 条件 | α nRMSE | β nRMSE | θ nRMSE | κ nRMSE |
|---|---:|---:|---:|---:|
| Full/default | 8.76% | 13.94% | 9.65% | 4.30% |
| translation-only | 85.78% | 34.76% | 70.77% | 20.69% |
| no-depth | 123.34% | 326.93% | 40.53% | 56.74% |
| no-visibility-weights | 122.98% | 269.44% | 181.62% | 110.27% |

完整误差、bias、Pearson r 和 `E_tot` 见 `analysis_v2/ablation_metrics.csv`。

## 6. 有效点、秩和失败原因诊断

- Default 有效点 min/median/max：90/110/133，mean=110.5675。
- Noise-free 有效点 min/median/max：135/150/150，mean=149.9325。
- M=25：398 成功、2 失败；有效点 min/median/max=9/18/24，mean=17.8625。最小值 9 来自保留的失败 trial。
- 所有条件候选点最少 2,645。
- 面内秩最低 2，面外秩最低 5。
- no-depth 条件的参考 3D 秩最低 2，达到配置阈值。
- 除 M=25 的两个 `insufficient_valid_points` 外，没有其他失败状态或失败原因。

逐条件完整统计见 `analysis_v2/condition_diagnostics.csv` 和 `analysis_v2/condition_diagnostics_full.json`。

## 7. 最终预览图

最终图件位于 `preview_v5/`，每组均提供 PNG 和单页 PDF：

1. `01_default_noise_free_nrmse`：Default/noise-free 四分量 nRMSE。
2. `02_sweeps_nrmse`：四类扫描误差，4 × 4 分面。
3. `03_sweeps_failure_rate`：四类扫描失败率，单独成图，不使用双 y 轴。
4. `04_signed_selectivity`：noise-free/default × 正/负端点四组热图。
5. `05_zero_deformation_statistics`：Mean、SD、RMSE、2×SD。
6. `06_ablation_nrmse`：Full/default 与三项消融。

已实际打开 PNG 检查布局：

- v5 的第 1、5、6 图已重新打开检查，标题、右侧图例和脚注无重叠。
- 第 2、3、4 图已在 v4 打开检查；v5 未修改这三组的绘图逻辑。
- 未发现数据列错位、双 y 轴、选择性符号翻号或明显裁切。
- 六个 PDF 均经文件格式检查为单页 PDF；六个 PNG 均经文件格式检查可识别。
- `preview_v5/preview_manifest.sha256` 的 13 个条目已校验通过。
- `preview_v5/preview_metadata.json` 记录绘图脚本哈希、五个输入 CSV 哈希和绘图环境。

分类调色板通过 lightness、chroma、CVD separation 和 normal-vision floor 检查；aqua/yellow 的 contrast WARN 由图例、直接标签及 `analysis_v2/` 配套 CSV 表格补足。最终验证输出为 `ALL CHECKS PASS`。

中间版本 `preview/`、`preview_v2/`、`preview_v3/`、`preview_v4/` 均保留，没有覆盖；只有 `preview_v5/` 是最终预览交付目录。

## 8. 交付清单

### 8.1 原始运行与配置

- `frozen/`：冻结代码、配置、矩阵、方案及代码差异。
- `freeze_manifest.sha256`：冻结文件哈希。
- `run/conditions/<condition_id>/trials.jsonl`：逐 trial 真值、估计、有效点、失败状态、seed 等。
- `run/conditions/<condition_id>/samples.npz`：逐 trial 数组数据。
- `run/conditions/<condition_id>/condition.json`、`summary.json`：条件配置和原始汇总。
- `run/summary.json`、`run/selectivity.json`：原始总汇总。
- `run/environment.json`、`run/run_metadata.json`、`run/run.log`：环境、元数据和日志。
- `run/output_manifest.sha256`：正式输出逐文件哈希。
- `time_resources.txt`：实际资源使用。

### 8.2 独立复核

- `validate_formal.py`：最终复核器。
- `analysis_v2/condition_metrics.csv`
- `analysis_v2/sweep_metrics.csv`
- `analysis_v2/default_noise_free_metrics.csv`
- `analysis_v2/ablation_metrics.csv`
- `analysis_v2/detection_metrics.csv`
- `analysis_v2/selectivity_matrices.csv`
- `analysis_v2/selectivity_recomputed.json`
- `analysis_v2/default_point_comparison.csv`、`.json`
- `analysis_v2/condition_diagnostics.csv`
- `analysis_v2/condition_diagnostics_full.json`
- `analysis_v2/failure_records.csv`
- `analysis_v2/independent_summaries.json`
- `analysis_v2/independent_validation.json`

### 8.3 图件和总清单

- `plot_formal_previews.py`：最终绘图脚本。
- `plot_formal_previews_*.py`：按秒级时间命名的修改前备份。
- `preview_v5/`：最终 6 组 PNG/PDF、元数据和预览哈希。
- `DELIVERY_MANIFEST.sha256`：最终总交付哈希清单；覆盖本报告、冻结文件、运行输出、复核结果、绘图脚本与备份、最终预览及保留的中间文件。清单不包含其自身。

第一次复核因字符串/数值比较问题失败，第一次和第二次绘图分别因 legend 参数和颜色序列长度问题中断；相关脚本备份、日志和中间目录保留。失败目录 `analysis/`、`preview/` 仍为空，部分输出目录 `preview_v2/` 保留。上述问题均未通过修改正式实验代码、改动逐 trial 数据或重跑正式实验解决。
