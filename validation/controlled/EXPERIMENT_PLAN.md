<!-- 2026-12-06 15:20:48 CST 记录独立 100-trial 最小测试与实测耗时；此前 15:02:45 补充 selectivity 输出并收窄字段承诺。 -->
# 新 0.25×0.13 m 毛巾解析受控验证方案

- 版本：`controlled_towel_analytic_025x013_v1`
- 状态：**正式 19,600 trials 未运行，等待核对；独立 25 条件/100-trial 最小测试已通过**
- 目的：评价已核验 descriptor 在一套明确新配置下的表现，不以接近原论文数字为目标，不称为历史 B 的复现。
- 范围：仅毛巾解析 Monte-Carlo；不修改论文，不包含帽檐，不调用 XPBD、SAM 2 或 CoTracker3。

## 1. 最小实验矩阵

完整逐条件定义见 `experiment_matrix.csv`。所有单元计划 400 trials；该数量来自论文声明，但作为本次新计划使用。矩阵中的条件划分、正负端点、seed stream 和消融组合均为本次新设计。

| 实验族 | 条件单元数 | 每单元 trials | 小计 | 内容 |
|---|---:|---:|---:|---|
| Default | 1 | 400 | 400 | 随机四分量、默认噪声/遮挡/采样、nuisance=on |
| Noise-free | 1 | 400 | 400 | 零传感噪声、零 dropout、零 FK、零遮挡；nuisance=on |
| Component selectivity | 16 | 400 | 6,400 | 2 种噪声条件×4 分量×正负端点；nuisance=off |
| Depth-noise sweep | 6 | 400 | 2,400 | 0、1、2、4、6、8 mm at 0.6 m |
| Tracking-noise sweep | 6 | 400 | 2,400 | 0、0.5、1、2、3、4 px |
| Occlusion sweep | 6 | 400 | 2,400 | 0%、10%、20%、30%、40%、50% |
| Point-count sweep | 7 | 400 | 2,800 | M=25、50、75、100、150、200、300 |
| Zero-deformation detection | 3 | 400 | 1,200 | 深度噪声 1、2、4 mm；真值和 nuisance 均为零 |
| Ablations | 3 | 400 | 1,200 | translation-only、no-depth、no-visibility-weights |
| **合计** | **49** | — | **19,600** | Full 消融基线直接复用 default，不重复运行 |

### 1.1 Default 与 noise-free

- 四个目标分量分别从各自对称均匀分布采样。
- Default 保留初始 sag、横向 Poisson/随机应变、面内旋转、随机参考姿态和参考到当前的刚体运动。
- Noise-free 仅关闭观测噪声、dropout、FK 噪声和遮挡；不关闭 nuisance 或刚体运动，用于观察解析模型与联合形变下的误差底。
- 两组使用相同 `seed_stream=main` 和相同 trial index，便于核对共同几何来源；不把不同观测实现宣称为完全相同的随机路径。

### 1.2 正负端点 component selectivity

对激励分量 `j` 和符号 `s∈{+1,-1}`：

\[
\eta_j^{true}=sR_j,\qquad \eta_{k\ne j}^{true}=0.
\]

- 分别在 noise-free 和 default 下运行，共 16 个单元。
- 关闭横向与面内旋转 nuisance，保留初始参考 sag 和随机刚体运动。
- 每个激励分量、符号、噪声条件和 trial 的原始真值/响应都保存，不只保存合并矩阵。
- 根目录 `selectivity.json` 另存 4 组 4×4 矩阵：noise-free/default × 正/负端点；行是响应分量、列是激励分量，同时保存原始响应均值矩阵、条件 ID、成功/失败计数。全失败列保留 null，不从其他条件补值。
- 正负端点不合并、不取绝对值、不做符号对齐、不做矩阵对称化。

### 1.3 四类单因素扫描

除扫描因素外，其余使用 default。每个扫描因素使用独立 `seed_stream`，同一因素的不同水平共享 stream 名称和 trial index。

- `depth_noise`：只改变 0.6 m 参考深度噪声标准差，二次深度缩放保持不变。
- `pixel_noise`：只改变参考和当前投影的像素噪声标准差。
- `occlusion`：只改变当前帧材料坐标连续圆盘目标面积比例。
- `n_points`：只改变无放回采样数；遮挡后不重采样，因此 M 不是有效点保证数。

### 1.4 零形变检测限

- α=β=θ=κ=0，`nuisance=off`，所以 `eps_v=omega=0`；参考与当前之间只有刚体运动，初始 sag 在参考和当前保持一致。
- 保留默认遮挡、dropout、像素/FK 噪声和图像有效性规则；只扫描深度噪声 1、2、4 mm。
- 主报告点为 2 mm；每个分量同时保存估计均值、RMSE、样本 SD（`ddof=1`）和 `2*SD`，并保存 native 值和显式报告值：α/β 的 `*_report` 乘 100、单位为 percent，θ/κ 保持 m⁻¹。
- `2*SD` 只描述零形变估计离散度；摘要固定标记 `validated_detection_threshold=false`，不得直接宣称为经过验证的检测阈值。
- 零真值标准差使 nRMSE 无定义，不报告 0/0 或伪归一化结果。
- 同时报告 `E_tot` 成功 trial 均值对应的 mm 噪声底以及所有失败计数。

### 1.5 必要消融

- **Full**：直接使用 default，不另跑一遍。
- **w/o rigid removal**：同一解析观测，`rigid=translation`，仅质心对齐。
- **w/o depth**：当前与参考分别使用有效可见点的深度中位数进行常量深度抬升；若中位数不可用，显式失败。
- **w/o visibility weights**：遮挡点进入拟合，额外加入 5 px 扰动和 0.05–0.15 m 向遮挡者移近的深度污染。
- 三者均使用 `seed_stream=main`；所有失败保留。

## 2. 统一指标定义

### 2.1 随机真值条件的 nRMSE

对分量 `k`，对称均匀真值半宽为 `R_k`：

\[
S_k=R_k/\sqrt{3},\qquad
nRMSE_k=\frac{\sqrt{N_{ok}^{-1}\sum_{t\in ok}(\hat\eta_{k,t}-\eta_{k,t})^2}}{S_k}.
\]

- `S_alpha=0.08/sqrt(3)`、`S_beta=0.05/sqrt(3)`、`S_theta=3/sqrt(3)`、`S_kappa=8/sqrt(3)`。
- 分母是固定的理论真值分布标准差，不是当前 400 个样本的经验标准差，不是 `2R_k`，也不随失败数改变。
- 百分比显示时将无量纲 nRMSE 乘 100。
- 若存在失败，指标标记为 `partial_with_failures`，不得写成“完整 400 trials 精度”。
- `E_tot` 只报告 RMSE/bias（mm）和 Pearson r，不在 v1 中定义额外 nRMSE。

### 2.2 Selectivity 归一化

对符号 `s`、激励分量 `j`、响应分量 `i`：

\[
C^{(s)}_{ij}=\frac{\operatorname{mean}_{t\in ok}(\hat\eta_{i,t})}{R_i},
\qquad \eta_j^{true}=sR_j.
\]

分母是**响应分量自身的正半宽 `R_i`**，不是激励幅值 `sR_j`。因此正端点对角线预期接近 +1，负端点对角线预期接近 -1；不得为了好看把负端点符号翻正。原始均值、标准差、`R_i`、signed excitation 和归一化结果全部保存。Single-component 条件不报告 nRMSE 或 Pearson r 作为选择性指标。

### 2.3 失败与统计总体

统计只计算 `status=ok`，但任何失败都保留在原始 JSONL/NPZ 和汇总中。没有静默剔除、重试、替换 seed、失败后补样本或人工修补数值。全失败条件的分量估计统计、E_tot 和成功点摘要显式输出 null，已知归一化配置仍保留；selectivity 全失败列同样保留 null。

## 3. 每个 trial 的保存字段

`conditions/<condition_id>/trials.jsonl` 每行至少包含：

- `condition_id`、`family`、`trial_index`；
- `seed_root`、`seed_stream`、`seed_hex`；
- 四个 `truth` 分量；
- 四个估计分量及 `e_tot`，失败时为 null；
- 精确同点/同权重参考的 `etot_true`；
- `status`、`failure_reason`，意外异常还保存 traceback；
- `n_candidates/n_sampled/n_occluded/n_visible`；
- `n_valid_reference/n_valid_current/n_valid_before_visibility/n_valid`；
- 面内、面外和参考点云秩；
- 实际 `kappa0/eps_v/omega`：仅当 `_simulate` 完整返回后写入 `nuisance_actual`；若在此之前失败，该键可能缺失，不从配置或 seed 反填伪造的“实际值”。

`samples.npz` 保存真值、估计、状态、seed、计数和秩等统计数组，失败估计为 NaN，缺失计数/秩为 NaN，状态与 seed 为 Unicode 字段；可用 `allow_pickle=False` 读取。JSONL 是完整权威记录；NPZ 是便于统计的数组子集，不复制 `nuisance_actual` 和 traceback，这两项须查 JSONL。

## 4. 运行目录与 provenance

每次运行必须写入全新目录，禁止覆盖或隐式 resume：

```text
RUN/
  experiment_config.json          # 输入配置原样副本，含逐设置来源
  experiment_matrix.csv           # 审查过的实验矩阵原样副本
  code_manifest.sha256            # 六个活动 Python 文件及配置/矩阵哈希
  environment.json               # Python、平台、NumPy、全部已安装包、主机和命令行
  run_metadata.json              # 新实验声明、seed 规则、开始/结束时间和状态
  run.log                        # 控制台与文件日志
  selectivity.json               # noise-free/default × 正/负端点的 4×4 汇总矩阵
  summary.json                   # 全实验成功/失败和条件汇总
  output_manifest.sha256         # 正常结束及已进入条件执行后的异常路径均尝试生成
  conditions/<condition_id>/
    condition.json               # 条件与完整 resolved config
    trials.jsonl
    samples.npz
    summary.json
```

代码 hash 在启动时从六个明确命名的活动源码文件计算，不包含时间戳备份文件；配置和矩阵哈希直接读取实际 `--config/--matrix` 输入，避免自定义路径时误记草案同名文件。运行环境使用 Python 3.12.3、NumPy 2.2.6 作为本次新实验的拟定环境；这不是历史 B 环境。

## 5. 预计耗时与资源

- 这是 NumPy CPU 解析实验，没有 XPBD、GPU、SAM 或 CoTracker 开销。
- 独立最小测试实测：25 条件、100 trials 的 wall clock 为 **0.45 s**，user CPU 2.98 s，最大 RSS 42,628 KiB；输出 503,568 bytes、109 个文件。原始记录见 `../controlled_towel_minimal_test_20261206_151256/time_resources.txt`。
- 按 trial 数简单线性放大到 19,600 trials，得到 **约 88.2 s wall、约 98.7 MB 输出**。该外推把启动/固定 I/O 也放大，且没有覆盖正式 49 条件的全部负载，不是正式运行承诺。
- 正式运行继续粗略预留 **2–15 分钟墙钟和 200 MB**；最小测试使用多线程 BLAS（平均 664% CPU），不同机器和失败日志量会改变结果。
- 最小测试完整报告见 `../controlled_towel_minimal_test_20261206_151256/MINIMAL_TEST_REPORT.md`；正式运行后以正式 `run.log`、`run_metadata.json` 和实际文件大小替换估算。

## 6. 核对后运行接口（现在不要执行）

```bash
python3 run_experiments.py \
  --config experiment_config.json \
  --matrix experiment_matrix.csv \
  --out /path/to/NEW_EMPTY_RUN_DIRECTORY \
  --confirm-new-run
```

`--confirm-new-run` 是人为审查门槛，输出目录必须尚不存在。正式矩阵没有执行；已批准的最小测试使用独立输入和 `../controlled_towel_minimal_test_20261206_151256/run/` 输出目录。

## 7. 帽檐独立边界

本方案没有帽檐条件、环形真值或帽檐结果文件。若将来需要帽檐，应另建独立配置、几何、实验矩阵和 provenance；毛巾新实验的结果不得自动扩展为帽檐证据。

## 8. 运行前核对清单

1. 核对参考 sag、nuisance、手部材料坐标和刚体运动的新设计值。
2. 核对 5 cm 避手偏保守但仍作为固定默认值的决定。
3. 核对 `min_valid_points=12` 及三个秩阈值。
4. 核对 noise-free、selectivity nuisance=off 和 detection nuisance=off 的边界。
5. 核对 selectivity 的响应自身半宽归一化及负端点不翻号。
6. 核对 49 单元、19,600 trials、输出空间和预计耗时。
7. 核对失败保留、无重试、代码哈希和环境记录是否满足审查要求。
8. 核对完成后才决定是否执行；执行结果仍称“新受控验证”，不称历史复现。
