<!-- 2026-12-14 22:48:02 按用户复核锚点和指定排除段生成；数值口径不变。 -->
# dual1214 全608帧描述子与FK合并分析

- 参考构型：idx158；感知：SAM 2 + CoTracker3 + 真实RGB-D反投影。
- 使用锚点：`<LOCAL_ROOT>/synthetic_validation/real_episode_annotations/dual1214_ep0001_all608_cloth_anchors_user_reviewed_20261214_174007.json`；SHA256：`86804792461aeb0c4763b9f682b1ad5830fba1e75b686981455472a4aeb68102`。
- 排除 idx500–607（含端点），共108帧；原因：人工判定释放段（保守取 500，手部指令仍为非零）。保留CSV行和排除原因，不参与拟合或相关。
- 是否合并原idx516–531排除段：true。
- 活动锚点最后为idx480；抓取像素仅在首末活动锚点的真实源时间范围内插值，超出范围不外插，因此之后不产生有效抓取点或描述子。
- 全部点与受力带分别计算描述子；受力带为参考帧近锚线33点，其余67点为垂坠部分。
- `descriptor_vs_fk.csv`：每帧一套全部点和受力带描述子、FK派生量、锚点距离、有效点数量与失败原因。
- `correlation_summary.json`：零滞后Pearson、±0.5 s内最大Pearson及实际滞后、锚点/FK距离差。
- `lag_scan.csv`：全部候选滞后；`anomalies.csv`：拟合失败及1.5×IQR异常，仅列出，未剔除。
- `keyframes/`：idx158、185、211及最大扭转帧；只有idx158具有SAM参考掩码，其余明确注明没有当帧SAM掩码。
- 锚点是布侧材料点视觉估计，不是FK；锚点来源逐帧/逐点记录于锚点文件及`annotations_used.json`。
- 没有平滑、深度补值、离群点剔除、物理Reference、RMSE或准确率；没有生成最终图；只汇报结果和依据，不判定验证成功或失败。
