# 第二份：面向原始误差的 TFEGRU 训练改进

本部分聚焦研究动机、训练目标改进、方案选择和重复测试。它与第一份使用同一合作项目的数据和基线，最终署名和分工应按两位同学实际完成的工作填写。

**建议内容**：分析逐通道归一化 MSE 与实际 CPU 误差的区别，解释原单位 Smooth L1 改动及其阈值，比较开发验证集候选，报告冻结方案在确认组的测试结果与局限。可用题目：《面向 CPU 预测误差的 TFEGRU 稳健训练方法研究》。

## 方法

保留 TFEGRU 的时频、GRU、注意力和通道嵌入结构，将训练损失从逐通道归一化 MSE 调整为原 CPU 尺度的 Smooth L1：令 `e = (预测值 − 真实值) × 训练段通道范围 / 100`，使用 `SmoothL1Loss(beta=0.01)`，转折点对应原尺度 1 个 CPU 利用率百分点。Smooth L1 是已有方法，见 [PyTorch 官方说明](https://docs.pytorch.org/docs/stable/generated/torch.nn.SmoothL1Loss.html)；本项目的贡献是对现有模型训练目标的应用性调整。

开发组中的三个种子平均验证 MAE：基线 2.6686、Smooth L1 方案 2.6299、附加局部尺度的候选 2.6440。按预先写明的规则选择 Smooth L1，并在确认组测试前固定，见 `results/frozen_choice.json`。

## 已有结果

确认组与开发组机器不重叠，但每个确认组模型都用这些机器较早的历史数据重新训练，并非零样本测试。仅在有真实观测的测试目标上，原单位 MAE 为 **2.73310 → 2.70322** 个 CPU 百分点，下降 **1.09%**，三个种子均降低；原单位 MSE 均值从 17.65233 降至 17.58531。归一化 MSE 从 0.0033243 略升到 0.0033297，不应声称所有指标都改善。[完整结果](../docs/实验结果.md)。

## 对应图及图注

![改进效果](../figures/figure2_improvement.png)

[PDF 矢量版](../figures/figure2_improvement.pdf) · [SVG 可编辑版](../figures/figure2_improvement.svg)

图 a：三个随机种子的测试 MAE，连线连接相同种子；为展示微小差异，纵轴不从零开始。图 b：每个种子的配对 MAE 差，以及三个种子平均误差差异；负值表示改进。横线为固定机器和训练种子条件下的 1 小时时间块 bootstrap 近似 95% 区间，重采样 10,000 次；不代表跨集群泛化区间。`CPU pp` 表示 CPU 利用率百分点。图源数据在 `source_data/`。

## 自行复现

先按根目录 README 准备 `data/confirmation/`。在仓库根目录运行：

```bash
python common/train_research.py --data data/confirmation/alibaba_100.csv \
  --out runs/confirm/raw_huber_41 --model raw_huber --seed 41 --device cpu
python common/evaluate_test.py --data data/confirmation/alibaba_100.csv \
  --mask data/confirmation/observed_mask.npz \
  --checkpoint runs/confirm/raw_huber_41/best.pt \
  --out runs/final_eval/confirm/raw_huber_41 --device cpu
```

也可用仓库保存的 `checkpoints/confirm/raw_huber_41/best.pt` 直接测试。海光 PyTorch 环境中可改用可用的 `cuda:N`；种子 42、43 修改输出路径和种子。检查点只应从可信来源加载。确认组仍与开发组来自同一集群和时间范围，不能据此保证其他集群也会涨点。

## 实验流程示意图

![实验流程示意图](../figures/figure4_experiment_pipeline.png)

图中 CPU 曲线和目标观测格的数字仅为示意；验证 MAE 和确认组结果对应实验记录。[生成及核对说明](../figures/diagram_provenance.md)。
