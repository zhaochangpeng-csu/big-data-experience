# 第一份：TFEGRU 原方法复现

本部分聚焦论文方法、数据处理、模型重实现和基线结果。它与第二份使用同一合作项目的数据与基线，最终署名和分工应按两位同学实际完成的工作填写。

**建议内容**：解释时频增强、通道独立、GRU 和自注意力；介绍 CPU 利用率数据、时间划分和只用训练段拟合归一化；运行基线并分析误差与预测曲线。可用题目：《基于 TFEGRU 的云集群 CPU 负载预测复现》。

## 已有结果

在与开发组不重叠的 100 台确认组机器中，每台机器使用自身前 60% 的时间数据参与模型训练、接下来的 20% 验证、最后 20% 测试。测试仅统计有真实观测的目标，3 个随机种子的 MAE 分别为 2.73123、2.72915、2.73891，均值为 **2.73310 个 CPU 利用率百分点**。这些机器与开发组不重叠，但模型在它们的历史数据上训练过，因此不是零样本机器泛化。

## 对应图及图注

![基线复现](../figures/figure1_baseline.png)

[PDF 矢量版](../figures/figure1_baseline.pdf) · [SVG 可编辑版](../figures/figure1_baseline.svg)

图 a：确认组中按机器 ID 排序后的第一台机器，在测试段开头 180 个时间点的真实 CPU 利用率与种子 41 的基线单步预测；仅作为具体案例，不代表全部机器。横轴以测试段开始为零点，时间间隔为 10 秒，缺失的真实观测留空。图 b：确认组三个种子的验证 MAE，曲线结束时间由早停决定。图 b 纵轴没有从零开始，以便观察每轮变化；CPU pp 指 CPU 利用率百分点。图源数据与选择规则在 `source_data/`。

## 自行复现

先按仓库根目录 README 下载原始数据并生成 `data/confirmation/alibaba_100.csv`。在仓库根目录运行：

```bash
python common/train_research.py --data data/confirmation/alibaba_100.csv \
  --out runs/confirm/baseline_41 --model baseline --seed 41 --device cpu
python common/evaluate_test.py --data data/confirmation/alibaba_100.csv \
  --mask data/confirmation/observed_mask.npz \
  --checkpoint runs/confirm/baseline_41/best.pt \
  --out runs/final_eval/confirm/baseline_41 --device cpu
```

也可使用仓库保存的 `checkpoints/confirm/baseline_41/best.pt`，跳过训练直接测试。服务器上的海光 PyTorch 使用时把 `--device cpu` 改为可用的 `cuda:N`；Mac 采用 CPU 可运行但训练会慢。种子 42、43 更改命令中的种子与输出路径。评测脚本只读取可信来源的检查点。

原论文：[TFEGRU](https://doi.org/10.1109/TSC.2024.3517324)；数据：[Alibaba Cluster Trace v2018](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018)。作者未提供可确认一致的机器名单，加上本项目仅用训练段拟合归一化，不能将本项目数值描述为与论文完全同条件的逐数值复现。

## 模型结构示意图

![TFEGRU 模型结构示意图](../figures/figure3_tfegru_architecture.png)

输入先按最后一个观测值中心化，经频域变换和残差连接后输入 GRU 与注意力模块；预测前恢复最后观测值。图中的 Smooth L1 为改进方案的训练目标，基线使用归一化 MSE，二者模型架构相同。[生成及核对说明](../figures/diagram_provenance.md)。
