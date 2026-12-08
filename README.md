# 云集群负载预测：TFEGRU 复现与改进

这是一个面向课程作业的**两人合作实验包**：基于 Alibaba Cluster Trace v2018 的 CPU 利用率数据，重实现 TFEGRU，并比较面向原始 CPU 误差的稳健训练。两份材料使用同一数据处理和基线，分工与署名应根据实际完成情况填写。

| 部分 | 主要内容 | 对应材料 |
|---|---|---|
| 第一份 | 数据处理、原模型实现与基线复现 | [基线说明与图](part_1_baseline/README.md) |
| 第二份 | 训练目标改进、验证选型与重复测试 | [改进说明与图](part_2_improvement/README.md) |

## 主要结果

确认组是与开发组机器不重叠的 100 台机器；基线和改进模型都在这些机器各自较早的历史上重新训练，之后在最后 20% 的时间段测试。**仅统计真实观测目标**，三个随机种子的原单位 MAE：基线 **2.73310**，改进模型 **2.70322** 个 CPU 利用率百分点，下降 **1.09%**；三个种子的 MAE 均下降。原单位 MSE 均值略降，但归一化 MSE 略升。两组机器来自同一集群和时间区间，不能将结果描述为跨集群或零样本泛化。

[查看完整结果、图注与限制](docs/实验结果.md) · [研究依据和验证规则](docs/研究与实验方案.md)

## 下载和环境

```bash
git clone https://github.com/zhaochangpeng-csu/big-data-experience.git
cd big-data-experience
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

另需安装与设备匹配的 PyTorch。普通 CPU 环境可参考 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)；海光 DCU 环境应使用对应 DTK 镜像预装的适配版 PyTorch，不要用普通 CUDA 轮子覆盖。实验原环境为 Python 3.10.12、PyTorch 2.10.0、HIP 6.3.26113；不同设备和库版本不保证逐位一致。

仓库包含图表源数据、各轮日志、指标以及确认组两种模型各三个种子的检查点；**不包含**阿里巴巴原始数据或完整逐点预测矩阵。获取原始数据和重建确认组：

```bash
mkdir -p data
curl -L --fail --retry 5 \
  https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces/machine_usage.tar.gz \
  -o data/machine_usage.tar.gz
python scripts/prepare_trace.py --archive data/machine_usage.tar.gz \
  --selection source_data/confirmation_machines.json \
  --out data/confirmation --check-sha256
```

压缩包约 1.7 GB，处理时需要足够内存和磁盘空间。官方 SHA-256 为 `3e6ee87fd204bb85b9e234c5c75a5096580fdabc8f085b224033080090753a7a`。如需开发组数据，把 selection 改为 `source_data/development_machines.json`、输出改为 `data/development`。机器筛选使用整个采集期记录可用性；逐通道缺失输入以过去值向前填充，丢弃起始仍有缺失的行，并保存真实观测掩码。

训练、使用现有检查点评测、重复实验的命令分别见两份说明；仅从可信来源加载 PyTorch 检查点。输出目录须使用尚不存在的路径，以免覆盖既有结果。

## 绘图和结果文件

- `figures/`：数据图 1、2 的 PDF、SVG、600 dpi PNG/TIFF 和审查结果，以及 PaperBanana 生成的 [模型架构图](figures/figure3_tfegru_architecture.png)和[实验流程图](figures/figure4_experiment_pipeline.png)。图 1 展示按固定规则选出的一个测试片段与基线验证曲线；图 2 展示三个种子配对误差和条件性时间块区间。示意图中的波形与观测格子的数字是说明用示例，不是实验原始数据；生成方法与图注见 [示意图说明](figures/diagram_provenance.md)。
- `source_data/`：图表数据、机器名单、配对差异、案例选取规则。`scripts/plot_publication_figures.py` 可用这些小文件重新绘图；无须下载原始大数据。它借鉴 [nature-figure](https://github.com/Yuan1z0825/nature-skills/tree/main/skills/nature-figure) 的配对绘图模板和出版样式，并非 Nature 官方模板。
- `results/`：每次训练的配置与每轮验证结果、冻结的选择、逐种子测试指标和配对统计。
- `checkpoints/confirm/`：确认组三个种子的基线及获选改进模型检查点。

重新绘图：`python scripts/plot_publication_figures.py`。如果安装了 `nature-figure`，脚本会同时运行其面板对齐检查；没有该 skill 时仍可绘图，但不会生成新的对齐审查。本文图表也参考 Kassis 等的 [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065)。

## 主要来源

- Zhao 等，[TFEGRU 原论文](https://doi.org/10.1109/TSC.2024.3517324)与[官方代码](https://github.com/ACAT-SCUT/TFEGRU)。本项目独立实现并与官方模型在相同权重下核对；训练段归一化和数据选择与作者代码不同，不能宣称原论文逐数值复现。
- [阿里巴巴集群轨迹](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-v2018)，原始数据的使用以其发布方说明为准。
- [PyTorch SmoothL1Loss](https://docs.pytorch.org/docs/stable/generated/torch.nn.SmoothL1Loss.html)、[RevIN](https://seharanul17.github.io/RevIN/) 和 [SIN](https://proceedings.mlr.press/v235/han24e.html) 是候选方案的研究背景；局部尺度候选未入选最终方案。
