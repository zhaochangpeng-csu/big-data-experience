# 架构与实验流程示意图

- 图 3：`figure3_tfegru_architecture.png`，展示复现实验使用的 TFEGRU 前向路径及改进方案的训练目标。基线和改进方案的结构相同；基线使用归一化 MSE，改进方案使用 CPU 原单位 Smooth L1。
- 图 4：`figure4_experiment_pipeline.png`，展示开发组验证选型、确认组重新训练和留出测试。图中的 CPU 曲线、目标格子与其中的数值是示意，不是测量数据；表中的验证 MAE 和右下角确认结果与实验记录一致。

两图使用 PaperBanana `demo_full` 完整流程，图像模型为 Nano Banana Pro（`gemini-3-pro-image-preview`），文本规划与评审模型为 `gpt-5.6-sol`，均实际执行三轮 Critic；之后使用同一绘图模型定向修正人工发现的连线、文字和流程错误。图片为 AI 生成的 PNG 示意图，非可编辑矢量文件，实验结论以 `docs/实验结果.md` 与源数据为准。图中图标和示意波形不代表真实观测。
