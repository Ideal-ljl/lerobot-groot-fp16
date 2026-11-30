# SmolVLA 两步基准

数据包包含 10 条固定算例。每条从磁盘载入 FP16 策略输入和形状为 [1,50,32] 的 FP16 初始噪声，经两步去噪生成形状为 [1,50,6] 的 FP16 原始动作。评分使用 FP16 反归一化后的最终动作。清单记录板卡、模型和算例哈希。

在 NX 上使用 `python -m examples.smolvla_fp16.export_baseline --ckpt 权重目录 --backbone 视觉语言配置目录 --out 新数据包.zip` 导出 v2 包。默认动作统计量为 `so100.buffer.action`。该包可由根目录的同一启动脚本直接回放。其他设备导出的 v2 包可用于保存输出与计算本机稳定性，精度和总分需等待对应的 NX 输出。

如果 NX 和待测设备使用同一数据包分别回放，可直接比较两份结果目录：

```bash
python -m examples.smolvla_fp16.score_replay /path/to/nx_run /path/to/test_run score.json
```
