# SmolVLA 封存数据

| 项目 | 已封存的 NX 10 步包 | 两步 v2 包 |
|---|---|---|
| 算例数与模型 | 10 条，`lerobot/smolvla_base` | 10 条，同模型 |
| `input/` 浮点张量、`noise` | FP32 | FP16 |
| `raw` 模型原始动作 | FP16，形状 [1,50,6] | 同左 |
| `decoded` 评分用最终动作 | 旧后处理器接收 FP32 原始动作，输出 FP32 | 选定动作统计量，FP16 反归一化输出 |
| NX 来源校验 | 已知 NX 清单的 SHA256 和每条算例的 SHA256 | 清单中的 GPU 和板卡型号 |

两种格式均从磁盘读取实际策略输入及噪声。脚本按清单选择步数与后处理方式。已封存的 10 步 NX 包的 ZIP SHA256 为 `97bc5bf4e6c345307f5f98af9d31d9234543e627a96796c9936438490c37a1fe`。每条的 `noise` 形状为 [1,50,32]；词元编号和掩码保留原类型。

## 两步数据

在 NX 上使用 `python -m examples.smolvla_fp16.export_baseline --ckpt 权重目录 --backbone 视觉语言配置目录 --out 新数据包.zip` 导出 v2 包。默认动作统计量为 `so100.buffer.action`。该包可由根目录的同一启动脚本直接回放。其他设备导出的 v2 包可用于保存输出与计算本机稳定性，精度和总分需等待对应的 NX 输出。

如果 NX 和待测设备使用同一数据包分别回放，可直接比较两份结果目录：

```bash
python -m examples.smolvla_fp16.score_replay /path/to/nx_run /path/to/test_run score.json
```
