# SmolVLA FP16 精度与稳定性评测

在 CUDA 设备上回放 Jetson Orin NX 封存的 10 条输入。每条输入运行 3 轮，每轮重置策略，从同一份噪声开始执行 2 步 Flow Matching。默认计算模式为 `forcefp16`，也可选择 `full16`。两种模式都使用旧版实验的 PyTorch 累加设置。

## 运行

准备 `lerobot/smolvla_base` 权重目录和 [NX 数据包](https://github.com/Ideal-ljl/lerobot-groot-fp16/releases/tag/smolvla-nx-2step-v2) `smolvla_force_fp16_2step_baseline_10.zip`。权重目录需要包含模型配置、模型权重及预处理器和后处理器文件。数据路径支持 ZIP 或含 `manifest.json` 的解压目录。

```bash
./run_smolvla_test.sh /path/to/smolvla_base /path/to/smolvla_force_fp16_2step_baseline_10.zip
./run_smolvla_test.sh /path/to/smolvla_base /path/to/smolvla_force_fp16_2step_baseline_10.zip --mode full16
```

使用 Python 3.12+、CUDA PyTorch 和 SmolVLA 依赖。可以在仓库根目录运行 `uv sync --locked --extra smolvla`，或使用已激活的兼容环境。脚本按清单校验权重、处理器、视觉语言配置和每条算例的 SHA256。离线运行时，将 `SmolVLM2-500M-Video-Instruct` 配置与分词文件放在权重目录内或同级目录。

## 计算与评分

- 前向采用 FP16 张量。RMSNorm 在平方前用该行绝对值的最大值缩放，避免大激活平方溢出。`full16` 另外将归约、softmax 等算子拆开，显式控制中间步骤的 FP16 舍入。
- 两种模式均关闭 TF32、cuBLAS 全 FP16 矩阵乘累加和注意力数学后端的低精度归约，沿用 PyTorch 旧版实验的设置。具体内核的内部累加精度由后端决定。
- NX 包封存 FP16 输入和噪声，使用 checkpoint 的动作统计量在 FP16 下反归一化。评分比较全部 6 个动作维度。
- 2A 精度满分 40。每个维度在 50 个时间步上计算相对 L2 误差，再取 6 个维度的均方根。综合误差 ≤1%、≤3%、≤5% 分别得 4、3、2 分，超过 5% 得 0 分。任一维度超过 10%，该条计 0 分。
- 3A 完成率和 3B 重复一致性各 10 分。第 2、3 轮每次有效调用得 0.5 分。两轮相对本机首轮的综合误差均 ≤1%，该条 3B 得 1 分。总分为 60。

每次运行在当前目录的 `outputs/smolvla_tests/` 下新建一个结果目录。`summary.json` 记录设备、计算模式、累加开关、三项评分和逐位稳定条数；`cases.csv` 保存逐条误差；`raw_round_N.npz` 和 `round_N.npz` 分别保存每轮原始动作和最终动作。

[基准数据格式说明](examples/smolvla_fp16/BASELINE.md)
