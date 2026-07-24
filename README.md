# Multispectral Algorithm Lab

一个面向多光谱视觉算法岗位的、可复现的 RGB-热红外双模态分类实验台。项目重点不是堆叠网络，而是展示完整的算法研发闭环：问题拆解、基线复现、消融试验、指标分析与推理交付。

## 项目亮点

- 实现 `RGB-only`、`Thermal-only` 与 `Gated Fusion` 三条可比较基线。
- 使用确定性合成器生成配对 RGB/热红外缺陷图像，无需下载数据即可复现实验。
- 统一训练、验证、混淆矩阵、参数量和 CPU 推理延迟评测。
- 导出 TorchScript，自动检查原模型与部署模型的数值一致性。
- 代码包含数据契约检查和单元测试，可替换为真实配对图像数据。

> 合成数据仅用于验证代码与实验方法，不代表真实工业数据效果。简历和面试中应明确这一边界。

## 快速开始

环境要求：Python 3.9+、PyTorch 1.13+、NumPy。

```bash
python scripts/run_experiment.py --epochs 12 --samples 480 --output artifacts
python -m unittest discover -s tests -v
```

运行后会生成：

```text
artifacts/
  experiment_summary.json
  gated_fusion.pt
```

`experiment_summary.json` 记录每个基线的 accuracy、macro-F1、混淆矩阵、参数量，以及 TorchScript 的延迟与一致性检查结果。

## 已验证结果

固定随机种子 42，480 个合成样本，训练/验证为 360/120，训练 12 轮：

| 模型 | Accuracy | Macro-F1 | 参数量 |
| --- | ---: | ---: | ---: |
| RGB-only | 0.658 | 0.557 | 3,923 |
| Thermal-only | 0.650 | 0.546 | 3,707 |
| Gated Fusion | 1.000 | 1.000 | 9,237 |

TorchScript batch-1 CPU 延迟约 0.47 ms，文件约 0.042 MB，与 eager 输出最大绝对误差约 `1.9e-6`。这些数字用于验证合成任务中的实现和实验闭环，不应外推为真实工业性能。

## 方法

合成任务包含三类状态：正常、表面可见缺陷、热异常。RGB 模态更容易识别表面纹理，热红外模态更容易识别局部温升，因此单模态存在互补盲区。

`GatedFusionNet` 使用两个轻量特征编码器分别提取 RGB 与热红外特征，再根据样本自适应生成模态权重：

```text
z_rgb = E_rgb(x_rgb), z_t = E_t(x_t)
[w_rgb, w_t] = softmax(G([z_rgb, z_t]))
z = concat(w_rgb * z_rgb, w_t * z_t)
```

该结构可直接用于“为什么做融合、怎样验证融合有效、门控权重如何解释”的面试讨论。

## 接入真实数据

真实数据应组织为严格配对的 RGB/热红外样本，并在送入模型前完成：

1. 时间同步与样本 ID 对齐；
2. 相机标定、空间配准和视场裁切；
3. 温度归一化与坏点处理；
4. 按设备或采集批次划分训练/验证集，避免数据泄漏；
5. 分别报告总体指标、各类别召回率、置信区间和推理延迟。

## 面试可继续扩展

- 加入 early fusion、late fusion 与 cross-attention 的统一消融。
- 在公开的 KAIST 或 FLIR 配对数据上改造成检测任务。
- 增加 ONNX Runtime / TensorRT FP16 benchmark。
- 对缺失模态、错位、噪声和温漂进行鲁棒性压力测试。

## 许可

MIT
