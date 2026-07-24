# Multispectral Algorithm Lab

面向红外/可见光成像算法岗位的真实数据实验项目：复现 IJCAI 2020 **DIDFuse** 的推理结构，在 40 对真实 FLIR 红外—可见光图像上比较像素级基线和三种深度特征融合策略，并对低照度与传感器噪声进行压力测试。

项目关注的是可审计的算法研究闭环，而不是只展示一张“看起来不错”的融合图：

- 论文结构复现与公开权重兼容性验证；
- `pixel-average`、`pixel-max`、`sum`、`average`、局部 L1 活跃度共五类对照；
- 熵、空间频率、平均梯度、互信息和边缘相关性五项无参考指标；
- 可见光低照与红外高斯噪声两类退化试验；
- 逐图 CSV、汇总 JSON、CPU 中位数/P95 延迟及 4 项代码测试；
- 记录失败消融，明确“锐度升高不等于信息保真度提高”。

> 本项目不再使用最初的合成分类结果作为结论。旧代码仅为 Git 历史中的原型，当前主实验全部基于真实红外—可见光图像。

## 实验结构

```text
infrared ─┐                         ┌─ sum
          ├─ shared encoder ───────┼─ average ─── decoder ── fused image
visible ──┘  background/detail     └─ local-L1

pixel baselines: average / max
stress tests: clean / visible low-light / infrared noise
```

DIDFuse 编码器将输入分解为浅层、共享、背景和细节特征，解码器从融合后的多尺度特征重建灰度图。`local-L1` 根据局部特征绝对值生成空间自适应权重。另加入高频补偿失败消融，用于验证单纯提高梯度指标是否会破坏源图边缘一致性。

## 已验证结果

运行环境：Python 3.9、PyTorch 1.13 CPU，随机种子 42；FLIR 测试集 40 对真实配对图像。下表为干净条件均值：

| 方法 | 熵 EN | 空间频率 SF | 平均梯度 AG | 互信息和 MI | 边缘相关性 | CPU 中位延迟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pixel Average | 6.7915 | 0.03319 | 0.01850 | 2.4100 | **0.7011** | 0.15 ms |
| Pixel Max | 7.0025 | 0.04710 | 0.02363 | **5.1545** | 0.6455 | 0.12 ms |
| DIDFuse Average | 6.7919 | 0.03662 | 0.02031 | 2.4595 | 0.6721 | 800.52 ms |
| DIDFuse Local-L1 | 6.8678 | 0.03681 | 0.02057 | 2.4174 | 0.6726 | 1303.11 ms |
| DIDFuse Sum | **7.3497** | **0.05593** | **0.03071** | 2.4860 | 0.6417 | 777.63 ms |

完整 40 对 × 3 条件 × 6 方法结果见：

- [`artifacts/real_benchmark/benchmark_summary.json`](artifacts/real_benchmark/benchmark_summary.json)
- [`artifacts/real_benchmark/per_image_metrics.csv`](artifacts/real_benchmark/per_image_metrics.csv)
- [`RESULTS.md`](RESULTS.md)

### 主要结论

1. `DIDFuse Sum` 相比 Pixel Average 将干净场景的熵、空间频率和平均梯度分别提高约 **8.2% / 68.5% / 66.0%**，但边缘相关性下降约 **8.5%**，说明更丰富、更锐利不等于更忠实。
2. Pixel Max 的互信息最高，但在红外噪声条件下边缘相关性从 0.6455 降至 0.4531；最大值规则会把强噪声一并保留下来。
3. DIDFuse Average 在可见光低照下的边缘相关性由 0.6721 降至 0.6137，下降约 **8.7%**；它比 Sum 的边缘保持更稳定，但没有在所有指标上超过简单基线。
4. 高频补偿使平均梯度显著上升，却同时降低互信息与边缘相关性，因此被判定为失败方案并保留为消融证据。

这些指标都是**无参考诊断指标**，不能解释为检测准确率或真实产品效果。后续若用于下游目标检测，还需要 mAP、漏检率和不同光照分组指标。

## 数据和权重

实验使用 DIDFuse 官方仓库提供的 FLIR 示例数据与论文权重，引用：

> Z. Zhao et al., “DIDFuse: Deep Image Decomposition for Infrared and Visible Image Fusion,” IJCAI 2020.

上游仓库：<https://github.com/Zhaozixiang1228/IVIF-DIDFuse>

上游仓库未提供明确的代码许可证文件，因此本仓库**不复制或重新分发**其代码、图像和权重，只提供独立实验框架、兼容加载器和派生数值结果。请从上游获取资源并遵守其条款。

建议目录：

```text
reference_didfuse/
  Datasets/Test_data_FLIR/
    IR1.jpg ... IR40.jpg
    VIS1.jpg ... VIS40.jpg
  Models/
    Encoder_weight_IJCAI.pkl
    Decoder_weight_IJCAI.pkl
```

## 复现

```bash
pip install -r requirements.txt

python scripts/run_real_benchmark.py \
  --data-root ../reference_didfuse/Datasets/Test_data_FLIR \
  --encoder-weights ../reference_didfuse/Models/Encoder_weight_IJCAI.pkl \
  --decoder-weights ../reference_didfuse/Models/Decoder_weight_IJCAI.pkl \
  --output-dir artifacts/real_benchmark
```

运行测试：

```bash
python -m unittest discover -s tests -v
```

## 与岗位职责的对应关系

- **模型复现**：依据论文重建编码器/解码器并兼容公开 checkpoint；
- **算法选型**：统一比较传统像素融合和三种特征融合策略；
- **试验方案**：固定配对规则、随机种子、指标和退化强度；
- **数据分析**：输出逐图记录，解释互信息、锐度与边缘保持间的冲突；
- **问题排查与迭代**：验证并否定不可靠的高频补偿方案；
- **推理评测**：报告 CPU 中位数和 P95，但不把部署评测作为项目主体。

## 仍需继续的工作

- 在 TNO/MSRS 等独立数据集验证结论是否跨域成立；
- 加入图像配准误差、条纹噪声和模态缺失试验；
- 接入下游行人检测或语义分割，用任务指标评价融合价值；
- 在 CUDA/ONNX Runtime 环境评估吞吐量，避免把 CPU 单图延迟外推到产品端。

## License

本仓库自行编写的代码采用 MIT License；外部论文权重与数据遵循各自上游条款。
