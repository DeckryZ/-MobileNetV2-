# 基于 MobileNetV2 的垃圾图像分类

深圳大学《人工智能》课程实验报告，使用迁移学习对垃圾图像进行六分类。

## 环境依赖

```bash
conda activate yolo11
pip install torch torchvision matplotlib pillow
```

## 数据集结构

```
实验二/
├── Garbage classification/
│   ├── cardboard/   # 纸板（403 张）
│   ├── glass/       # 玻璃（501 张）
│   ├── metal/       # 金属（410 张）
│   ├── paper/       # 纸张（594 张）
│   ├── plastic/     # 塑料（482 张）
│   └── trash/       # 其他（137 张）
├── train.py
├── predict.py
└── best_model.pth   # 训练完成后生成
```

## 训练

```bash
python train.py
```

- 使用 MobileNetV2 ImageNet 预训练权重，冻结主干，只训练分类头
- 输入尺寸 128×128，batch size 16，Adam 优化器，初始 lr=0.001
- StepLR 调度：每 10 轮学习率减半
- 训练 30 个 epoch，GPU 约需 5–10 分钟
- 最优权重自动保存为 `best_model.pth`

**实际训练结果（最优 Val Acc = 75.7% @ Epoch 14）：**

| Epoch | Loss  | Train Acc | Val Acc   | LR      |
|-------|-------|-----------|-----------|---------|
| 1     | 1.144 | 0.555     | 0.621     | 0.00100 |
| 5     | 0.698 | 0.750     | 0.698     | 0.00100 |
| 10    | 0.654 | 0.754     | 0.640     | 0.00100 |
| **14**| 0.609 | 0.782     | **0.757** | 0.00050 |
| 20    | 0.637 | 0.770     | 0.694     | 0.00050 |
| 30    | 0.551 | 0.795     | 0.708     | 0.00025 |

## 预测

将待测图片重命名为 `test.jpg` 放入项目目录，然后运行：

```bash
python predict.py
```

终端输出预测类别与置信度，同时生成 `result.jpg`。

## 实验报告（Overleaf）

上传以下文件到 Overleaf，编译器选 **XeLaTeX**：

```
rubbish.tex
szu_lab.sty
result_cardboard.png
result_glass.png
result_metal.png
result_paper.png
result_plastic.png
result_trash.png
```
