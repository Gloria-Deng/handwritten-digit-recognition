<p align="right">
  <a href="README.md">
    <img src="https://img.shields.io/badge/Language-English-blue?style=for-the-badge" alt="Switch to English">
  </a>
</p>

# 手写数字识别多模型集成与仿射增强分类（Digit Recognizer）

**Kaggle Digit Recognizer（MNIST）** 独立计算机视觉工程解决方案，通过纯二维空间仿射几何增强（小幅旋转、各向异性平移与随机缩放）、多阶段深度卷积神经网络集合与多模型概率平均实现高精度数字识别，以 **Classification Accuracy** 为核心评测指标。

---

## 核心成绩与模型演进

| 模型方案 | 真实图像建模准确率 | 说明 |
|---|---|---|
| **仿射增强多层感知机与特征融合** | OOF **0.99021** | 小角度随机仿射增广抑制笔迹形变过拟合 |
| **多卷积网络集成（Sub `57975042`）** | 公开榜 **0.99682** | 严格独立 3,000 样本留出验证 + 多网络仿射增强协同集成 |

---

## 原创技术方案

1. **实时空间仿射增强多分支深度卷积集成（`src/train_cnn.py`）**：
   - 构造多层批归一化（BatchNorm）与轻度空间丢弃的轻量高效 `28×28` 卷积网络；
   - 在每个训练轮次对图像施加可控范围内小角度旋转、亚像素平移与轻微缩放扰动，显著拓展笔划旋转平移不变性边界；
   - 从训练集划出严格隔离的 3,000 张验证图像校验泛化增益，并将多随机种子独立训练的卷积网络软概率平均输出最终识别类别。
2. **CPU 友好型快速仿射 MLP 基线（`src/train_augmented_ensemble.py`）**：
   - 利用 `scipy.ndimage.affine_transform` 在无 GPU 环境中快速生成受控手写歪斜增广副本，开箱复现高精度 OOF 基线。

---

## 仓库结构

```text
handwritten-digit-recognition/
├── src/
│   ├── train_cnn.py                 # 仿射数据增强 + 多网络卷积集成 PyTorch 主流程
│   └── train_augmented_ensemble.py  # 轻量 CPU 仿射增广 MLP 基线
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 运行多网络卷积集成（支持 CPU / CUDA 自动适配）
python src/train_cnn.py

# 2. 运行快速 CPU 仿射增强 MLP 基线
python src/train_augmented_ensemble.py --data-dir data --output outputs/submission_mlp.csv
```
