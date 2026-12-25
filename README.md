<p align="right">
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-blue?style=for-the-badge" alt="Switch to Chinese">
  </a>
</p>

# Handwritten Digit Recognition: Multi-Model Ensemble with Affine Augmentation (Digit Recognizer)

An independent computer-vision engineering solution for **Kaggle Digit Recognizer (MNIST)** combining pure 2D spatial affine geometric augmentation (small rotations, anisotropic translations, and random scaling), a multi-stage deep CNN ensemble, and soft-probability averaging for high-accuracy digit classification, evaluated by **Classification Accuracy**.

---

## Key Results & Model Progression

| Model Approach | Image Classification Accuracy | Notes |
|---|---|---|
| **Affine-Augmented MLP & Feature Fusion** | OOF **0.99021** | Small-angle random affine augmentation curbs overfitting to handwriting deformation |
| **Multi-CNN Ensemble (Sub `57975042`)** | Public LB **0.99682** | Strict isolated 3,000-sample holdout validation + multi-network affine-augmented ensemble |

---

## Original Technical Approach

1. **Real-Time Spatial Affine-Augmented Multi-Branch Deep CNN Ensemble (`src/train_cnn.py`)**:
   - Builds a lightweight, high-efficiency `28×28` convolutional network with multi-layer BatchNorm and light spatial dropout;
   - Applies controlled small-angle rotations, sub-pixel shifts, and mild scaling perturbations each epoch to expand stroke rotation/translation invariance;
   - Validates generalization gain on a strictly isolated 3,000-image holdout split and averages soft probabilities across independently seeded CNNs for final predictions.
2. **CPU-Friendly Fast Affine MLP Baseline (`src/train_augmented_ensemble.py`)**:
   - Uses `scipy.ndimage.affine_transform` to generate controlled handwriting-distortion copies without a GPU, reproducing a strong OOF baseline out of the box.

---

## Repository Structure

```text
handwritten-digit-recognition/
├── src/
│   ├── train_cnn.py                 # Affine data augmentation + multi-CNN ensemble PyTorch pipeline
│   └── train_augmented_ensemble.py  # Lightweight CPU affine-augmented MLP baseline
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run the multi-CNN ensemble (auto-selects CPU / CUDA)
python src/train_cnn.py

# 2. Run the fast CPU affine-augmented MLP baseline
python src/train_augmented_ensemble.py --data-dir data --output outputs/submission_mlp.csv
```
