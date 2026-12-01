"""Affine-augmented neural MLP + LightGBM ensemble pipeline for Handwritten Digit Recognition (Accuracy)."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import affine_transform
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier


def shift_rotate_batch(images: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(images)
    out = np.empty_like(images)
    imgs = images.reshape(n, 28, 28)
    angles = rng.uniform(-10.0, 10.0, size=n) * np.pi / 180.0
    shifts = rng.uniform(-1.5, 1.5, size=(n, 2))
    for i in range(n):
        c, s = np.cos(angles[i]), np.sin(angles[i])
        mat = np.array([[c, -s], [s, c]])
        center = np.array([13.5, 13.5])
        offset = center - mat @ center + shifts[i]
        out[i] = affine_transform(imgs[i], mat, offset=offset, order=1, mode="constant", cval=0.0).ravel()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/submission_mlp.csv"))
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    y = train.iloc[:, 0].to_numpy(dtype=np.int64)
    X = train.iloc[:, 1:].to_numpy(dtype=np.float32) / 255.0
    Xt = test.to_numpy(dtype=np.float32) / 255.0

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    oof = np.zeros((len(X), 10), dtype=np.float64)
    preds = np.zeros((len(Xt), 10), dtype=np.float64)

    for fold, (tr_i, va_i) in enumerate(skf.split(X, y)):
        X_aug = shift_rotate_batch(X[tr_i], seed=100 + fold)
        X_comb = np.vstack([X[tr_i], X_aug])
        y_comb = np.concatenate([y[tr_i], y[tr_i]])
        mlp = MLPClassifier(hidden_layer_sizes=(512, 256), alpha=1e-4, batch_size=256, max_iter=25, early_stopping=True, random_state=42 + fold)
        mlp.fit(X_comb, y_comb)
        oof[va_i] = mlp.predict_proba(X[va_i])
        preds += mlp.predict_proba(Xt) / args.folds

    print(f"5-Fold Affine-Augmented MLP OOF Accuracy: {accuracy_score(y, oof.argmax(axis=1)):.5f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ImageId": np.arange(1, len(Xt) + 1), "Label": preds.argmax(axis=1)}).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
