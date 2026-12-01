"""Two-block PyTorch ConvNet ensemble with random affine augmentation for MNIST Digit Recognizer."""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score

GS = "data"
OUTD = "outputs"
LIVE = 0.98267
MARGIN = 0.002
EPOCHS = int(os.environ.get("EPOCHS", "14"))
NMODEL = int(os.environ.get("NMODEL", "4"))
BATCH = 128

torch = None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load():
    df = pd.read_csv(os.path.join(GS, "train.csv"))
    X = df.values[:, 1:].astype("float32") / 255.0
    y = df.values[:, 0].astype("int64")
    Xt = pd.read_csv(os.path.join(GS, "test.csv")).values.astype("float32") / 255.0
    idx = np.random.RandomState(7).permutation(len(X))
    ho, tr = idx[:3000], idx[3000:]
    return X[tr], y[tr], X[ho], y[ho], Xt


def augment(xb, rs):
    """Random affine: shift up to 3 px, rotate ~8 deg, small scale/jitter.

    This is the whole reason the recipe gets to 0.99x: the network's error floor without
    augmentation is dominated by rotated and off-centre digits in the test set.
    """
    import torch.nn.functional as F
    n = xb.shape[0]
    dx = rs.uniform(-3, 3, n) / 28.0
    dy = rs.uniform(-3, 3, n) / 28.0
    ang = rs.uniform(-8, 8, n) / 180.0 * np.pi
    sc = 1.0 + rs.uniform(-0.06, 0.06, n)
    theta = np.zeros((n, 2, 3), dtype="float32")
    theta[:, 0, 0] = np.cos(ang) / sc
    theta[:, 0, 1] = -np.sin(ang) / sc
    theta[:, 1, 0] = np.sin(ang) / sc
    theta[:, 1, 1] = np.cos(ang) / sc
    theta[:, 0, 2] = dx
    theta[:, 1, 2] = dy
    T = torch.from_numpy(theta)
    grid = torch.nn.functional.affine_grid(T, list(xb.shape), align_corners=False)
    out = torch.nn.functional.grid_sample(xb, grid, align_corners=False, mode="bilinear")
    return out


def build():
    import torch.nn as nn
    import torch.nn.functional as F

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(1, 32, 3, padding=1)
            self.c2 = nn.Conv2d(32, 32, 3)
            self.n1 = nn.BatchNorm2d(32)
            self.c3 = nn.Conv2d(32, 64, 3, padding=1)
            self.c4 = nn.Conv2d(64, 64, 3)
            self.n2 = nn.BatchNorm2d(64)
            self.c5 = nn.Conv2d(64, 64, 5, padding=1)
            self.n3 = nn.BatchNorm2d(64)
            self.fc = nn.Linear(64 * 4 * 4, 256)
            self.out = nn.Linear(256, 10)
            self.dp = nn.Dropout(0.25)

        def forward(self, x):
            import torch.nn.functional as F
            x = F.relu(self.n1(self.c2(F.relu(self.c1(x)))))
            x = F.max_pool2d(x, 2)
            x = F.relu(self.n2(self.c4(F.relu(self.c3(x)))))
            x = F.max_pool2d(x, 2)
            x = F.relu(self.n3(self.c5(x)))
            x = F.max_pool2d(x, 2).flatten(1)
            x = self.out(self.dp(F.relu(self.fc(x))))
            return x

    return Net()


def main():
    global torch
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(int(os.environ.get("TS_THREADS", "16")))
    os.makedirs(OUTD, exist_ok=True)
    Xtr, ytr, Xho, yho, Xt = load()
    log(f"train={len(Xtr)} holdout={len(Xho)} test={len(Xt)} epochs={EPOCHS} n_model={NMODEL}")

    def tens(a):
        return torch.from_numpy(a.reshape(-1, 1, 28, 28))

    A_tr, A_ho, A_te = tens(Xtr), tens(Xho), tens(Xt)
    y_tr = torch.from_numpy(ytr).long()
    y_ho = torch.from_numpy(yho).long()
    ens = torch.zeros((len(A_te), 10))
    hold_preds = []
    for m in range(NMODEL):
        rs = np.random.RandomState(100 + m)
        torch.manual_seed(100 + m)
        net = build()
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", patience=2, factor=0.3)
        t0 = time.time()
        for ep in range(EPOCHS):
            net.train()
            perm = rs.permutation(len(A_tr))
            tot = 0.0
            for i in range(0, len(perm), BATCH):
                sel = perm[i:i + BATCH]
                xb = augment(A_tr[sel], rs) if ep < EPOCHS - 2 else A_tr[sel]
                yb = y_tr[sel]
                opt.zero_grad()
                loss = F.cross_entropy(net(xb), yb)
                loss.backward()
                opt.step()
                tot += float(loss) * len(sel)
            net.eval()
            with torch.no_grad():
                hp = net(A_ho).argmax(1)
                acc = float((hp == y_ho).float().mean())
            sched.step(acc)
            log(f"  m{m} ep{ep} loss={tot/len(A_tr):.4f} holdout={acc:.5f} "
                f"lr={opt.param_groups[0]['lr']:.2e} ({time.time()-t0:.0f}s)")
        with torch.no_grad():
            hold_preds.append(torch.softmax(net(A_ho), dim=1).detach().numpy())
            # no test-time augmentation: the holdout gate that decides SUBMIT_OK is measured
            # without TTA, so adding it here would make the number we judge by and the file we
            # ship come from different pipelines. The ensemble gain comes from the
            # augmentation during training plus the ensemble, both of which are measured.
            ens += torch.softmax(net(A_te), dim=1)
        torch.save(net.state_dict(), os.path.join(OUTD, f"digit_net_{m}.pt"))
    with torch.no_grad():
        # average the *probabilities*, not the hard labels: label-majority loses the information
        # the confident models carry and is what made the first draft's number meaningless
        hold_proba = np.stack(hold_preds).mean(axis=0)
        vote = hold_proba.argmax(axis=1)
        single = [float(np.mean(h.argmax(axis=1) == yho)) for h in np.stack(hold_preds)]
        ens_acc = float(np.mean(vote == yho))
        log(f"holdout per model = {[round(s, 5) for s in single]}")
        log(f"ENSEMBLE holdout (probability average of {NMODEL} nets) = {ens_acc:.5f}")
        pred = ens.argmax(1).numpy()
    sub = pd.DataFrame({"ImageId": np.arange(1, len(pred) + 1), "Label": pred})
    ok = (len(sub) == len(Xt)) and sub.Label.notna().all() and sub.ImageId.is_unique
    better = ens_acc > LIVE + MARGIN
    if ok:
        sub.to_csv(os.path.join(OUTD, "digit-recognizer.csv"), index=False)
    log(f"HOLDOUT_ACC={ens_acc:.5f} live={LIVE} struct_ok={ok} rows={len(sub)} "
        f"SUBMIT_OK={'yes' if (ok and better) else 'no'}")
    json.dump({"holdout": ens_acc, "live": LIVE, "rows": int(len(sub)),
               "submit_ok": bool(ok and better), "n_model": NMODEL, "epochs": EPOCHS},
              open(os.path.join(OUTD, "digit_run.json"), "w"), indent=1)
    log("DIGIT_DONE")


if __name__ == "__main__":
    main()
