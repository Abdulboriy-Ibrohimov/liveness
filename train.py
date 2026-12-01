"""Transfer learning for REAL/FAKE liveness with a person-wise split.

  python train.py --data data/crops --test ali veli --val sara
Without --test/--val, persons are split randomly (2 test, 2 val if enough people).
"""
import argparse
import glob
import json
import os
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision import transforms as T

from common import FAKE_TYPES, IMG, MEAN, STD

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/crops")
ap.add_argument("--test", nargs="*")
ap.add_argument("--val", nargs="*")
ap.add_argument("--epochs1", type=int, default=3, help="head only (backbone frozen)")
ap.add_argument("--epochs2", type=int, default=6, help="head + last blocks")
ap.add_argument("--unfreeze_from", type=int, default=9, help="features[i:] are fine-tuned in stage 2")
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--fa_weight", type=float, default=3.0, help="cost of a false accept vs a false reject")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="model.pt")
args = ap.parse_args()
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def scan(root):
    items = []
    for p in sorted(os.listdir(root)):
        for c in ["real"] + FAKE_TYPES:
            for f in glob.glob(os.path.join(root, p, c, "*.jpg")):
                items.append((f, 1 if c == "real" else 0, p, c))
    return items


items = scan(args.data)
persons = sorted({i[2] for i in items})
print(f"{len(items)} crops, {len(persons)} people: {persons}")
if args.test is None or args.val is None:
    rng = random.Random(args.seed)
    ps = persons[:]
    rng.shuffle(ps)
    n_test = 2 if len(ps) >= 6 else 1
    n_val = 2 if len(ps) >= 6 else 1
    args.test = ps[:n_test]
    args.val = ps[n_test:n_test + n_val]
train_p = [p for p in persons if p not in args.test + args.val]
assert train_p and args.val and args.test, "need at least 3 people (train/val/test)"
print("train people:", train_p, "| val:", args.val, "| test:", args.test)
split = {k: [i for i in items if i[2] in v] for k, v in
         dict(train=train_p, val=args.val, test=args.test).items()}
for k, v in split.items():
    ys = [i[1] for i in v]
    print(f"{k}: {len(v)} crops ({sum(ys)} real, {len(ys) - sum(ys)} fake)")
json.dump({"train": train_p, "val": args.val, "test": args.test}, open("split.json", "w"), indent=1)


class DS(Dataset):
    def __init__(self, its, train):
        self.its = its
        norm = [T.ToTensor(), T.Normalize(MEAN, STD)]
        if train:
            aug = [T.ToPILImage(), T.RandomResizedCrop(IMG, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
                   T.RandomHorizontalFlip(), T.ColorJitter(0.3, 0.3, 0.3, 0.03), T.RandomRotation(8)]
        else:
            aug = [T.ToPILImage()]
        self.tf = T.Compose(aug + norm)

    def __len__(self):
        return len(self.its)

    def __getitem__(self, i):
        f, y, _, _ = self.its[i]
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        return self.tf(img), y


def loader(its, train):
    return DataLoader(DS(its, train), batch_size=args.bs, shuffle=train, num_workers=0)


model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)   # new REAL/FAKE head
model.to(dev)
NF = len(model.features)


def set_trainable(from_block):
    """Freeze features[:from_block]; classifier is always trainable."""
    for p in model.features.parameters():
        p.requires_grad = False
    for i in range(from_block, NF):
        for p in model.features[i].parameters():
            p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True


def set_mode(from_block):
    model.train()
    for i in range(min(from_block, NF)):
        model.features[i].eval()          # frozen blocks keep their BatchNorm statistics


@torch.no_grad()
def predict(its):
    model.eval()
    ps = []
    for x, _ in loader(its, False):
        ps.append(torch.softmax(model(x.to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(ps), np.array([i[1] for i in its])


def metrics(p, y, thr):
    pred = (p >= thr).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum())
    fa = int(((pred == 1) & (y == 0)).sum())
    fr = int(((pred == 0) & (y == 1)).sum())
    tp = int(((pred == 1) & (y == 1)).sum())
    return dict(tn=tn, fa=fa, fr=fr, tp=tp,
                apcer=fa / max(1, fa + tn),      # fakes accepted as real
                bpcer=fr / max(1, fr + tp))      # real people rejected as fake


def best_threshold(p, y):
    """Lowest weighted cost; on ties take the MIDDLE of all best thresholds (not the edge)."""
    ts = np.linspace(0.05, 0.95, 91)
    costs = np.array([args.fa_weight * metrics(p, y, t)["apcer"] + metrics(p, y, t)["bpcer"] for t in ts])
    ok = ts[costs <= costs.min() + 1e-9]
    return float(costs.min()), float(np.median(ok))


cnt = np.bincount([i[1] for i in split["train"]], minlength=2)
w = torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)
lossf = nn.CrossEntropyLoss(weight=w)
train_dl = loader(split["train"], True)
best_state, best_cost = None, 1e9

for stage, (epochs, from_block, lr) in enumerate(
        [(args.epochs1, NF, 1e-3), (args.epochs2, args.unfreeze_from, 1e-4)], 1):
    set_trainable(from_block)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    print(f"\n=== stage {stage}: frozen features[:{from_block}], lr={lr} ===")
    for ep in range(epochs):
        set_mode(from_block)
        tot = 0.0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        pv, yv = predict(split["val"])
        cost, thr = best_threshold(pv, yv)
        m = metrics(pv, yv, thr)
        print(f"stage{stage} ep{ep + 1} loss {tot / len(split['train']):.4f} | val thr {thr:.2f} "
              f"APCER {m['apcer']:.3f} BPCER {m['bpcer']:.3f} cost {cost:.3f}")
        if cost <= best_cost:          # on a tie keep the LATER (more trained) epoch
            best_cost = cost
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
pv, yv = predict(split["val"])
_, thr = best_threshold(pv, yv)
print(f"\nChosen threshold (from VAL, fa_weight={args.fa_weight}): {thr:.2f}")
torch.save({"state_dict": best_state, "thr": thr}, args.out)

pt, yt = predict(split["test"])
res = {"threshold": thr, "test_people": args.test, "overall": metrics(pt, yt, thr),
       "at_0.5": metrics(pt, yt, 0.5), "per_fake_type": {}}
types = np.array([i[3] for i in split["test"]])
for ft in FAKE_TYPES:
    mask = types == ft
    if mask.any():
        res["per_fake_type"][ft] = float((pt[mask] >= thr).mean())   # share accepted as real
m = res["overall"]
print("\nTEST (held-out people)")
print(f"confusion  [rows=truth, cols=pred]  fake: {m['tn']} {m['fa']} | real: {m['fr']} {m['tp']}")
print(f"fakes accepted as real: {m['apcer']:.3%} | real rejected as fake: {m['bpcer']:.3%}")
print("accepted-as-real per fake type:", res["per_fake_type"])
json.dump(res, open("results.json", "w"), indent=1)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array([[m["tn"], m["fa"]], [m["fr"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["pred FAKE", "pred REAL"])
    ax.set_yticks([0, 1], ["true FAKE", "true REAL"])
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=200)
except Exception as e:
    print("plot skipped:", e)

# worst test errors, for the 'what fools it' section
bad = np.argsort(-np.where(yt == 0, pt, 1 - pt))[:12]
os.makedirs("failures", exist_ok=True)
for k, i in enumerate(bad):
    f, y, person, c = split["test"][i]
    cv2.imwrite(f"failures/{k:02d}_{c}_{person}_p{pt[i]:.2f}.jpg", cv2.imread(f))
print("worst test errors saved in failures/ (keep private, do not commit)")