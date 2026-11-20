"""
NPPE1-26T3-DLGenAI - from-scratch surface material / defect classifier.

Key ideas (all rules-compliant: no pretrained weights, no external data):
  * 5-fold stratified CV, 70 epochs per fold, AMP + channels_last
  * ResNet-18 with SE blocks, dual avg/max pooling, dropout + stochastic depth
  * Dihedral + photometric augmentation, mild Mixup, label smoothing
  * EMA weights, best-epoch checkpointing
  * Separate 2-way defect head + joint 20-way head
  * 8-view dihedral TTA
  * OOF-optimised condition-head fusion and per-material defect/no-defect bias
  * Submission can be built from whichever folds finished (timeout safe)

Usage:
    python train_v3.py            # full run (needs GPU)
    python train_v3.py --debug    # tiny CPU smoke test
"""

import argparse
import gc
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
class CFG:
    seed = 42
    img_size = 224
    num_classes = 20
    num_materials = 10

    n_folds = 5
    folds_to_train = [0, 1, 2, 3, 4]
    epochs = 80
    batch_size = 64
    lr = 1e-3
    min_lr = 1e-6
    weight_decay = 0.05
    warmup_epochs = 5
    label_smoothing = 0.1
    mixup_prob = 0.5
    mixup_alpha = 0.2
    ema_decay = 0.999
    dropout = 0.2
    drop_path = 0.05
    aux_cond_weight = 0.3
    grad_clip = 1.0
    num_workers = 4
    use_amp = True
    tta_views = 8
    # Wall-clock safety for the competition deadline.  When it is reached we
    # stop starting new folds / epochs, still run TTA on the current best model,
    # and the submission cell then ensembles whichever folds finished.
    time_budget_min = 170
    debug = False

    # runtime
    device = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------
def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def locate_data_dir():
    candidates = [
        Path("/kaggle/input/nppe-1-26-t-3-dl-gen-ai"),
        Path("/kaggle/input/competitions/nppe-1-26-t-3-dl-gen-ai"),
        Path("/kaggle/input/nppe1-26t3-dlgenai"),
        Path("./nppe-1-26-t-3-dl-gen-ai"),
        Path("../nppe-1-26-t-3-dl-gen-ai"),
        Path("."),
        Path(".."),
    ]
    for c in candidates:
        if (c / "train.csv").exists() and (c / "train").is_dir():
            return c.resolve()
    root = Path("/kaggle/input")
    if root.exists():
        for p in root.rglob("train.csv"):
            if (p.parent / "train").is_dir() and (p.parent / "test").is_dir():
                return p.parent.resolve()
    raise FileNotFoundError("Could not locate competition data directory")


def output_dir():
    p = Path("/kaggle/working")
    if p.exists():
        return p
    p = Path("working")
    p.mkdir(exist_ok=True)
    return p


def load_uint8_images(ids, folder, size):
    arr = np.empty((len(ids), size, size, 3), dtype=np.uint8)
    for i, img_id in enumerate(ids):
        with Image.open(folder / f"{img_id}.jpg") as im:
            im = im.convert("RGB")
            if im.size != (size, size):
                im = im.resize((size, size), Image.BILINEAR)
            arr[i] = np.asarray(im)
        if (i + 1) % 2000 == 0:
            print(f"    loaded {i + 1}/{len(ids)}", flush=True)
    return arr


# ----------------------------------------------------------------------------
# Augmentation
# ----------------------------------------------------------------------------
def dihedral(img):
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    k = random.randint(0, 3)
    if k == 1:
        img = img.transpose(Image.ROTATE_90)
    elif k == 2:
        img = img.transpose(Image.ROTATE_180)
    elif k == 3:
        img = img.transpose(Image.ROTATE_270)
    return img


def random_resized_crop(img, size, scale=(0.85, 1.0), ratio=(0.90, 1.10)):
    w, h = img.size
    area = w * h
    for _ in range(10):
        target = random.uniform(*scale) * area
        aspect = math.exp(random.uniform(math.log(ratio[0]), math.log(ratio[1])))
        cw = int(round(math.sqrt(target * aspect)))
        ch = int(round(math.sqrt(target / aspect)))
        if cw <= w and ch <= h:
            x0 = random.randint(0, w - cw)
            y0 = random.randint(0, h - ch)
            return img.crop((x0, y0, x0 + cw, y0 + ch)).resize(
                (size, size), Image.BILINEAR
            )
    return img.resize((size, size), Image.BILINEAR)


def photometric(img):
    if random.random() < 0.8:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.80, 1.20))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.80, 1.20))
        img = ImageEnhance.Color(img).enhance(random.uniform(0.80, 1.20))
    if random.random() < 0.20:
        img = ImageEnhance.Sharpness(img).enhance(random.uniform(0.60, 1.40))
    if random.random() < 0.08:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.9)))
    return img


class SurfaceDataset(Dataset):
    def __init__(self, images, labels, train, mean, std):
        self.images = images
        self.labels = labels
        self.train = train
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])
        if self.train:
            img = dihedral(img)
            img = random_resized_crop(img, CFG.img_size)
            img = photometric(img)
        else:
            if img.size != (CFG.img_size, CFG.img_size):
                img = img.resize((CFG.img_size, CFG.img_size), Image.BILINEAR)
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = (x - self.mean) / self.std
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
        if self.labels is None:
            return x, -1
        return x, int(self.labels[idx])


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p <= 0:
            return x
        keep = 1.0 - self.p
        mask = torch.empty(x.shape[0], 1, 1, 1, device=x.device, dtype=x.dtype)
        mask.bernoulli_(keep)
        return x * mask / keep


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_c, out_c, stride=1, drop_path=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c)
        self.downsample = None
        if stride != 1 or in_c != out_c:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.drop_path(out)
        return F.relu(out + identity, inplace=True)


def dual_pool(x):
    avg = F.adaptive_avg_pool2d(x, 1).flatten(1)
    mx = F.adaptive_max_pool2d(x, 1).flatten(1)
    return torch.cat([avg, mx], dim=1)


class SurfaceNet(nn.Module):
    def __init__(self, num_classes=20, dropout=0.2, drop_path=0.05):
        super().__init__()
        self.in_c = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(64, 2, 1, drop_path * 0.5)
        self.layer2 = self._make_layer(128, 2, 2, drop_path * 0.75)
        self.layer3 = self._make_layer(256, 2, 2, drop_path)
        self.layer4 = self._make_layer(512, 2, 2, drop_path)

        feat_dim = (256 + 512) * 2
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )
        # One defect logit per material: the condition boundary is allowed to
        # differ between glass, rubber, metal, textile, etc.
        self.cond_head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 10),
        )
        self._init_weights()

    def _make_layer(self, out_c, blocks, stride, drop_path):
        layers = [BasicBlock(self.in_c, out_c, stride, drop_path)]
        self.in_c = out_c
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_c, out_c, 1, drop_path))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.constant_(m.bn2.weight, 0.0)

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x)), inplace=True))
        x = self.layer1(x)
        x = self.layer2(x)
        f3 = self.layer3(x)
        f4 = self.layer4(f3)
        feat = torch.cat([dual_pool(f3), dual_pool(f4)], dim=1)
        return self.head(feat), self.cond_head(feat)


# ----------------------------------------------------------------------------
# Training helpers
# ----------------------------------------------------------------------------
def update_ema(ema, model, decay):
    with torch.no_grad():
        for e, p in zip(ema.parameters(), model.parameters()):
            e.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for e, b in zip(ema.buffers(), model.buffers()):
            e.copy_(b)


def mixup_ce(logits, y_a, y_b, lam, ls):
    return lam * F.cross_entropy(logits, y_a, label_smoothing=ls) + (
        1.0 - lam
    ) * F.cross_entropy(logits, y_b, label_smoothing=ls)


def mixup_cond_bce(clogits, y_a, y_b, lam):
    """BCE on the condition logit belonging to each sample's true material."""
    ar = torch.arange(clogits.size(0), device=clogits.device)
    la = clogits[ar, y_a // 2]
    lb = clogits[ar, y_b // 2]
    ta = (y_a % 2).float()
    tb = (y_b % 2).float()
    return lam * F.binary_cross_entropy_with_logits(la, ta) + (
        1.0 - lam
    ) * F.binary_cross_entropy_with_logits(lb, tb)


def mixup_prob_for_epoch(epoch):
    # Clean images early and during the final fine-tune phase; Mixup in the middle.
    if epoch < 4:
        return 0.0
    if epoch >= CFG.epochs - 10:
        return 0.0
    return CFG.mixup_prob


def train_one_epoch(model, ema, loader, optimizer, scaler, epoch):
    model.train()
    total_loss = 0.0
    n_seen = 0
    amp = CFG.use_amp and CFG.device == "cuda"
    mix_prob = mixup_prob_for_epoch(epoch)
    for x, y in loader:
        x = x.to(CFG.device, non_blocking=True)
        y = y.to(CFG.device, non_blocking=True)
        if CFG.device == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)

        optimizer.zero_grad(set_to_none=True)

        if random.random() < mix_prob:
            lam = float(np.random.beta(CFG.mixup_alpha, CFG.mixup_alpha))
            idx = torch.randperm(x.size(0), device=x.device)
            x = lam * x + (1.0 - lam) * x[idx]
            y2 = y[idx]
        else:
            lam = 1.0
            y2 = y

        with torch.autocast(device_type="cuda", enabled=amp):
            logits, clogits = model(x)
            loss = mixup_ce(logits, y, y2, lam, CFG.label_smoothing)
            loss = loss + CFG.aux_cond_weight * mixup_cond_bce(
                clogits, y, y2, lam
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        update_ema(ema, model, CFG.ema_decay)

        bs = x.size(0)
        total_loss += loss.item() * bs
        n_seen += bs
    return total_loss / max(n_seen, 1)


@torch.no_grad()
def predict_loader(model, loader, collect_y=True):
    model.eval()
    probs, cprobs, ys = [], [], []
    amp = CFG.use_amp and CFG.device == "cuda"
    for x, y in loader:
        x = x.to(CFG.device, non_blocking=True)
        if CFG.device == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type="cuda", enabled=amp):
            logits, clogits = model(x)
        probs.append(F.softmax(logits.float(), 1).cpu().numpy())
        cprobs.append(torch.sigmoid(clogits.float()).cpu().numpy())
        if collect_y:
            ys.append(y.numpy())
    p = np.concatenate(probs, 0)
    cp = np.concatenate(cprobs, 0)
    y = np.concatenate(ys, 0) if collect_y else None
    return p, cp, y


def _tta_views():
    return [
        ("id", lambda x: x),
        ("hflip", lambda x: x[:, :, ::-1, :]),
        ("vflip", lambda x: x[:, ::-1, :, :]),
        ("hvflip", lambda x: x[:, ::-1, ::-1, :]),
        ("rot90", lambda x: np.rot90(x, 1, axes=(1, 2))),
        ("rot90_hflip", lambda x: np.rot90(x, 1, axes=(1, 2))[:, :, ::-1, :]),
        ("rot180", lambda x: np.rot90(x, 2, axes=(1, 2))),
        ("rot270", lambda x: np.rot90(x, 3, axes=(1, 2))),
    ]


@torch.no_grad()
def predict_tta(model, images, mean, std, batch_size=64, n_views=8):
    model.eval()
    n = len(images)
    p_sum = np.zeros((n, CFG.num_classes), dtype=np.float32)
    c_sum = np.zeros((n, 10), dtype=np.float32)
    views = _tta_views()[:n_views]
    mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    amp = CFG.use_amp and CFG.device == "cuda"

    for name, fn in views:
        for start in range(0, n, batch_size):
            batch = np.ascontiguousarray(fn(images[start : start + batch_size]))
            x = batch.astype(np.float32) / 255.0
            x = (x - mean) / std
            x = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
            x = x.to(CFG.device, non_blocking=True)
            if CFG.device == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", enabled=amp):
                logits, clogits = model(x)
            p_sum[start : start + len(x)] += F.softmax(logits.float(), 1).cpu().numpy()
            c_sum[start : start + len(x)] += torch.sigmoid(clogits.float()).cpu().numpy()
    return p_sum / len(views), c_sum / len(views)


# ----------------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------------
def fuse_condition(p, cp, alpha):
    """cp is (N, 10) P(defect | material); p is (N, 20) joint probabilities."""
    p_mat = p.reshape(len(p), 10, 2).sum(-1)
    p_factor = np.stack([p_mat * cp, p_mat * (1.0 - cp)], axis=-1).reshape(
        len(p), CFG.num_classes
    )
    p_factor = p_factor / (p_factor.sum(1, keepdims=True) + 1e-12)
    q = p * np.power(p_factor + 1e-9, alpha)
    return q / q.sum(1, keepdims=True)


def score_with_bias(p, y, bias):
    logp = np.log(p + 1e-9)
    if bias is not None:
        logp = logp + bias[None, :]
    return f1_score(y, logp.argmax(1), average="macro")


def tune_pair_bias(p, y, iters=3):
    bias = np.zeros(CFG.num_classes, dtype=np.float64)
    best = score_with_bias(p, y, bias)
    grid = np.linspace(-0.8, 0.8, 33)
    for _ in range(iters):
        improved = False
        for m in range(CFG.num_materials):
            base = bias.copy()
            local_best = best
            local_t = 0.0
            for t in grid:
                b = base.copy()
                b[2 * m] = t
                b[2 * m + 1] = -t
                s = score_with_bias(p, y, b)
                if s > local_best + 1e-6:
                    local_best = s
                    local_t = t
            if local_best > best + 1e-6:
                bias[2 * m] = local_t
                bias[2 * m + 1] = -local_t
                best = local_best
                improved = True
        if not improved:
            break
    return bias, best


def tune_class_bias(p, y, init_bias, iters=2):
    bias = init_bias.copy()
    best = score_with_bias(p, y, bias)
    grid = np.linspace(-0.5, 0.5, 21)
    for _ in range(iters):
        improved = False
        for c in range(CFG.num_classes):
            base = bias.copy()
            cur = base[c]
            local_best = best
            local_v = cur
            for v in grid:
                b = base.copy()
                b[c] = v
                s = score_with_bias(p, y, b)
                if s > local_best + 1e-6:
                    local_best = s
                    local_v = v
            if local_best > best + 1e-6:
                bias[c] = local_v
                best = local_best
                improved = True
        if not improved:
            break
    return bias, best


def cross_val_calibration(p, y, folds, use_class_bias=True):
    raw, fused, pair, cls = [], [], [], []
    for f in range(CFG.n_folds):
        va = folds == f
        tr = ~va
        if tr.sum() == 0 or va.sum() == 0:
            continue
        b, _ = tune_pair_bias(p[tr], y[tr])
        raw.append(score_with_bias(p[va], y[va], np.zeros(CFG.num_classes)))
        pair.append(score_with_bias(p[va], y[va], b))
        if use_class_bias:
            b2, _ = tune_class_bias(p[tr], y[tr], b)
            cls.append(score_with_bias(p[va], y[va], b2))
    out = {
        "raw": float(np.mean(raw)),
        "pair": float(np.mean(pair)),
    }
    if use_class_bias and cls:
        out["pair+class"] = float(np.mean(cls))
    return out


def sinkhorn_match(p, target_counts, iters=250, tau=1.0):
    """Scale probabilities so column sums match known class counts.

    This is standard transductive prior matching.  It is only used when it
    improves the held-out OOF macro-F1.
    """
    logK = np.log(p + 1e-12) / tau
    logK -= logK.max(1, keepdims=True)
    K = np.exp(logK)
    v = np.ones(p.shape[1], dtype=np.float64)
    target = np.asarray(target_counts, dtype=np.float64)
    for _ in range(iters):
        u = 1.0 / (K @ v + 1e-12)
        v = target / (K.T @ u + 1e-12)
    return (u[:, None] * K) * v[None, :]


def tune_fusion(p, cp, y, folds):
    scores = {}
    for alpha in np.linspace(0.0, 1.0, 11):
        scores[round(float(alpha), 2)] = score_with_bias(fuse_condition(p, cp, alpha), y, None)
    # pick alpha by CV to avoid overfitting one parameter
    cv = {}
    for alpha in scores:
        vals = []
        for f in range(CFG.n_folds):
            va = folds == f
            if va.sum() == 0:
                continue
            vals.append(
                score_with_bias(fuse_condition(p[va], cp[va], alpha), y[va], None)
            )
        cv[alpha] = float(np.mean(vals))
    best_alpha = max(cv, key=cv.get)
    if cv[best_alpha] <= cv[0.0] + 1e-4:
        best_alpha = 0.0
    return float(best_alpha), scores, cv


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    CFG.debug = args.debug
    if CFG.debug:
        CFG.epochs = 1
        CFG.n_folds = 2
        CFG.folds_to_train = [0]
        CFG.img_size = 128
        CFG.batch_size = 16
        CFG.num_workers = 0
        CFG.tta_views = 2
        CFG.warmup_epochs = 0
        CFG.use_amp = False

    seed_everything(CFG.seed)
    t_start = time.time()
    print(f"Device: {CFG.device}")
    if CFG.device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    DATA = locate_data_dir()
    OUT = output_dir()
    CKPT = OUT / ("checkpoints_debug" if CFG.debug else "checkpoints")
    CKPT.mkdir(parents=True, exist_ok=True)
    print(f"Data: {DATA}\nOutput: {OUT}")

    train_df = pd.read_csv(DATA / "train.csv")
    test_df = pd.read_csv(DATA / "test.csv")
    classes_df = pd.read_csv(DATA / "classes.csv")

    if CFG.debug:
        # stratified small subset
        train_df = (
            train_df.groupby("label", group_keys=False)
            .apply(lambda d: d.sample(n=min(len(d), 25), random_state=0))
            .reset_index(drop=True)
        )
        test_df = test_df.iloc[:80].reset_index(drop=True)
        print(f"DEBUG train={len(train_df)} test={len(test_df)}")

    train_ids = train_df["id"].tolist()
    test_ids = test_df["id"].tolist()
    y_all = train_df["label"].values.astype(np.int64)

    print("Loading train images into RAM...")
    X_train = load_uint8_images(train_ids, DATA / "train", CFG.img_size)
    print("Loading test images into RAM...")
    X_test = load_uint8_images(test_ids, DATA / "test", CFG.img_size)
    print(f"Train array {X_train.shape} {X_train.nbytes/1e9:.2f} GB")

    # dataset mean/std
    sample = X_train[:: max(1, len(X_train) // 1000)].astype(np.float32) / 255.0
    mean = sample.reshape(-1, 3).mean(0).tolist()
    std = sample.reshape(-1, 3).std(0).tolist()
    print("mean", np.round(mean, 4).tolist(), "std", np.round(std, 4).tolist())

    # folds
    skf = StratifiedKFold(n_splits=CFG.n_folds, shuffle=True, random_state=CFG.seed)
    folds = np.full(len(train_df), -1, dtype=np.int64)
    for f, (_, va) in enumerate(skf.split(np.zeros(len(train_df)), y_all)):
        folds[va] = f
    train_df["fold"] = folds
    for f in range(CFG.n_folds):
        print(f"fold {f}: {(folds==f).sum()} val samples")

    oof_p = np.zeros((len(train_df), CFG.num_classes), dtype=np.float32)
    oof_cp = np.zeros((len(train_df), 10), dtype=np.float32)
    test_p_sum = np.zeros((len(test_df), CFG.num_classes), dtype=np.float32)
    test_cp_sum = np.zeros((len(test_df), 10), dtype=np.float32)
    done_folds = []

    t_start = time.time()
    budget_s = CFG.time_budget_min * 60

    for fold in CFG.folds_to_train:
        if time.time() - t_start > budget_s:
            print(f"Time budget ({CFG.time_budget_min} min) reached - skipping remaining folds.")
            break
        t_fold = time.time()
        va_idx = np.where(folds == fold)[0]
        tr_idx = np.where(folds != fold)[0]

        npz_path = CKPT / f"fold_{fold}.npz"
        if npz_path.exists():
            z = np.load(npz_path)
            oof_p[va_idx] = z["val_p"]
            oof_cp[va_idx] = z["val_cp"]
            test_p_sum += z["test_p"]
            test_cp_sum += z["test_cp"]
            done_folds.append(fold)
            print(f"[fold {fold}] loaded existing predictions, f1={float(z['f1']):.4f}")
            continue

        print(f"\n{'='*70}\nFOLD {fold+1}/{CFG.n_folds}  train={len(tr_idx)} val={len(va_idx)}\n{'='*70}")
        tr_ds = SurfaceDataset(X_train[tr_idx], y_all[tr_idx], True, mean, std)
        va_ds = SurfaceDataset(X_train[va_idx], y_all[va_idx], False, mean, std)
        tr_loader = DataLoader(
            tr_ds,
            batch_size=CFG.batch_size,
            shuffle=True,
            num_workers=CFG.num_workers,
            pin_memory=CFG.device == "cuda",
            drop_last=True,
            persistent_workers=CFG.num_workers > 0,
            prefetch_factor=4 if CFG.num_workers > 0 else None,
        )
        va_loader = DataLoader(
            va_ds,
            batch_size=CFG.batch_size,
            shuffle=False,
            num_workers=CFG.num_workers,
            pin_memory=CFG.device == "cuda",
            persistent_workers=CFG.num_workers > 0,
            prefetch_factor=4 if CFG.num_workers > 0 else None,
        )

        model = SurfaceNet(CFG.num_classes, CFG.dropout, CFG.drop_path).to(CFG.device)
        if CFG.device == "cuda":
            model = model.to(memory_format=torch.channels_last)
        ema = SurfaceNet(CFG.num_classes, CFG.dropout, CFG.drop_path).to(CFG.device)
        ema.load_state_dict(model.state_dict())
        ema.eval()
        for p in ema.parameters():
            p.requires_grad_(False)

        n_params = sum(p.numel() for p in model.parameters())
        print(f"params: {n_params/1e6:.2f}M")

        optimizer = AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)

        def lr_lambda(ep):
            if ep < CFG.warmup_epochs:
                return float(ep + 1) / max(1, CFG.warmup_epochs)
            progress = float(ep - CFG.warmup_epochs) / max(1, CFG.epochs - CFG.warmup_epochs)
            return max(CFG.min_lr / CFG.lr, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = LambdaLR(optimizer, lr_lambda)
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=CFG.use_amp and CFG.device == "cuda")
        except TypeError:
            scaler = torch.cuda.amp.GradScaler(enabled=CFG.use_amp and CFG.device == "cuda")

        best_f1 = -1.0
        best_state = None
        best_kind = "ema"
        history = []
        for epoch in range(CFG.epochs):
            if epoch >= 10 and time.time() - t_start > budget_s:
                print(
                    f"Time budget reached at epoch {epoch+1}; "
                    f"finishing fold {fold} with the best checkpoint so far."
                )
                break
            t0 = time.time()
            tr_loss = train_one_epoch(model, ema, tr_loader, optimizer, scaler, epoch)
            p_val, cp_val, y_val = predict_loader(ema, va_loader)
            f1 = f1_score(y_val, p_val.argmax(1), average="macro")
            scheduler.step()
            history.append({"epoch": epoch + 1, "loss": tr_loss, "f1": f1})
            marker = ""
            if f1 > best_f1:
                best_f1 = f1
                best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
                best_kind = "ema"
                marker = " *"
            print(
                f"fold {fold} ep {epoch+1:02d}/{CFG.epochs} "
                f"loss {tr_loss:.4f} val_f1 {f1:.4f} "
                f"lr {optimizer.param_groups[0]['lr']:.2e} "
                f"time {time.time()-t0:.1f}s{marker}",
                flush=True,
            )

        # compare final raw model once
        p_val, cp_val, y_val = predict_loader(model, va_loader)
        raw_f1 = f1_score(y_val, p_val.argmax(1), average="macro")
        if raw_f1 > best_f1:
            print(f"fold {fold}: raw final f1 {raw_f1:.4f} beats ema {best_f1:.4f}")
            best_f1 = raw_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_kind = "raw"

        torch.save(best_state, CKPT / f"best_fold_{fold}.pt")
        model.load_state_dict(best_state)
        if CFG.device == "cuda":
            model = model.to(memory_format=torch.channels_last)

        print(f"fold {fold}: TTA validation/test prediction ({best_kind}, f1 {best_f1:.4f})")
        val_p, val_cp = predict_tta(
            model, X_train[va_idx], mean, std, CFG.batch_size, CFG.tta_views
        )
        test_p, test_cp = predict_tta(
            model, X_test, mean, std, CFG.batch_size, CFG.tta_views
        )
        tta_f1 = f1_score(y_val, val_p.argmax(1), average="macro")
        print(f"fold {fold}: TTA val f1 {tta_f1:.4f}")

        oof_p[va_idx] = val_p
        oof_cp[va_idx] = val_cp
        test_p_sum += test_p
        test_cp_sum += test_cp
        done_folds.append(fold)
        np.savez_compressed(
            npz_path,
            val_p=val_p,
            val_cp=val_cp,
            test_p=test_p,
            test_cp=test_cp,
            f1=np.float32(best_f1),
        )
        pd.DataFrame(history).to_csv(CKPT / f"history_fold_{fold}.csv", index=False)
        print(f"fold {fold} done in {(time.time()-t_fold)/60:.1f} min")

        del model, ema, optimizer, scheduler, scaler, tr_loader, va_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not done_folds:
        print("No folds finished; nothing to submit.")
        return

    n_done = len(done_folds)
    test_p = test_p_sum / n_done
    test_cp = test_cp_sum / n_done
    mask_done = np.isin(folds, done_folds)
    p_cal = oof_p[mask_done]
    cp_cal = oof_cp[mask_done]
    y_cal = y_all[mask_done]
    folds_cal = folds[mask_done]

    print(f"\n{'='*70}\nOOF EVALUATION over {n_done} folds ({len(y_cal)} samples)\n{'='*70}")
    raw = score_with_bias(p_cal, y_cal, None)
    print(f"raw OOF macro-F1: {raw:.4f}")

    best_alpha, scores, cv_scores = tune_fusion(p_cal, cp_cal, y_cal, folds_cal)
    print(f"condition-head fusion alpha={best_alpha:.2f}  val={scores.get(best_alpha, 0):.4f}")
    p_fused = fuse_condition(p_cal, cp_cal, best_alpha)
    fused = score_with_bias(p_fused, y_cal, None)
    print(f"fused OOF macro-F1: {fused:.4f}")

    cv = cross_val_calibration(p_fused, y_cal, folds_cal)
    print("5-fold CV calibration estimates:", {k: round(v, 4) for k, v in cv.items()})

    pair_bias, pair_fit = tune_pair_bias(p_fused, y_cal)
    print(f"pair-bias full-OOF fit: {pair_fit:.4f}")
    cls_bias, cls_fit = tune_class_bias(p_fused, y_cal, pair_bias)
    print(f"pair+class-bias full-OOF fit: {cls_fit:.4f}")

    # CV-gated, shrunk calibration.  The test prediction is a 5-model TTA
    # ensemble, so it is better calibrated than the single-model OOF predictions;
    # shrinking avoids over-correcting it.
    use_class = cv.get("pair+class", 0) > max(cv["raw"], cv["pair"]) + 0.003
    use_pair = (not use_class) and cv["pair"] > cv["raw"] + 0.002
    if use_class:
        final_bias = cls_bias * 0.60
        cal_name = "pair+class"
    elif use_pair:
        final_bias = pair_bias * 0.80
        cal_name = "pair"
    else:
        final_bias = np.zeros(CFG.num_classes)
        cal_name = "none"
    print(f"calibration selected: {cal_name} (CV gated)")

    pred_oof = (
        np.log(p_fused + 1e-9) + final_bias[None, :]
    ).argmax(1)
    final_oof = f1_score(y_cal, pred_oof, average="macro")
    print(f"final OOF macro-F1 (bias calibration): {final_oof:.4f}")

    # Transductive prior matching.  The train split is a stratified 75% sample,
    # so the 3,325 test images have approximately the same class proportions.
    # Gate it on OOF so it is only used when it actually helps.
    oof_counts = np.bincount(y_cal, minlength=CFG.num_classes)
    q_oof = sinkhorn_match(p_fused, oof_counts)
    f1_sink = f1_score(y_cal, q_oof.argmax(1), average="macro")
    use_sinkhorn = f1_sink > final_oof + 0.002
    print(f"Sinkhorn OOF macro-F1: {f1_sink:.4f} (use={use_sinkhorn})")

    names = (
        classes_df.sort_values("label")["class_name"].tolist()
        if "class_name" in classes_df
        else [str(i) for i in range(CFG.num_classes)]
    )
    print(
        classification_report(
            y_cal, pred_oof, target_names=names, digits=4, zero_division=0
        )
    )

    # test prediction
    p_test = fuse_condition(test_p, test_cp, best_alpha)
    if use_sinkhorn:
        train_counts = np.bincount(y_all, minlength=CFG.num_classes).astype(np.float64)
        target_counts = train_counts * (len(test_df) / len(train_df))
        q_test = sinkhorn_match(p_test, target_counts)
        test_pred = q_test.argmax(1)
        print("test post-processing: Sinkhorn prior matching")
    else:
        logp = np.log(p_test + 1e-9) + final_bias[None, :]
        test_pred = logp.argmax(1)
        print("test post-processing: bias calibration")

    sub = pd.DataFrame({"id": test_df["id"], "label": test_pred.astype(int)})
    sub_path = OUT / "submission.csv"
    sub.to_csv(sub_path, index=False)
    print(f"\nSaved {sub_path}  rows={len(sub)}  unique_ids={sub['id'].nunique()}")
    print("predicted class counts:")
    print(sub["label"].value_counts().sort_index().to_string())

    # save artifacts for later analysis / blending
    np.savez_compressed(
        OUT / "oof_arrays.npz",
        oof_p=oof_p,
        oof_cp=oof_cp,
        y=y_all,
        folds=folds,
        test_p=test_p,
        test_cp=test_cp,
        done_folds=np.array(done_folds),
        best_alpha=np.float32(best_alpha),
        bias=final_bias,
    )
    print(f"total time: {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()
