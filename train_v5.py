"""NPPE1-26T3-DLGenAI v5 - object-grouped, MoCo-pretrained from-scratch solution.

Why v5
------
v4's random-fold OOF (0.534) collapsed to 0.407 LB because the official split is
grouped by object/near-duplicate clusters: random CV lets other photos of the same
physical object leak into validation, while TEST objects are unseen. v5 fixes this:

1. Object-grouped CV: cluster train images by colour/layout/texture similarity and
   keep each cluster in one fold, so validation measures generalisation to unseen
   objects like the real test set.
2. MoCo v2 self-supervised pretraining from random init on the competition images
   only (train+test, no labels, no external weights/data). This bridges the
   representation gap on unfamiliar glass/rubber/metal/plastic objects.
3. Short, regularised fine-tuning (55 epochs, EMA + SWA, fixed schedule, no
   best-epoch cherry-picking) with defect-preserving augmentation.
4. Model-generated transductive pseudo-label refinement on test (no manual labels).
5. TTA ensemble + material-consistency smoothing inside test near-duplicate groups.

Rules: every network is initialised from scratch and trained only on the competition
Data tab. No pretrained weights, no external data, no manual labelling.
"""
import os, sys, gc, math, time, random, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception:
    StratifiedGroupKFold = None
from sklearn.metrics import f1_score, classification_report
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

warnings.filterwarnings("ignore")

# ===== CELL 1 =====
class CFG:
    # --- bookkeeping -------------------------------------------------------
    run_tag = "v5_ssl"
    seed = 42
    debug = False

    # --- data & CV ---------------------------------------------------------
    img_size = 224
    n_classes = 20
    n_mats = 10
    n_folds = 5
    folds_to_train = [0, 1, 2, 3, 4]
    group_thresh = 0.970        # cosine threshold for object/near-duplicate groups
    group_raise_if_frac = 0.18  # raise threshold if one cluster exceeds this fraction

    # --- model -------------------------------------------------------------
    models = ["seresnet34"]
    dropout = 0.30
    drop_path = 0.15

    # --- MoCo v2 self-supervised pretraining (competition images only) -----
    use_ssl = True
    ssl_epochs = 80
    ssl_batch_size = 128
    ssl_img_size = 192
    ssl_lr = 1.0e-3
    ssl_wd = 0.05
    ssl_temp = 0.20
    ssl_queue = 4096
    ssl_momentum = 0.999
    ssl_warmup = 6
    ssl_budget_min = 105       # hard cap for the SSL stage

    # --- supervised fine-tuning -------------------------------------------
    epochs = 55
    batch_size = 64
    lr = 1.0e-3                 # head LR; encoder uses lr * enc_lr_scale
    enc_lr_scale = 0.30
    min_lr = 1e-6
    weight_decay = 0.05         # applied only to weight tensors (ndim >= 2)
    warmup_epochs = 4
    label_smoothing = 0.08
    mix_prob = 0.25             # gentle MixUp only (no CutMix) in middle phase
    mixup_alpha = 0.25
    clean_head = 5              # first N epochs clean so edge/defect filters lock fast
    clean_tail = 10             # last N epochs clean for sharp BN & boundaries
    ema_decay = 0.997           # smooth ~2-3 epoch EMA tracking cosine schedule
    swa_last = 5                # average the last N raw-EMA snapshots
    aux_mat = 0.25
    aux_cond = 0.35
    aux_joint_hier = 0.20       # material + within-material loss on joint logits
    grad_clip = 1.0

    # --- inference & transductive pseudo-labeling --------------------------
    tta_views = 8
    use_pseudo = True
    pseudo_epochs = 6
    pseudo_lr_scale = 0.12
    pseudo_weight = 0.30
    pseudo_conf_min = 0.60
    pseudo_temp = 0.70
    test_smooth = True          # material-prob consistency inside test near-dup groups

    # --- wall-clock safety (minutes; leaves >=1h buffer before the 5pm deadline) ---
    time_budget_min = 350

    device = "cuda" if torch.cuda.is_available() else "cpu"

if os.environ.get("NPPE_DEBUG", "0") == "1":
    CFG.debug = True

if CFG.debug:
    CFG.img_size = 96
    CFG.epochs = 2
    CFG.n_folds = 2
    CFG.folds_to_train = [0, 1]
    CFG.models = ["seresnet34"]
    CFG.batch_size = 16
    CFG.tta_views = 2
    CFG.warmup_epochs = 1
    CFG.clean_head = 0
    CFG.clean_tail = 1
    CFG.ssl_epochs = 2
    CFG.ssl_batch_size = 24
    CFG.ssl_img_size = 96
    CFG.ssl_queue = 128
    CFG.ssl_warmup = 1
    CFG.ssl_budget_min = 8
    CFG.pseudo_epochs = 1
    CFG.pseudo_conf_min = 0.0
    CFG.swa_last = 2
    CFG.time_budget_min = 40
    CFG.run_tag = "v5debug_ssl"


def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


seed_everything(CFG.seed)
T_START = time.time()


def elapsed_min():
    return (time.time() - T_START) / 60.0


print("device:", CFG.device, "| debug:", CFG.debug, "| run_tag:", CFG.run_tag)
if CFG.device == "cuda":
    for g in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(g)
        print(f"gpu[{g}]: {props.name} ({props.total_memory / 1e9:.1f} GB)")

# ===== CELL 2 =====
def locate_data_dir():
    cands = [
        Path("/kaggle/input/nppe-1-26-t-3-dl-gen-ai"),
        Path("/kaggle/input/competitions/nppe-1-26-t-3-dl-gen-ai"),
        Path("/kaggle/input/nppe1-26t3-dlgenai"),
        Path("./nppe-1-26-t-3-dl-gen-ai"),
        Path("../nppe-1-26-t-3-dl-gen-ai"),
    ]
    for c in cands:
        if (c / "train.csv").exists() and (c / "train").is_dir():
            return c.resolve()
    ki = Path("/kaggle/input")
    if ki.exists():
        for p in ki.rglob("train.csv"):
            if (p.parent / "train").is_dir() and (p.parent / "test").is_dir():
                return p.parent.resolve()
    raise FileNotFoundError("competition data directory not found")


def out_dir():
    p = Path("/kaggle/working")
    if p.exists():
        return p
    p = Path("working")
    p.mkdir(exist_ok=True)
    return p


DATA = locate_data_dir()
OUT = out_dir()
RUN = OUT / CFG.run_tag
CKPT = RUN / "checkpoints"
CKPT.mkdir(parents=True, exist_ok=True)

train_df = pd.read_csv(DATA / "train.csv")
test_df = pd.read_csv(DATA / "test.csv")
classes_df = pd.read_csv(DATA / "classes.csv")

if CFG.debug:
    train_df = (train_df.groupby("label", group_keys=False)
                .apply(lambda d: d.sample(n=min(len(d), 4), random_state=0))
                .reset_index(drop=True))
    test_df = test_df.iloc[:32].reset_index(drop=True)

y_all = train_df["label"].values.astype(np.int64)
print(f"train {len(train_df)}  test {len(test_df)}  classes {len(classes_df)}")
print("class counts:", np.bincount(y_all, minlength=20).tolist())
print("run dir:", RUN)

# verify mathematical label mapping: 2*m + 0 = defect, 2*m + 1 = no_defect
for _, r in classes_df.iterrows():
    if r["condition"] == "defect":
        assert int(r["label"]) % 2 == 0, f"unexpected defect parity: {r}"
    else:
        assert int(r["label"]) % 2 == 1, f"unexpected no_defect parity: {r}"

# Folds are built after images are loaded (object-grouped, not random).

# ===== CELL 3 =====
def load_uint8_nchw(ids, folder, size):
    """Load RGB JPEGs directly into contiguous NCHW uint8 memory."""
    arr = np.empty((len(ids), 3, size, size), dtype=np.uint8)
    for i, sid in enumerate(ids):
        with Image.open(folder / f"{sid}.jpg") as im:
            im = im.convert("RGB")
            if im.size != (size, size):
                im = im.resize((size, size), Image.BILINEAR)
            arr[i] = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
        if (i + 1) % 3000 == 0:
            print("  loaded", i + 1, "/", len(ids), flush=True)
    return arr


t0 = time.time()
print("loading train ...", flush=True)
X_train_np = load_uint8_nchw(train_df["id"].tolist(), DATA / "train", CFG.img_size)
print("loading test ...", flush=True)
X_test_np = load_uint8_nchw(test_df["id"].tolist(), DATA / "test", CFG.img_size)
print(f"loaded in {time.time()-t0:.1f}s | train {X_train_np.shape} | test {X_test_np.shape}")

# Exact float64 dataset mean/std (avoids float32 mantissa saturation)
s1 = np.zeros(3, dtype=np.float64)
s2 = np.zeros(3, dtype=np.float64)
npix = 0
for s in range(0, len(X_train_np), 512):
    chunk = X_train_np[s:s + 512].astype(np.float64) / 255.0
    s1 += chunk.sum(axis=(0, 2, 3))
    s2 += (chunk * chunk).sum(axis=(0, 2, 3))
    npix += chunk.shape[0] * chunk.shape[2] * chunk.shape[3]
_mean = (s1 / npix).astype(np.float32)
_std = np.sqrt(np.maximum(s2 / npix - (s1 / npix) ** 2, 1e-12)).astype(np.float32)
MEAN, STD = _mean.tolist(), _std.tolist()
print("mean (float64):", np.round(MEAN, 4).tolist(), "std:", np.round(STD, 4).tolist())
np.savez(RUN / "norm.npz", mean=_mean, std=_std)


# ---------- Object-grouped folds (avoid same-object leakage) ----------
def thumb_feats(arr, size=32):
    """L2-normalised 32x32 colour/layout descriptor for object grouping."""
    out = np.empty((len(arr), 3 * size * size), dtype=np.float32)
    for s in range(0, len(arr), 1024):
        x = torch.from_numpy(arr[s:s + 1024]).float().div_(255.0)
        t = F.adaptive_avg_pool2d(x, (size, size)).numpy().reshape(-1, 3 * size * size)
        out[s:s + 1024] = t
    out /= (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
    return out


def near_dup_groups(F, thresh, max_frac=None):
    """Connected components of the cosine>=thresh graph (chunked, memory-safe)."""
    n = len(F)
    rows, cols = [], []
    for s in range(0, n, 1500):
        S = F[s:s + 1500] @ F.T
        ii, jj = np.where(S >= thresh)
        ii = ii + s
        keep = ii < jj
        rows.append(ii[keep]); cols.append(jj[keep])
    r = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    c = np.concatenate(cols) if cols else np.zeros(0, np.int64)
    A = csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(n, n))
    ncomp, lab = connected_components(A, directed=False)
    if max_frac is not None:
        sizes = np.bincount(lab)
        if sizes.max() > max_frac * n:
            return None, ncomp, sizes.max()
    return lab, ncomp, np.bincount(lab).max()


print("\nbuilding object clusters for grouped CV ...", flush=True)
Ftr32 = thumb_feats(X_train_np)
Fte32 = thumb_feats(X_test_np)
np.save(RUN / "feat32_train.npy", Ftr32)
np.save(RUN / "feat32_test.npy", Fte32)

if CFG.debug:
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=CFG.n_folds, shuffle=True, random_state=CFG.seed)
    folds = np.full(len(train_df), -1, dtype=np.int64)
    for f, (_, va) in enumerate(skf.split(np.zeros(len(train_df)), y_all)):
        folds[va] = f
    groups = np.arange(len(train_df))
    test_groups = np.arange(len(test_df))
else:
    gt = CFG.group_thresh
    lab = None
    for _ in range(6):
        lab, ncomp, mx = near_dup_groups(Ftr32, gt, max_frac=CFG.group_raise_if_frac)
        if lab is not None:
            break
        print(f"  cluster too large at thresh {gt:.3f} (max {mx}); raising")
        gt += 0.005
    groups = lab
    sizes = np.bincount(groups)
    print(f"object groups: {len(sizes)} clusters | multi-image clusters {int((sizes>1).sum())} "
          f"| images in multi {int(sizes[sizes>1].sum())} ({sizes[sizes>1].sum()/len(train_df):.1%}) "
          f"| max {int(sizes.max())} | thresh {gt:.3f}")
    folds = np.full(len(train_df), -1, dtype=np.int64)
    if StratifiedGroupKFold is not None:
        sgkf = StratifiedGroupKFold(n_splits=CFG.n_folds, shuffle=True, random_state=CFG.seed)
        splits = list(sgkf.split(np.zeros(len(train_df)), y_all, groups))
    else:
        from sklearn.model_selection import GroupKFold
        splits = list(GroupKFold(n_splits=CFG.n_folds).split(np.zeros(len(train_df)), y_all, groups))
    for f, (_, va) in enumerate(splits):
        folds[va] = f
    # test-side groups for label-free material consistency smoothing
    lab_te, _, mx_te = near_dup_groups(Fte32, 0.985)
    test_groups = lab_te
    sz_te = np.bincount(test_groups)
    print(f"test groups @0.985: multi {int((sz_te>1).sum())} covering {int(sz_te[sz_te>1].sum())} images | max {int(sz_te.max())}")

np.save(CKPT / "folds.npy", folds)
np.save(CKPT / "groups.npy", groups)
np.save(CKPT / "test_groups.npy", test_groups)
print("fold sizes:", [int((folds == f).sum()) for f in range(CFG.n_folds)])
assert (folds >= 0).all()

X_train_t = torch.from_numpy(X_train_np)
X_test_t = torch.from_numpy(X_test_np)
y_all_t = torch.from_numpy(y_all)

DATA_DEV = "cpu"
if CFG.device == "cuda":
    free_gb = torch.cuda.mem_get_info(0)[0] / 1e9
    if free_gb > 6.0 and X_train_t.nbytes / 1e9 < 3.0:
        X_train_t = X_train_t.to("cuda", non_blocking=False)
        y_all_t = y_all_t.to("cuda", non_blocking=False)
        DATA_DEV = "cuda"
        print(f"X_train cached on GPU VRAM ({X_train_t.nbytes/1e9:.2f} GB, free {torch.cuda.mem_get_info(0)[0]/1e9:.1f} GB)")
    else:
        X_train_t = X_train_t.pin_memory()
        print("X_train kept in pinned CPU RAM")
    X_test_t = X_test_t.pin_memory()

MEAN_T = torch.tensor(MEAN, dtype=torch.float32, device=CFG.device).view(1, 3, 1, 1)
STD_T = torch.tensor(STD, dtype=torch.float32, device=CFG.device).view(1, 3, 1, 1)
LUMA_W = torch.tensor([0.2989, 0.5870, 0.1140], dtype=torch.float32, device=CFG.device).view(1, 3, 1, 1)

# ===== CELL 4 =====
def augment_batch(x_uint8, mean_t, std_t, train=True, rrc_prob=0.80,
                  scale=(0.84, 1.0), ratio=(0.88, 1.14), resize=None, gray_prob=0.0):
    """Fast vectorized per-sample GPU augmentation preserving fine defects."""
    x = x_uint8.to(device=mean_t.device, dtype=torch.float32, non_blocking=True).div_(255.0)
    if resize is not None and (x.shape[-2] != resize or x.shape[-1] != resize):
        x = F.interpolate(x, size=(resize, resize), mode="bilinear", align_corners=False)
    if not train:
        return (x - mean_t) / std_t

    b, _, h, w = x.shape
    dev = x.device

    # 1. Exact D4 dihedral symmetry (hflip x vflip x transpose = 8 views)
    x = torch.where(torch.rand(b, 1, 1, 1, device=dev) < 0.5, x.flip(-1), x)
    x = torch.where(torch.rand(b, 1, 1, 1, device=dev) < 0.5, x.flip(-2), x)
    if h == w:
        x = torch.where(torch.rand(b, 1, 1, 1, device=dev) < 0.5, x.transpose(-2, -1), x)

    # 2. Gentle RandomResizedCrop (keeps >=84% area so edge defects stay intact;
    #    20% stay uninterpolated for sharp 1-2px hairline scratches)
    if rrc_prob > 0:
        s = torch.empty(b, device=dev).uniform_(scale[0], scale[1])
        ar = torch.exp(torch.empty(b, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1])))
        wf = torch.sqrt(s * ar).clamp(max=1.0)
        hf = torch.sqrt(s / ar).clamp(max=1.0)
        do_rrc = torch.rand(b, device=dev) < rrc_prob
        wf = torch.where(do_rrc, wf, torch.ones_like(wf))
        hf = torch.where(do_rrc, hf, torch.ones_like(hf))
        tx = (torch.rand(b, device=dev) * 2.0 - 1.0) * (1.0 - wf)
        ty = (torch.rand(b, device=dev) * 2.0 - 1.0) * (1.0 - hf)
        theta = torch.zeros(b, 2, 3, device=dev, dtype=x.dtype)
        theta[:, 0, 0] = wf
        theta[:, 1, 1] = hf
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # 3. Physical smartphone camera lighting/color jitter (no blur, grayscale, erase)
    bf = torch.where(torch.rand(b, 1, 1, 1, device=dev) < 0.75,
                     torch.empty(b, 1, 1, 1, device=dev).uniform_(0.82, 1.18), 1.0)
    x = (x * bf).clamp_(0.0, 1.0)

    cf = torch.where(torch.rand(b, 1, 1, 1, device=dev) < 0.75,
                     torch.empty(b, 1, 1, 1, device=dev).uniform_(0.82, 1.18), 1.0)
    luma_m = (x * LUMA_W).sum(dim=1, keepdim=True).mean(dim=(-2, -1), keepdim=True)
    x = (cf * x + (1.0 - cf) * luma_m).clamp_(0.0, 1.0)

    sf = torch.where(torch.rand(b, 1, 1, 1, device=dev) < 0.75,
                     torch.empty(b, 1, 1, 1, device=dev).uniform_(0.82, 1.18), 1.0)
    luma = (x * LUMA_W).sum(dim=1, keepdim=True)
    x = (sf * x + (1.0 - sf) * luma).clamp_(0.0, 1.0)

    wb = torch.where(torch.rand(b, 1, 1, 1, device=dev) < 0.40,
                     torch.empty(b, 3, 1, 1, device=dev).uniform_(0.94, 1.06), 1.0)
    x = (x * wb).clamp_(0.0, 1.0)

    if gray_prob > 0:
        g = (x * LUMA_W).sum(dim=1, keepdim=True)
        x = torch.where(torch.rand(b, 1, 1, 1, device=dev) < gray_prob,
                        g.expand_as(x), x)

    return (x - mean_t) / std_t


def iter_index_batches(indices_t, batch_size, shuffle=True, drop_last=False):
    if shuffle:
        perm = torch.randperm(indices_t.numel(), device=indices_t.device)
        indices_t = indices_t[perm]
    n = indices_t.numel()
    drop_last = drop_last and (n >= batch_size)
    limit = (n // batch_size) * batch_size if drop_last else n
    for s in range(0, limit, batch_size):
        yield indices_t[s:s + batch_size]

# ===== CELL 5 =====
class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__(); self.p = p

    def forward(self, x):
        if not self.training or self.p <= 0:
            return x
        keep = 1.0 - self.p
        mask = torch.empty(x.shape[0], 1, 1, 1, device=x.device, dtype=x.dtype).bernoulli_(keep)
        return x * mask / keep


class SEBlock(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        h = max(c // r, 8)
        self.fc1 = nn.Conv2d(c, h, 1)
        self.fc2 = nn.Conv2d(h, c, 1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.silu(self.fc1(s), inplace=True)
        return x * torch.sigmoid(self.fc2(s))


class SpatialAttn(nn.Module):
    """CBAM spatial attention to localize small scratches/spots."""
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x):
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.bn(self.conv(s)))


def tri_pool(x):
    """Float32 NaN-safe Avg + Std (surface roughness) + Max (anomaly peak)."""
    xf = x.float()
    avg = xf.mean(dim=(-2, -1))
    var = (xf - avg[:, :, None, None]).pow(2).mean(dim=(-2, -1))
    std = torch.sqrt(var + 1e-5)
    mx = xf.amax(dim=(-2, -1))
    return torch.cat([avg, std, mx], dim=1)


def make_stem():
    """High-res 3x3 stem preserving hairline edges without early MaxPool loss."""
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
        nn.Conv2d(32, 48, 3, 1, 1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
        nn.Conv2d(48, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
    )


class SurfaceHead(nn.Module):
    def __init__(self, feat_dim, n_classes=20, n_mats=10, dropout=0.25):
        super().__init__()
        self.norm = nn.BatchNorm1d(feat_dim)
        self.head_joint = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(feat_dim, 512), nn.BatchNorm1d(512), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(512, n_classes))
        self.head_mat = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(feat_dim, 256), nn.BatchNorm1d(256), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(256, n_mats))
        self.head_cond = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(feat_dim, 256), nn.BatchNorm1d(256), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(256, n_mats))

    def forward(self, feat):
        feat = self.norm(feat)
        return self.head_joint(feat), self.head_mat(feat), self.head_cond(feat)


def init_cnn_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)


class ResBasicCBAM(nn.Module):
    def __init__(self, in_c, out_c, stride=1, drop_path=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c)
        self.sa = SpatialAttn(7)
        if stride != 1 or in_c != out_c:
            ls = [nn.AvgPool2d(stride, stride, ceil_mode=True)] if stride != 1 else []
            ls.extend([nn.Conv2d(in_c, out_c, 1, 1, bias=False), nn.BatchNorm2d(out_c)])
            self.downsample = nn.Sequential(*ls)
        else:
            self.downsample = None
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = F.silu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.sa(self.se(out))
        return F.silu(self.drop_path(out) + idt, inplace=True)


class SEResNet34CBAM(nn.Module):
    def __init__(self, n_classes=20, n_mats=10, dropout=0.25, drop_path=0.12):
        super().__init__()
        self.stem = make_stem()
        self.in_c = 64
        blocks = (3, 4, 6, 3)
        tot = sum(blocks)
        dps = [drop_path * i / max(1, tot - 1) for i in range(tot)]
        k = 0
        self.layer1 = self._layer(64, blocks[0], 1, dps[k:k + blocks[0]]); k += blocks[0]
        self.layer2 = self._layer(128, blocks[1], 2, dps[k:k + blocks[1]]); k += blocks[1]
        self.layer3 = self._layer(256, blocks[2], 2, dps[k:k + blocks[2]]); k += blocks[2]
        self.layer4 = self._layer(512, blocks[3], 2, dps[k:k + blocks[3]])
        self.head = SurfaceHead((128 + 256 + 512) * 3, n_classes, n_mats, dropout)
        init_cnn_weights(self)
        for m in self.modules():
            if isinstance(m, ResBasicCBAM):
                nn.init.constant_(m.bn2.weight, 0.1)

    def _layer(self, out_c, n, stride, dps):
        ls = [ResBasicCBAM(self.in_c, out_c, stride, dps[0])]
        self.in_c = out_c
        for i in range(1, n):
            ls.append(ResBasicCBAM(out_c, out_c, 1, dps[i]))
        return nn.Sequential(*ls)

    def encode(self, x):
        x = self.layer1(self.stem(x))
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return torch.cat([tri_pool(f2), tri_pool(f3), tri_pool(f4)], 1)

    def forward(self, x):
        return self.head(self.encode(x))


class ConvNeXtBNBlock(nn.Module):
    def __init__(self, c, exp=3, dp=0.0):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, 1, 3, groups=c, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.pw1 = nn.Conv2d(c, c * exp, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c * exp)
        self.pw2 = nn.Conv2d(c * exp, c, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c)
        self.se = SEBlock(c)
        self.dp = DropPath(dp)

    def forward(self, x):
        out = self.bn1(self.dw(x))
        out = F.gelu(self.bn2(self.pw1(out)))
        out = self.se(self.bn3(self.pw2(out)))
        return x + self.dp(out)


class SEConvNeXtBN(nn.Module):
    def __init__(self, n_classes=20, n_mats=10, dropout=0.25, drop_path=0.12):
        super().__init__()
        self.stem = make_stem()
        dims = (64, 128, 256, 512)
        depths = (3, 3, 9, 3)
        tot = sum(depths)
        dps = [drop_path * i / max(1, tot - 1) for i in range(tot)]
        k = 0
        self.s1 = nn.Sequential(*[ConvNeXtBNBlock(dims[0], 3, dps[k + i]) for i in range(depths[0])]); k += depths[0]
        self.d2 = nn.Sequential(nn.Conv2d(dims[0], dims[1], 3, 2, 1, bias=False), nn.BatchNorm2d(dims[1]), nn.GELU())
        self.s2 = nn.Sequential(*[ConvNeXtBNBlock(dims[1], 3, dps[k + i]) for i in range(depths[1])]); k += depths[1]
        self.d3 = nn.Sequential(nn.Conv2d(dims[1], dims[2], 3, 2, 1, bias=False), nn.BatchNorm2d(dims[2]), nn.GELU())
        self.s3 = nn.Sequential(*[ConvNeXtBNBlock(dims[2], 3, dps[k + i]) for i in range(depths[2])]); k += depths[2]
        self.d4 = nn.Sequential(nn.Conv2d(dims[2], dims[3], 3, 2, 1, bias=False), nn.BatchNorm2d(dims[3]), nn.GELU())
        self.s4 = nn.Sequential(*[ConvNeXtBNBlock(dims[3], 3, dps[k + i]) for i in range(depths[3])])
        self.head = SurfaceHead((dims[1] + dims[2] + dims[3]) * 3, n_classes, n_mats, dropout)
        init_cnn_weights(self)
        for m in self.modules():
            if isinstance(m, ConvNeXtBNBlock):
                nn.init.constant_(m.bn3.weight, 0.1)

    def forward(self, x):
        f1 = self.s1(self.stem(x))
        f2 = self.s2(self.d2(f1))
        f3 = self.s3(self.d3(f2))
        f4 = self.s4(self.d4(f3))
        return self.head(torch.cat([tri_pool(f2), tri_pool(f3), tri_pool(f4)], 1))


class DenseLayer(nn.Module):
    def __init__(self, in_c, growth=32, bn_size=4, dp=0.0):
        super().__init__()
        inter = bn_size * growth
        self.net = nn.Sequential(
            nn.BatchNorm2d(in_c), nn.SiLU(inplace=True),
            nn.Conv2d(in_c, inter, 1, bias=False),
            nn.BatchNorm2d(inter), nn.SiLU(inplace=True),
            nn.Conv2d(inter, growth, 3, 1, 1, bias=False),
        )
        self.dp = DropPath(dp)

    def forward(self, x):
        return torch.cat([x, self.dp(self.net(x))], 1)


class DenseBlock(nn.Module):
    def __init__(self, n, in_c, growth=32, dps=None):
        super().__init__()
        self.layers = nn.ModuleList([
            DenseLayer(in_c + i * growth, growth, 4, dps[i] if dps else 0.0) for i in range(n)
        ])

    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x


class Transition(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(in_c), nn.SiLU(inplace=True),
            nn.Conv2d(in_c, out_c, 1, bias=False),
            SEBlock(out_c),
            nn.AvgPool2d(2, 2),
        )

    def forward(self, x):
        return self.net(x)


class SEDenseNet121(nn.Module):
    def __init__(self, n_classes=20, n_mats=10, dropout=0.25, drop_path=0.08):
        super().__init__()
        self.stem = make_stem()
        k = 32
        blocks = (6, 12, 24, 16)
        tot = sum(blocks)
        dps = [drop_path * i / max(1, tot - 1) for i in range(tot)]
        c = 64; idx = 0
        self.b1 = DenseBlock(blocks[0], c, k, dps[idx:idx + blocks[0]]); idx += blocks[0]; c += blocks[0] * k
        self.t1 = Transition(c, c // 2); c //= 2
        self.b2 = DenseBlock(blocks[1], c, k, dps[idx:idx + blocks[1]]); idx += blocks[1]; c += blocks[1] * k
        self.t2 = Transition(c, c // 2); c //= 2; c2 = c
        self.b3 = DenseBlock(blocks[2], c, k, dps[idx:idx + blocks[2]]); idx += blocks[2]; c += blocks[2] * k
        self.t3 = Transition(c, c // 2); c //= 2; c3 = c
        self.b4 = DenseBlock(blocks[3], c, k, dps[idx:idx + blocks[3]]); c += blocks[3] * k
        self.norm4 = nn.Sequential(
            nn.BatchNorm2d(c), nn.SiLU(inplace=True),
            nn.Conv2d(c, 512, 1, bias=False), nn.BatchNorm2d(512), nn.SiLU(inplace=True),
            SEBlock(512), SpatialAttn(5))
        self.head = SurfaceHead((c2 + c3 + 512) * 3, n_classes, n_mats, dropout)
        init_cnn_weights(self)

    def forward(self, x):
        x = self.t1(self.b1(self.stem(x)))
        f2 = self.t2(self.b2(x))
        f3 = self.t3(self.b3(f2))
        f4 = self.norm4(self.b4(f3))
        return self.head(torch.cat([tri_pool(f2), tri_pool(f3), tri_pool(f4)], 1))


class HighResSEResNet(nn.Module):
    """2x higher spatial resolution (112->56->28->14) to catch 1-2px hairline scratches."""
    def __init__(self, n_classes=20, n_mats=10, dropout=0.25, drop_path=0.12):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            nn.Conv2d(32, 48, 3, 1, 1, bias=False), nn.BatchNorm2d(48), nn.SiLU(inplace=True),
        )
        self.in_c = 48
        blocks = (2, 3, 4, 2)
        tot = sum(blocks)
        dps = [drop_path * i / max(1, tot - 1) for i in range(tot)]
        k = 0
        self.layer1 = self._layer(48, blocks[0], 1, dps[k:k + blocks[0]]); k += blocks[0]
        self.layer2 = self._layer(96, blocks[1], 2, dps[k:k + blocks[1]]); k += blocks[1]
        self.layer3 = self._layer(192, blocks[2], 2, dps[k:k + blocks[2]]); k += blocks[2]
        self.layer4 = self._layer(384, blocks[3], 2, dps[k:k + blocks[3]])
        self.head = SurfaceHead((96 + 192 + 384) * 3, n_classes, n_mats, dropout)
        init_cnn_weights(self)
        for m in self.modules():
            if isinstance(m, ResBasicCBAM):
                nn.init.constant_(m.bn2.weight, 0.1)

    def _layer(self, out_c, n, stride, dps):
        ls = [ResBasicCBAM(self.in_c, out_c, stride, dps[0])]
        self.in_c = out_c
        for i in range(1, n):
            ls.append(ResBasicCBAM(out_c, out_c, 1, dps[i]))
        return nn.Sequential(*ls)

    def forward(self, x):
        x = self.layer1(self.stem(x))
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return self.head(torch.cat([tri_pool(f2), tri_pool(f3), tri_pool(f4)], 1))


ARCH_BUILDERS = {
    "seresnet34": SEResNet34CBAM,
    "convnext": SEConvNeXtBN,
    "densenet121": SEDenseNet121,
    "highres_resnet": HighResSEResNet,
}


def build_model(arch):
    if arch not in ARCH_BUILDERS:
        raise ValueError(f"Unknown arch: {arch}")
    return ARCH_BUILDERS[arch](CFG.n_classes, CFG.n_mats, CFG.dropout, CFG.drop_path)


# ===== CELL 5B =====
# MoCo v2 self-supervised pretraining on competition images only.
# Random init -> no labels -> no external data. The projection head is discarded
# afterwards; only the convolutional encoder is transferred to supervised fine-tuning.
import copy


class SSLEncoder(nn.Module):
    def __init__(self, backbone, proj_dim=128):
        super().__init__()
        self.backbone = backbone
        feat_dim = (128 + 256 + 512) * 3
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 512), nn.BatchNorm1d(512), nn.GELU(),
            nn.Linear(512, proj_dim))

    def forward(self, x):
        return F.normalize(self.proj(self.backbone.encode(x)), dim=1)


def moco_update_momentum(enc, mom, m):
    with torch.no_grad():
        for pq, pk in zip(enc.parameters(), mom.parameters()):
            pk.mul_(m).add_(pq.detach(), alpha=1.0 - m)
        for bq, bk in zip(enc.buffers(), mom.buffers()):
            bk.copy_(bq)


SSL_ENC_STATE = None
ssl_history = []
if CFG.use_ssl:
    print("\n=== MoCo v2 self-supervised pretraining (train+test, no labels) ===", flush=True)
    # Keep the 2 GB uint8 pool on CPU; each batch is copied to GPU inside augment_batch.
    X_all_t = torch.cat([X_train_t.cpu(), X_test_t.cpu()], 0)
    n_all = len(X_all_t)
    enc = SSLEncoder(SEResNet34CBAM(CFG.n_classes, CFG.n_mats, CFG.dropout, CFG.drop_path)).to(CFG.device)
    mom = copy.deepcopy(enc).to(CFG.device)
    for p in mom.parameters():
        p.requires_grad_(False)
    mom.eval()
    if CFG.device == "cuda":
        enc = enc.to(memory_format=torch.channels_last)
        mom = mom.to(memory_format=torch.channels_last)
    print("ssl params %.2fM x2 | images %d | batch %d | %d epochs" % (
        sum(p.numel() for p in enc.parameters()) / 1e6, n_all, CFG.ssl_batch_size, CFG.ssl_epochs), flush=True)

    queue = F.normalize(torch.randn(128, CFG.ssl_queue, device=CFG.device), dim=0)
    decay, no_decay = [], []
    for p in enc.parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": CFG.ssl_wd},
        {"params": no_decay, "weight_decay": 0.0}], lr=CFG.ssl_lr)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=CFG.device == "cuda")
    except TypeError:
        scaler = torch.cuda.amp.GradScaler(enabled=CFG.device == "cuda")
    amp = CFG.device == "cuda"
    t_ssl = time.time()

    def ssl_lr_at(ep):
        if ep < CFG.ssl_warmup:
            return float(ep + 1) / max(1, CFG.ssl_warmup)
        prog = float(ep - CFG.ssl_warmup) / max(1, CFG.ssl_epochs - CFG.ssl_warmup)
        return max(1e-3, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, ssl_lr_at)
    for ep in range(CFG.ssl_epochs):
        if elapsed_min() > CFG.ssl_budget_min:
            print(f"ssl time budget reached at epoch {ep+1}", flush=True)
            break
        enc.train()
        perm = torch.randperm(n_all)
        tot, nb = 0.0, 0
        for s in range(0, n_all - 1, CFG.ssl_batch_size):
            b_idx = perm[s:s + CFG.ssl_batch_size]
            if b_idx.numel() < 2:
                continue
            v1 = augment_batch(X_all_t[b_idx], MEAN_T, STD_T, train=True,
                               rrc_prob=1.0, scale=(0.45, 1.0), ratio=(0.72, 1.38),
                               resize=CFG.ssl_img_size, gray_prob=0.20)
            v2 = augment_batch(X_all_t[b_idx], MEAN_T, STD_T, train=True,
                               rrc_prob=1.0, scale=(0.45, 1.0), ratio=(0.72, 1.38),
                               resize=CFG.ssl_img_size, gray_prob=0.20)
            if amp:
                v1 = v1.contiguous(memory_format=torch.channels_last)
                v2 = v2.contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                q = enc(v1).float()
                with torch.no_grad():
                    k = mom(v2).float()
                pos = (q * k).sum(1, keepdim=True) / CFG.ssl_temp
                neg = q @ queue.detach() / CFG.ssl_temp
                logits = torch.cat([pos, neg], 1)
                target = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)
                loss = F.cross_entropy(logits, target)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            with torch.no_grad():
                queue = torch.cat([k.detach().t(), queue[:, :CFG.ssl_queue - k.size(0)]], 1)
            moco_update_momentum(enc, mom, CFG.ssl_momentum)
            tot += loss.item(); nb += 1
        sched.step()
        ssl_history.append(tot / max(nb, 1))
        if ep < 3 or (ep + 1) % 10 == 0 or ep == CFG.ssl_epochs - 1:
            print(f"ssl ep {ep+1:03d}/{CFG.ssl_epochs} loss {ssl_history[-1]:.4f} "
                  f"lr {opt.param_groups[0]['lr']:.2e} {(time.time()-t_ssl)/60:.1f}m", flush=True)

    if (len(ssl_history) >= 5 and np.isfinite(ssl_history[-1])
            and ssl_history[-1] < 0.90 * ssl_history[0]):
        SSL_ENC_STATE = {k: v.detach().cpu().clone() for k, v in enc.backbone.state_dict().items()}
        print("ssl encoder kept | loss %.3f -> %.3f" % (ssl_history[0], ssl_history[-1]), flush=True)
    else:
        print("ssl did not improve (or diverged) -> supervised training will start from scratch", flush=True)
    del enc, mom, opt, sched, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ===== CELL 6 =====
def make_optimizer(model, lr):
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim >= 2 else no_decay).append(p)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": CFG.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr)


def make_scaler():
    try:
        return torch.amp.GradScaler("cuda", enabled=CFG.device == "cuda")
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=CFG.device == "cuda")


def update_ema(ema, model, decay):
    with torch.no_grad():
        for e, p in zip(ema.parameters(), model.parameters()):
            e.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for e, b in zip(ema.buffers(), model.buffers()):
            e.copy_(b)


def mix_batch(x, y, mix_prob):
    m = y // 2
    if random.random() >= mix_prob:
        return x, y, y, m, m, 1.0
    perm = torch.randperm(x.size(0), device=x.device)
    lam = float(np.random.beta(CFG.mixup_alpha, CFG.mixup_alpha))
    x = lam * x + (1.0 - lam) * x[perm]
    return x, y, y[perm], m, m[perm], lam


def compute_loss(out, ya, yb, ma, mb, lam):
    logits, mlogits, clogits = out
    ce = (lam * F.cross_entropy(logits, ya, label_smoothing=CFG.label_smoothing)
          + (1.0 - lam) * F.cross_entropy(logits, yb, label_smoothing=CFG.label_smoothing))
    mat = (lam * F.cross_entropy(mlogits, ma, label_smoothing=0.03)
           + (1.0 - lam) * F.cross_entropy(mlogits, mb, label_smoothing=0.03))

    # defect = 1.0 (even label), no_defect = 0.0 (odd label)
    da = 1.0 - (ya % 2).float()
    db = 1.0 - (yb % 2).float()
    ar = torch.arange(clogits.size(0), device=clogits.device)
    cond = (lam * F.binary_cross_entropy_with_logits(clogits[ar, ma], da)
            + (1.0 - lam) * F.binary_cross_entropy_with_logits(clogits[ar, mb], db))

    # Hierarchical consistency directly on 20-way joint logits
    l_mat_j = torch.logsumexp(logits.float().view(-1, 10, 2), dim=-1)
    mat_j = lam * F.cross_entropy(l_mat_j, ma) + (1.0 - lam) * F.cross_entropy(l_mat_j, mb)
    la_d = logits[ar, 2 * ma] - logits[ar, 2 * ma + 1]
    lb_d = logits[ar, 2 * mb] - logits[ar, 2 * mb + 1]
    cond_j = (lam * F.binary_cross_entropy_with_logits(la_d, da)
              + (1.0 - lam) * F.binary_cross_entropy_with_logits(lb_d, db))

    return ce + CFG.aux_mat * mat + CFG.aux_cond * cond + CFG.aux_joint_hier * (0.5 * mat_j + 0.5 * cond_j)


def mix_prob_for(epoch):
    if epoch < CFG.clean_head or epoch >= CFG.epochs - CFG.clean_tail:
        return 0.0
    return CFG.mix_prob


def train_epoch(model, ema, idx_t, opt, scaler, epoch):
    model.train()
    mp = mix_prob_for(epoch)
    tot, n = 0.0, 0
    amp = CFG.device == "cuda"
    for b_idx in iter_index_batches(idx_t, CFG.batch_size, shuffle=True, drop_last=True):
        x = augment_batch(X_train_t[b_idx], MEAN_T, STD_T, train=True)
        y = y_all_t[b_idx].to(CFG.device, non_blocking=True)
        x, ya, yb, ma, mb, lam = mix_batch(x, y, mp)
        if amp:
            x = x.contiguous(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=amp):
            out = model(x)
            loss = compute_loss(out, ya, yb, ma, mb, lam)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip)
        scaler.step(opt)
        scaler.update()
        update_ema(ema, model, CFG.ema_decay)
        tot += loss.item() * y.size(0)
        n += y.size(0)
    return tot / max(n, 1)


def apply_gpu_view(x, view_id):
    if view_id == 0: return x
    if view_id == 1: return x.flip(-1)
    if view_id == 2: return x.flip(-2)
    if view_id == 3: return x.flip(-2, -1)
    xt = x.transpose(-2, -1)
    if view_id == 4: return xt
    if view_id == 5: return xt.flip(-1)
    if view_id == 6: return xt.flip(-2)
    return xt.flip(-2, -1)


@torch.no_grad()
def predict(model, images_t, idx=None, bs=128, n_views=1):
    """Fast GPU dihedral TTA returning (P_joint, P_mat, P_defect)."""
    model.eval()
    if idx is None:
        idx_t = torch.arange(len(images_t), device=images_t.device)
    else:
        idx_t = torch.as_tensor(idx, device=images_t.device, dtype=torch.long)
    n = idx_t.numel()
    P = np.zeros((n, CFG.n_classes), np.float32)
    M = np.zeros((n, CFG.n_mats), np.float32)
    C = np.zeros((n, CFG.n_mats), np.float32)
    amp = CFG.device == "cuda"
    for s in range(0, n, bs):
        xb = augment_batch(images_t[idx_t[s:s + bs]], MEAN_T, STD_T, train=False)
        for v in range(n_views):
            vx = apply_gpu_view(xb, v)
            if amp:
                vx = vx.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", enabled=amp):
                lj, lm, lc = model(vx)
            P[s:s + xb.size(0)] += F.softmax(lj.float(), 1).cpu().numpy()
            M[s:s + xb.size(0)] += F.softmax(lm.float(), 1).cpu().numpy()
            C[s:s + xb.size(0)] += torch.sigmoid(lc.float()).cpu().numpy()
    return P / n_views, M / n_views, C / n_views


def fuse(p, mp, cp, alpha_mat=0.0, alpha_cond=0.0):
    """Convex probability fusion where cp is P(defect | material m)."""
    p3 = p.reshape(len(p), 10, 2)
    pm_j = p3.sum(-1, keepdims=True)
    pm = (1.0 - alpha_mat) * pm_j[:, :, 0] + alpha_mat * mp
    pm = pm / (pm.sum(1, keepdims=True) + 1e-12)

    p_cond_j_d = p3[:, :, 0] / (pm_j[:, :, 0] + 1e-12)
    p_cond_d = np.clip((1.0 - alpha_cond) * p_cond_j_d + alpha_cond * cp, 1e-6, 1.0 - 1e-6)
    pf = np.stack([pm * p_cond_d, pm * (1.0 - p_cond_d)], -1).reshape(len(p), 20)
    return pf / (pf.sum(1, keepdims=True) + 1e-12)


def macro_f1(p, y):
    return float(f1_score(y, p.argmax(1), average="macro", zero_division=0))


def meta_for(arch):
    return dict(run_tag=CFG.run_tag, arch=arch, img_size=CFG.img_size,
                epochs=CFG.epochs, seed=CFG.seed, n_classes=CFG.n_classes, n_folds=CFG.n_folds)


def meta_ok(z, arch):
    try:
        m = json.loads(str(z["meta"]))
    except Exception:
        return False
    return all(m.get(k) == v for k, v in meta_for(arch).items())


def save_npz(path, arch, **kw):
    kw["meta"] = np.array(json.dumps(meta_for(arch)))
    np.savez_compressed(path, **kw)


# ===== CELL 7 =====
def make_finetune_optimizer(model):
    enc_d, enc_n, head_d, head_n = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_enc = n.startswith(("stem.", "layer1.", "layer2.", "layer3.", "layer4."))
        if is_enc:
            (enc_d if p.ndim >= 2 else enc_n).append(p)
        else:
            (head_d if p.ndim >= 2 else head_n).append(p)
    return torch.optim.AdamW([
        {"params": enc_d, "lr": CFG.lr * CFG.enc_lr_scale, "weight_decay": CFG.weight_decay},
        {"params": enc_n, "lr": CFG.lr * CFG.enc_lr_scale, "weight_decay": 0.0},
        {"params": head_d, "lr": CFG.lr, "weight_decay": CFG.weight_decay},
        {"params": head_n, "lr": CFG.lr, "weight_decay": 0.0},
    ])


FOLD_STATES, FOLD_META = {}, {}
for arch in CFG.models:
    for fold in CFG.folds_to_train:
        if elapsed_min() > CFG.time_budget_min - 20:
            print(f"time budget reached before {arch} fold {fold}")
            break
        npz_path = CKPT / f"{arch}_fold_{fold}.npz"
        if npz_path.exists():
            z = np.load(npz_path)
            if meta_ok(z, arch):
                print(f"[{arch} fold {fold}] cached val_f1={float(z['tta_f1']):.4f} (weights not in memory; pseudo will skip this fold)")
                continue
            print(f"[{arch} fold {fold}] stale cache -> retrain")

        va_idx = np.where(folds == fold)[0]
        tr_idx = np.where(folds != fold)[0]
        tr_idx_t = torch.as_tensor(tr_idx, device=X_train_t.device, dtype=torch.long)

        print(f"\n{'='*72}\n[{arch}] FOLD {fold}  train={len(tr_idx)}  val={len(va_idx)}  (elapsed {elapsed_min():.1f}m)\n{'='*72}", flush=True)
        seed_everything(CFG.seed + fold + (list(ARCH_BUILDERS).index(arch) * 100))

        model = build_model(arch).to(CFG.device)
        if SSL_ENC_STATE is not None:
            enc_sd = {k: v for k, v in SSL_ENC_STATE.items()
                      if k.startswith(("stem.", "layer1.", "layer2.", "layer3.", "layer4."))}
            missing, unexpected = model.load_state_dict(enc_sd, strict=False)
            print(f"initialised encoder from MoCo: {len(enc_sd)} tensors | missing {len(missing)} | unexpected {len(unexpected)}", flush=True)
        else:
            print("encoder initialised from scratch (SSL unavailable)", flush=True)
        ema = build_model(arch).to(CFG.device)
        if CFG.device == "cuda":
            model = model.to(memory_format=torch.channels_last)
            ema = ema.to(memory_format=torch.channels_last)
        ema.load_state_dict(model.state_dict())
        ema.eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        print("params %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)

        opt = make_finetune_optimizer(model)

        def lr_lambda(ep):
            if ep < CFG.warmup_epochs:
                return float(ep + 1) / max(1, CFG.warmup_epochs)
            prog = float(ep - CFG.warmup_epochs) / max(1, CFG.epochs - CFG.warmup_epochs)
            return max(CFG.min_lr / CFG.lr, 0.5 * (1.0 + math.cos(math.pi * prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        scaler = make_scaler()

        hist = []
        trained_eps = 0
        t_fold = time.time()
        swa_sum, swa_n = None, 0
        for ep in range(CFG.epochs):
            if ep >= 6 and elapsed_min() > CFG.time_budget_min:
                print(f"time budget reached inside {arch} fold {fold} at ep {ep+1}")
                break
            t = time.time()
            loss = train_epoch(model, ema, tr_idx_t, opt, scaler, ep)
            trained_eps = ep + 1
            if (ep + 1) % 5 == 0 or ep < 2:
                pv, _, _ = predict(ema, X_train_t, va_idx, bs=128, n_views=1)
                f1 = macro_f1(pv, y_all[va_idx])
            else:
                f1 = float("nan")
            sched.step()
            hist.append(dict(epoch=ep + 1, loss=loss, f1=f1, lr=opt.param_groups[0]["lr"]))
            if ep >= CFG.epochs - CFG.swa_last:
                sd = ema.state_dict()
                if swa_sum is None:
                    swa_sum = {k: v.detach().float().cpu().clone() for k, v in sd.items() if v.is_floating_point()}
                    swa_buf = {k: v.detach().cpu().clone() for k, v in sd.items() if not v.is_floating_point()}
                else:
                    for k in swa_sum:
                        swa_sum[k] += sd[k].detach().float().cpu()
                swa_n += 1
            if ep < 2 or (ep + 1) % 5 == 0 or ep >= CFG.epochs - 3:
                print(f"{arch} f{fold} ep {ep+1:02d}/{CFG.epochs} loss {loss:.4f} val_f1 {f1:.4f} "
                      f"lr {opt.param_groups[0]['lr']:.2e} {time.time()-t:.1f}s", flush=True)

        if trained_eps < max(2, min(10, CFG.epochs // 3)):
            print(f"{arch} fold {fold}: only {trained_eps} epochs trained -> discard")
            del model, ema, opt, sched, scaler
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        if swa_n > 0:
            swa_state = {k: (v / swa_n).to(dtype=ema.state_dict()[k].dtype) for k, v in swa_sum.items()}
            swa_state.update(swa_buf)
            model.load_state_dict(swa_state)
            print(f"{arch} f{fold}: SWA over last {swa_n} epochs", flush=True)
        elif ema is not None:
            model.load_state_dict(ema.state_dict())
        if CFG.device == "cuda":
            model = model.to(memory_format=torch.channels_last)

        print(f"{arch} f{fold}: final {CFG.tta_views}-view TTA ...", flush=True)
        vp, vmp, vc = predict(model, X_train_t, va_idx, bs=128, n_views=CFG.tta_views)
        tp, tmp, tc = predict(model, X_test_t, None, bs=128, n_views=CFG.tta_views)
        tta_f1 = macro_f1(vp, y_all[va_idx])
        print(f"{arch} f{fold}: grouped TTA val {tta_f1:.4f} ({(time.time()-t_fold)/60:.1f} min)", flush=True)

        save_npz(npz_path, arch, val_p=vp, val_mp=vmp, val_cp=vc,
                 test_p=tp, test_mp=tmp, test_cp=tc,
                 f1=np.float32(tta_f1), tta_f1=np.float32(tta_f1),
                 best_ep=np.int32(trained_eps), val_idx=va_idx)
        pd.DataFrame(hist).to_csv(CKPT / f"{arch}_history_{fold}.csv", index=False)
        FOLD_STATES[fold] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        FOLD_META[fold] = dict(eta=float(tta_f1), epochs=int(trained_eps))

        del model, ema, opt, sched, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

print("training stage done after %.1f min" % elapsed_min(), flush=True)

# ===== CELL 8 =====
def estimate_counts(train_counts, n_test):
    raw = train_counts.astype(np.float64) * (n_test / train_counts.sum())
    base = np.floor(raw).astype(int)
    rem = int(n_test - base.sum())
    if rem > 0:
        base[np.argsort(-(raw - base))[:rem]] += 1
    return base


def sinkhorn(p, counts, iters=250, tau=1.0):
    logK = np.log(np.clip(p, 1e-12, None).astype(np.float64)) / tau
    logK -= logK.max(1, keepdims=True)
    K = np.exp(logK)
    v = np.ones(p.shape[1], dtype=np.float64)
    ct = np.asarray(counts, dtype=np.float64)
    for _ in range(iters):
        u = 1.0 / (K @ v + 1e-12)
        v = ct / (K.T @ u + 1e-12)
    return u[:, None] * K * v[None, :]


def do_pseudo():
    """Transductive soft-pseudo-label refinement of the fine-tuned fold models."""
    used = sorted(FOLD_STATES.keys())
    if len(used) < 2:
        print("pseudo-label skipped (need >=2 in-memory fold models)")
        return
    ens = np.mean([np.load(CKPT / f"seresnet34_fold_{f}.npz")["test_p"] for f in used], 0)
    q = np.power(np.clip(ens, 1e-8, 1.0), 1.0 / CFG.pseudo_temp)
    q /= q.sum(1, keepdims=True)
    conf = q.max(1)
    weights = np.where(conf >= CFG.pseudo_conf_min, conf, 0.0).astype(np.float32)
    keep_frac = float((weights > 0).mean())
    print(f"pseudo ensemble: mean_conf={conf.mean():.3f} kept={keep_frac:.3f} (thresh={CFG.pseudo_conf_min})", flush=True)
    if keep_frac < 0.20:
        print("pseudo-label skipped (too few confident samples)")
        return

    Q_t = torch.from_numpy(q.astype(np.float32)).to(CFG.device)
    W_t = torch.from_numpy(weights).to(CFG.device)
    test_idx_all = torch.arange(len(X_test_t), device=X_test_t.device, dtype=torch.long)

    for fold in used:
        if elapsed_min() > CFG.time_budget_min - 10:
            print("pseudo stopped by time budget")
            return
        base_npz = CKPT / f"seresnet34_fold_{fold}.npz"
        out_npz = CKPT / f"seresnet34_fold_{fold}_pl.npz"
        if out_npz.exists() and meta_ok(np.load(out_npz), "seresnet34"):
            print(f"pseudo fold {fold} cached")
            continue
        base_f1 = float(np.load(base_npz)["tta_f1"])
        va_idx = np.where(folds == fold)[0]
        tr_idx = np.where(folds != fold)[0]
        tr_idx_t = torch.as_tensor(tr_idx, device=X_train_t.device, dtype=torch.long)

        model = build_model("seresnet34").to(CFG.device)
        model.load_state_dict(FOLD_STATES[fold])
        if CFG.device == "cuda":
            model = model.to(memory_format=torch.channels_last)
        opt = make_finetune_optimizer(model)
        base_lrs = [g["lr"] for g in opt.param_groups]
        for g, bl in zip(opt.param_groups, base_lrs):
            g["lr"] = bl * CFG.pseudo_lr_scale
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=CFG.pseudo_epochs, eta_min=base_lrs[0] * CFG.pseudo_lr_scale * 0.1)
        scaler = make_scaler()
        amp = CFG.device == "cuda"

        for ep in range(CFG.pseudo_epochs):
            model.train()
            perm_te = test_idx_all[torch.randperm(test_idx_all.numel(), device=test_idx_all.device)]
            te_pos = 0
            tot, n = 0.0, 0
            for b_tr in iter_index_batches(tr_idx_t, CFG.batch_size, shuffle=True, drop_last=True):
                if te_pos + CFG.batch_size > perm_te.numel():
                    perm_te = test_idx_all[torch.randperm(test_idx_all.numel(), device=test_idx_all.device)]
                    te_pos = 0
                b_te = perm_te[te_pos:te_pos + CFG.batch_size]
                te_pos += CFG.batch_size

                xl = augment_batch(X_train_t[b_tr], MEAN_T, STD_T, train=True)
                xt = augment_batch(X_test_t[b_te], MEAN_T, STD_T, train=True)
                y = y_all_t[b_tr].to(CFG.device, non_blocking=True)
                x = torch.cat([xl, xt], 0)
                if amp:
                    x = x.contiguous(memory_format=torch.channels_last)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=amp):
                    lj, lm, lc = model(x)
                    nb = y.size(0)
                    loss_sup = compute_loss((lj[:nb], lm[:nb], lc[:nb]), y, y, y // 2, y // 2, 1.0)
                    b_te_dev = b_te.to(CFG.device, non_blocking=True)
                    pt = F.log_softmax(lj[nb:].float(), 1)
                    pl = (-(Q_t[b_te_dev] * pt).sum(1) * W_t[b_te_dev]).mean()
                    loss = loss_sup + CFG.pseudo_weight * pl
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip)
                scaler.step(opt)
                scaler.update()
                tot += loss.item() * nb
                n += nb
            sched.step()
            print(f"pseudo f{fold} ep {ep+1:02d}/{CFG.pseudo_epochs} loss {tot/max(n,1):.4f}", flush=True)

        vp, vmp, vc = predict(model, X_train_t, va_idx, bs=128, n_views=CFG.tta_views)
        f1 = macro_f1(vp, y_all[va_idx])
        print(f"pseudo f{fold}: grouped val {f1:.4f} (base {base_f1:.4f})", flush=True)
        if f1 >= base_f1:
            tp, tmp, tc = predict(model, X_test_t, None, bs=128, n_views=CFG.tta_views)
            save_npz(out_npz, "seresnet34", val_p=vp, val_mp=vmp, val_cp=vc,
                     test_p=tp, test_mp=tmp, test_cp=tc,
                     f1=np.float32(f1), tta_f1=np.float32(f1),
                     base_f1=np.float32(base_f1), val_idx=va_idx)
            print(f"  -> kept pseudo f{fold}", flush=True)
        else:
            print(f"  -> rejected pseudo f{fold}", flush=True)
        del model, opt, sched, scaler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if CFG.use_pseudo and elapsed_min() < CFG.time_budget_min - 25:
    do_pseudo()
else:
    print("pseudo-label skipped by config or time budget")

# ===== CELL 9 =====
def hier_assign(p, counts, tau=0.8, verbose=False):
    """Assign materials to target counts via Sinkhorn, then defect top-k proportionally within each material."""
    n = len(p)
    p3 = p.reshape(n, 10, 2)
    pmat = p3.sum(2)
    cmat = np.asarray(counts, np.float64).reshape(10, 2).sum(1)
    mat_pred = sinkhorn(pmat, cmat, tau=tau).argmax(1)
    cond = p3[:, :, 0] / (pmat + 1e-12)
    pred = np.zeros(n, np.int64)
    for m in range(10):
        idx = np.where(mat_pred == m)[0]
        if len(idx) == 0:
            continue
        k_ratio = float(counts[2 * m]) / max(1.0, float(counts[2 * m] + counts[2 * m + 1]))
        k = min(len(idx), int(round(len(idx) * k_ratio)))
        order = idx[np.argsort(-cond[idx, m])]
        pred[order[:k]] = 2 * m
        pred[order[k:]] = 2 * m + 1
    if verbose:
        print("hier material counts:", np.bincount(mat_pred, minlength=10).tolist(),
              "target:", cmat.astype(int).tolist())
    return pred


def smooth_material(P, MP, grp, w):
    """Label-free material consistency inside near-duplicate object groups."""
    p3 = P.reshape(len(P), 10, 2).copy()
    mat = p3.sum(-1)
    mp2 = MP.copy()
    for g in np.unique(grp):
        idx = np.where(grp == g)[0]
        if len(idx) < 2:
            continue
        mat[idx] = (1.0 - w) * mat[idx] + w * mat[idx].mean(0, keepdims=True)
        mp2[idx] = (1.0 - w) * mp2[idx] + w * mp2[idx].mean(0, keepdims=True)
    cond = p3[:, :, 0] / (p3.sum(-1) + 1e-12)
    out = np.stack([mat * cond, mat * (1.0 - cond)], -1).reshape(len(P), 20)
    return out / (out.sum(1, keepdims=True) + 1e-12), mp2


def build_submission():
    arch_data = {}
    for arch in CFG.models:
        oof_p = np.zeros((len(train_df), 20), np.float32)
        oof_mp = np.zeros((len(train_df), 10), np.float32)
        oof_cp = np.zeros((len(train_df), 10), np.float32)
        test_p = np.zeros((len(test_df), 20), np.float64)
        test_mp = np.zeros((len(test_df), 10), np.float64)
        test_cp = np.zeros((len(test_df), 10), np.float64)
        used = []
        for f in range(CFG.n_folds):
            pl_path = CKPT / f"{arch}_fold_{f}_pl.npz"
            base_path = CKPT / f"{arch}_fold_{f}.npz"
            path = pl_path if (pl_path.exists() and meta_ok(np.load(pl_path), arch)) else base_path
            if not path.exists():
                continue
            z = np.load(path)
            if not meta_ok(z, arch):
                continue
            va = np.where(folds == f)[0]
            if len(va) != len(z["val_p"]) or ("val_idx" in z and not np.array_equal(z["val_idx"], va)):
                continue
            oof_p[va] = z["val_p"]; oof_mp[va] = z["val_mp"]; oof_cp[va] = z["val_cp"]
            test_p += z["test_p"]; test_mp += z["test_mp"]; test_cp += z["test_cp"]
            used.append(f)
            tag = "PL" if path == pl_path else "base"
            print(f"{arch} fold {f} ({tag}): TTA val_f1={float(z['tta_f1']):.4f}")
        if used:
            m_oof = np.isin(folds, used)
            s_arch = macro_f1(oof_p[m_oof], y_all[m_oof])
            print(f"=> {arch}: {len(used)}/{CFG.n_folds} folds, raw OOF={s_arch:.4f}\n")
            arch_data[arch] = dict(
                used=used, oof_p=oof_p, oof_mp=oof_mp, oof_cp=oof_cp,
                test_p=test_p / len(used), test_mp=test_mp / len(used), test_cp=test_cp / len(used),
            )

    if not arch_data:
        raise RuntimeError("No usable fold files found")

    # Prefer architectures with >=3 completed folds (or fallback to best coverage)
    full_enough = [a for a, d in arch_data.items() if len(d["used"]) >= min(3, CFG.n_folds)]
    arches = full_enough if full_enough else list(arch_data.keys())
    covered = np.zeros((len(train_df), len(arches)), dtype=bool)
    for k, a in enumerate(arches):
        covered[:, k] = np.isin(folds, arch_data[a]["used"])
    valid_mask = covered.any(1)
    y_oof = y_all[valid_mask]
    fo = folds[valid_mask]

    def blend_with_weights(ws):
        oof_b = np.zeros((valid_mask.sum(), 20), np.float64)
        mp_b = np.zeros((valid_mask.sum(), 10), np.float64)
        cp_b = np.zeros((valid_mask.sum(), 10), np.float64)
        w_sum_oof = np.zeros((valid_mask.sum(), 1), np.float64)
        tp_b = np.zeros((len(test_df), 20), np.float64)
        tmp_b = np.zeros((len(test_df), 10), np.float64)
        tcp_b = np.zeros((len(test_df), 10), np.float64)
        for k, a in enumerate(arches):
            wk = ws[k]
            if wk <= 0:
                continue
            mk = covered[valid_mask, k][:, None].astype(np.float64) * wk
            oof_b += arch_data[a]["oof_p"][valid_mask] * mk
            mp_b += arch_data[a]["oof_mp"][valid_mask] * mk
            cp_b += arch_data[a]["oof_cp"][valid_mask] * mk
            w_sum_oof += mk
            tp_b += arch_data[a]["test_p"] * wk
            tmp_b += arch_data[a]["test_mp"] * wk
            tcp_b += arch_data[a]["test_cp"] * wk
        oof_b /= (w_sum_oof + 1e-12)
        mp_b /= (w_sum_oof + 1e-12)
        cp_b /= (w_sum_oof + 1e-12)
        w_tot = sum(ws) + 1e-12
        return oof_b, mp_b, cp_b, tp_b / w_tot, tmp_b / w_tot, tcp_b / w_tot

    # Tune architecture blend weights on OOF (equal weight fallback if 1 arch)
    best_ws = [1.0] * len(arches)
    if len(arches) > 1:
        best_s = -1.0
        if len(arches) == 2:
            cands = [(w0, 1.0 - w0) for w0 in np.linspace(0.0, 1.0, 11)]
        elif len(arches) == 3:
            grid = np.linspace(0.0, 1.0, 6)
            cands = [(w0, w1, round(1.0 - w0 - w1, 4))
                     for w0 in grid for w1 in grid if w0 + w1 <= 1.0 + 1e-6]
        else:
            grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
            cands = [
                (w0, w1, w2, round(1.0 - w0 - w1 - w2, 4))
                for w0 in grid for w1 in grid for w2 in grid
                if w0 + w1 + w2 <= 1.0 + 1e-6
            ]
        for ws in cands:
            if sum(ws) <= 0:
                continue
            oo, _, _, _, _, _ = blend_with_weights(ws)
            s = macro_f1(oo, y_oof)
            if s > best_s:
                best_s, best_ws = s, list(ws)
    print("ensemble weights:", {a: round(w, 3) for a, w in zip(arches, best_ws)})
    p_oof, mp_oof, cp_oof, test_p, test_mp, test_cp = blend_with_weights(best_ws)
    print(f"blended joint OOF macro-F1: {macro_f1(p_oof, y_oof):.4f}")

    # Tune hierarchical head fusion weights via 5-fold CV (zero overfitting)
    best_am, best_ac, best_cv_f = 0.0, 0.0, -1.0
    for am in [0.0, 0.2, 0.4]:
        for ac in [0.0, 0.15, 0.30, 0.45, 0.60]:
            pf = fuse(p_oof, mp_oof, cp_oof, am, ac)
            cv_vals = [macro_f1(pf[fo == f], y_oof[fo == f]) for f in np.unique(fo)]
            s = float(np.mean(cv_vals))
            if s > best_cv_f + 1e-4:
                best_cv_f, best_am, best_ac = s, am, ac
    p_oof_f = fuse(p_oof, mp_oof, cp_oof, best_am, best_ac)
    p_test_f = fuse(test_p, test_mp, test_cp, best_am, best_ac)
    print(f"fused OOF macro-F1 (alpha_mat={best_am:.2f}, alpha_cond={best_ac:.2f}): {macro_f1(p_oof_f, y_oof):.4f}")

    # Label-free material smoothing inside object groups (validated on grouped OOF)
    groups_oof = groups[valid_mask]
    best_sm_w, s_smooth = 0.0, macro_f1(p_oof_f, y_oof)
    if CFG.test_smooth:
        for w in [0.25, 0.50, 0.75]:
            po, mpo = smooth_material(p_oof, mp_oof, groups_oof, w)
            pf = fuse(po, mpo, cp_oof, best_am, best_ac)
            s = macro_f1(pf, y_oof)
            if s > s_smooth + 1e-5:
                s_smooth, best_sm_w = s, w
        print(f"object-group material smoothing: w={best_sm_w:.2f} OOF {s_smooth:.4f}")
        if best_sm_w > 0:
            pts, mts = smooth_material(test_p, test_mp, test_groups, best_sm_w)
            p_test_f = fuse(pts, mts, test_cp, best_am, best_ac)
            p_oof_f = fuse(*smooth_material(p_oof, mp_oof, groups_oof, best_sm_w), cp_oof, best_am, best_ac)

    # Evaluate post-processing strictly via nested OOF CV
    train_prior = np.bincount(y_all, minlength=20).astype(np.float64)
    train_prior = train_prior / train_prior.sum()

    s_plain = macro_f1(p_oof_f, y_oof)
    best_prior_tau, s_prior = 0.0, s_plain
    for tau in [0.15, 0.30, 0.45, 0.60]:
        cv_vals = [
            f1_score(y_oof[fo == f],
                     (np.log(p_oof_f[fo == f] + 1e-12) - tau * np.log(train_prior + 1e-12)[None, :]).argmax(1),
                     average="macro", zero_division=0)
            for f in np.unique(fo)
        ]
        s = float(np.mean(cv_vals))
        if s > s_prior:
            s_prior, best_prior_tau = s, tau

    oof_counts = np.bincount(y_oof, minlength=20)
    best_sink_tau, s_sink = 1.0, -1.0
    for tau in [0.6, 0.8, 1.0, 1.2]:
        s = macro_f1(sinkhorn(p_oof_f, oof_counts, tau=tau), y_oof)
        if s > s_sink:
            s_sink, best_sink_tau = s, tau

    best_hier_tau, s_hier = 0.8, -1.0
    for tau in [0.6, 0.8, 1.0]:
        pred_h = hier_assign(p_oof_f, oof_counts, tau=tau)
        s = float(f1_score(y_oof, pred_h, average="macro", zero_division=0))
        if s > s_hier:
            s_hier, best_hier_tau = s, tau

    mat_acc = float(((p_oof_f.reshape(-1, 10, 2).sum(2).argmax(1)) == (y_oof // 2)).mean())
    cond_acc = float(((p_oof_f.reshape(-1, 10, 2).sum(1).argmax(1)) == (y_oof % 2)).mean())
    print(f"OOF plain {s_plain:.4f} | prior_adj(tau={best_prior_tau:.2f}) {s_prior:.4f} "
          f"| sinkhorn(tau={best_sink_tau:.1f}) {s_sink:.4f} | hier(tau={best_hier_tau:.1f}) {s_hier:.4f}")
    print(f"OOF material_acc {mat_acc:.4f} | condition_acc {cond_acc:.4f}")

    target = estimate_counts(np.bincount(y_all, minlength=20), len(test_df))
    pred_plain = p_test_f.argmax(1)
    pred_prior = (np.log(p_test_f + 1e-12) - best_prior_tau * np.log(train_prior + 1e-12)[None, :]).argmax(1)
    pred_sink = sinkhorn(p_test_f, target, tau=best_sink_tau).argmax(1)
    pred_hier = hier_assign(p_test_f, target, tau=best_hier_tau, verbose=True)

    variants = {
        "plain": (s_plain, pred_plain),
        "prior_adj": (s_prior, pred_prior),
        "sinkhorn": (s_sink, pred_sink),
        "hier": (s_hier, pred_hier),
    }
    for nm, (_, pr) in variants.items():
        pd.DataFrame({"id": test_df["id"], "label": pr.astype(int)}).to_csv(RUN / f"submission_{nm}.csv", index=False)

    pick = max(variants, key=lambda k: variants[k][0])
    if variants[pick][0] <= s_plain + 0.0015:
        pick = "plain"
    final = variants[pick][1]
    sub = pd.DataFrame({"id": test_df["id"], "label": final.astype(int)})
    sub.to_csv(OUT / "submission.csv", index=False)
    sub.to_csv(RUN / "submission.csv", index=False)
    print(f"\nselected: {pick} | OOF {variants[pick][0]:.4f}")
    print("rows:", len(sub), "unique ids:", sub["id"].nunique(),
          "label range:", int(sub["label"].min()), int(sub["label"].max()))
    print("test pred counts:", np.bincount(final, minlength=20).tolist())

    # hard format gate
    assert len(sub) == len(test_df)
    assert sub["id"].is_unique
    assert sub["label"].between(0, CFG.n_classes - 1).all()
    assert set(sub["id"]) == set(test_df["id"])
    ss_path = DATA / "sample_submission.csv"
    if ss_path.exists():
        ss = pd.read_csv(ss_path)
        if len(ss) == len(sub):
            assert list(ss["id"]) == list(sub["id"]), "order/id mismatch vs sample_submission.csv"
            assert list(ss.columns[:2]) == ["id", "label"]
            print("format gate: OK against sample_submission.csv")

    arr_path = RUN / "oof_arrays.npz"
    np.savez_compressed(
        arr_path, oof_p=p_oof, oof_mp=mp_oof, oof_cp=cp_oof, y=y_oof, folds=fo,
        test_p=test_p, test_mp=test_mp, test_cp=test_cp,
        alpha_mat=np.float32(best_am), alpha_cond=np.float32(best_ac),
        target_counts=target, pred_plain=pred_plain, pred_prior=pred_prior,
        pred_sinkhorn=pred_sink, pred_hier=pred_hier,
    )
    print("saved arrays:", arr_path)
    print("\nclassification report (OOF, fused):")
    print(classification_report(y_oof, p_oof_f.argmax(1),
                                target_names=classes_df.sort_values("label")["class_name"].tolist(),
                                digits=4, zero_division=0))
    return sub


submission = build_submission()
print("\nDONE. submission.csv written to", OUT)
