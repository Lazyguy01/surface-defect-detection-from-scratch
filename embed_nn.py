"""Compare train<->train and test->train nearest-neighbour distances using a
trained checkpoint as a feature extractor.  Decides whether the test set shares
physical samples (near-duplicates) with train.

Usage: python3 embed_nn.py [n_train] [n_test]
"""
import sys, time, math
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from pathlib import Path

ROOT = Path(__file__).parent / "nppe-1-26-t-3-dl-gen-ai"
torch.set_num_threads(4)
DEV = "cpu"

# ---------------- model (from the 0.40 notebook, MultiScaleSEResNet depth 34) ----
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 8), channels),
            nn.Sigmoid(),
        )
    def forward(self, x):
        b, c, _, _ = x.shape
        return x * self.fc(x).view(b, c, 1, 1)

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.se = SEBlock(planes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
    def forward(self, x):
        r = x
        o = self.relu(self.bn1(self.conv1(x)))
        o = self.bn2(self.conv2(o))
        o = self.se(o)
        if self.downsample is not None:
            r = self.downsample(x)
        return self.relu(o + r)

class CatAvgMaxPool(nn.Module):
    def forward(self, x):
        return torch.cat([F.adaptive_avg_pool2d(x, 1).flatten(1),
                          F.adaptive_max_pool2d(x, 1).flatten(1)], 1)

class MultiScaleSEResNet(nn.Module):
    def __init__(self, depth=34, num_classes=20, num_materials=10, num_conditions=2, dropout=0.3):
        super().__init__()
        layers = [3, 4, 6, 3] if depth == 34 else [2, 2, 2, 2]
        self.in_planes = 64
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(64, layers[0], 1)
        self.layer2 = self._make_layer(128, layers[1], 2)
        self.layer3 = self._make_layer(256, layers[2], 2)
        self.layer4 = self._make_layer(512, layers[3], 2)
        self.pool3, self.pool4 = CatAvgMaxPool(), CatAvgMaxPool()
        f_dim = 1536
        self.head_mat = nn.Sequential(nn.Linear(f_dim, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, num_materials))
        self.head_cond = nn.Sequential(nn.Linear(f_dim, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, num_conditions))
        self.head_joint = nn.Sequential(nn.Linear(f_dim, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(dropout), nn.Linear(512, num_classes))
    def _make_layer(self, planes, blocks, stride):
        ds = None
        if stride != 1 or self.in_planes != planes:
            ds = nn.Sequential(nn.Conv2d(self.in_planes, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))
        ls = [BasicBlock(self.in_planes, planes, stride, ds)]
        self.in_planes = planes
        for _ in range(1, blocks):
            ls.append(BasicBlock(planes, planes, 1, None))
        return nn.Sequential(*ls)
    def features(self, x):
        x = self.maxpool(self.stem(x))
        x = self.layer1(x); x = self.layer2(x)
        l3 = self.layer3(x); l4 = self.layer4(l3)
        return torch.cat([self.pool3(l3), self.pool4(l4)], 1)


def load_ckpt(path):
    import zipfile
    src = Path(path)
    if src.is_dir():
        out = "/tmp/opencode/_ck.pt"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
            for p in sorted(src.rglob("*")):
                if p.is_file():
                    zi = zipfile.ZipInfo("ck/" + str(p.relative_to(src)), (2020, 1, 1, 0, 0, 0))
                    z.writestr(zi, p.read_bytes())
        src = out
    sd = torch.load(src, map_location="cpu", weights_only=True)
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


MEAN = np.array([0.5, 0.5, 0.5], np.float32).reshape(1, 1, 3)
STD = np.array([0.25, 0.25, 0.25], np.float32).reshape(1, 1, 3)


@torch.no_grad()
def embed(model, ids, folder, bs=24):
    out = []
    t0 = time.time()
    for s in range(0, len(ids), bs):
        ims = []
        for i in ids[s:s + bs]:
            with Image.open(folder / f"{i}.jpg") as im:
                im = im.convert("RGB")
                if im.size != (224, 224):
                    im = im.resize((224, 224), Image.BILINEAR)
                a = np.asarray(im, np.float32) / 255.0
            ims.append(((a - MEAN) / STD).transpose(2, 0, 1))
        x = torch.from_numpy(np.ascontiguousarray(np.stack(ims)))
        out.append(model.features(x).numpy())
        if s == 0:
            pass
        if (s // bs) % 10 == 0:
            done = min(s + bs, len(ids))
            print(f"  {done}/{len(ids)}  {done/(time.time()-t0):.2f} img/s", flush=True)
    return np.concatenate(out, 0).astype(np.float32)


def nn_stats(q, r, exclude_self=False, chunk=256):
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
    rn = r / (np.linalg.norm(r, axis=1, keepdims=True) + 1e-9)
    mins = np.empty(len(q), np.float32)
    args = np.empty(len(q), np.int64)
    for s in range(0, len(q), chunk):
        sim = qn[s:s + chunk] @ rn.T
        if exclude_self:
            for j in range(sim.shape[0]):
                sim[j, s + j] = -2
        args[s:s + chunk] = sim.argmax(1)
        mins[s:s + chunk] = 1.0 - sim.max(1)
    return mins, args


def describe(name, d):
    qs = [0, 1, 5, 10, 25, 50]
    print(f"{name:22s} n={len(d)} " + " ".join(f"p{p}={np.percentile(d,p):.4f}" for p in qs)
          + f" frac<0.02={(d<0.02).mean():.4f} <0.05={(d<0.05).mean():.4f} <0.10={(d<0.10).mean():.4f}")


if __name__ == "__main__":
    n_tr = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    n_te = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    rng = np.random.default_rng(0)
    tr = pd.read_csv(ROOT / "train.csv")
    te = pd.read_csv(ROOT / "test.csv")
    tri = rng.choice(len(tr), min(n_tr, len(tr)), replace=False)
    tei = rng.choice(len(te), min(n_te, len(te)), replace=False)
    tr_ids = tr["id"].iloc[tri].tolist(); te_ids = te["id"].iloc[tei].tolist()
    y = tr["label"].values[tri]

    model = MultiScaleSEResNet(depth=34)
    model.load_state_dict(load_ckpt(Path(__file__).parent / "results/best_model_fold_0"), strict=True)
    model.eval()

    print("embedding train...", flush=True)
    Etr = embed(model, tr_ids, ROOT / "train")
    print("embedding test...", flush=True)
    Ete = embed(model, te_ids, ROOT / "test")
    np.savez_compressed(Path(__file__).parent / "embeddings.npz", Etr=Etr, Ete=Ete, tri=tri, tei=tei, y=y)

    d_tt, a_tt = nn_stats(Etr, Etr, exclude_self=True)
    d_te, a_te = nn_stats(Ete, Etr)
    describe("train->train", d_tt)
    describe("test->train", d_te)
    same = y[a_tt] == y
    if False:
        pass
    for th in [0.02, 0.05, 0.10]:
        m = d_tt < th
        print(f"train NN < {th}: frac={m.mean():.4f} same_label={same[m].mean():.4f}")
    # nearest-neighbour label agreement for very close test images is unknown,
    # but we can at least see the spike structure.
