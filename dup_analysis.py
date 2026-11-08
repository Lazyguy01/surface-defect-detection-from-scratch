import numpy as np, pandas as pd, os, sys
from PIL import Image
from pathlib import Path

ROOT = Path(__file__).parent / "nppe-1-26-t-3-dl-gen-ai"
train = pd.read_csv(ROOT / "train.csv"); test = pd.read_csv(ROOT / "test.csv")

def hashes(ids, folder, tag):
    n = len(ids)
    H = np.zeros((n, 64), dtype=np.uint8)
    ok = np.ones(n, dtype=bool)
    for i, img_id in enumerate(ids):
        p = folder / f"{img_id}.jpg"
        try:
            with Image.open(p) as im:
                g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
            H[i] = (g[:, 1:] > g[:, :-1]).flatten()
        except Exception as e:
            print("ERR", p, e, flush=True); ok[i] = False
        if (i + 1) % 2000 == 0:
            print(tag, i + 1, "/", n, flush=True)
    return H, ok

print("hashing train...", flush=True)
Htr, oktr = hashes(train["id"].tolist(), ROOT / "train", "train")
print("hashing test...", flush=True)
Hte, okte = hashes(test["id"].tolist(), ROOT / "test", "test")
np.savez_compressed(Path(__file__).parent / "hashes.npz", Htr=Htr, Hte=Hte, oktr=oktr, okte=okte,
                    ytr=train["label"].values, tr_ids=train["id"].values, te_ids=test["id"].values)
print("saved hashes", Htr.shape, Hte.shape)

def nn_dist(q, r, exclude_self=False, chunk=256):
    q = q.astype(np.int16); r = r.astype(np.int16)
    mins = np.zeros(len(q), dtype=np.int16); arg = np.zeros(len(q), dtype=np.int64)
    for s in range(0, len(q), chunk):
        d = (q[s:s+chunk, None, :] != r[None, :, :]).sum(2)
        if exclude_self:
            for j in range(d.shape[0]):
                d[j, s+j] = 999
        arg[s:s+chunk] = d.argmin(1); mins[s:s+chunk] = d.min(1)
    return mins, arg

print("nearest neighbours...", flush=True)
tr_nn, tr_arg = nn_dist(Htr, Htr, exclude_self=True)
te_nn, te_arg = nn_dist(Hte, Htr)
for name, arr in [("train->train", tr_nn), ("test->train", te_nn)]:
    print(name, "min", arr.min(), "p1", np.percentile(arr,1), "p5", np.percentile(arr,5),
          "p25", np.percentile(arr,25), "median", np.median(arr),
          "frac<=2", (arr<=2).mean(), "frac<=4", (arr<=4).mean(),
          "frac<=6", (arr<=6).mean(), "frac<=8", (arr<=8).mean(), "frac<=10", (arr<=10).mean())

y = train["label"].values
for th in [4, 6, 8, 10]:
    close = tr_nn <= th
    same_mat = (y[tr_arg] // 2) == (y // 2)
    same_cls = y[tr_arg] == y
    print(f"train pairs <= {th}: {close.mean():.4f}  same_material {same_mat[close].mean():.4f}  same_class {same_cls[close].mean():.4f}")
    close_t = te_nn <= th
    print(f"test  pairs <= {th}: {close_t.mean():.4f}")

# connected components on train graph at threshold 8
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
for th in [6, 8, 10]:
    # build edges via chunks to avoid full matrix
    rows=[]; cols=[]
    for s in range(0, len(Htr), 512):
        d = (Htr[s:s+512, None, :].astype(np.int16) != Htr[None, :, :].astype(np.int16)).sum(2)
        for j in range(d.shape[0]):
            idx = np.where(d[j] <= th)[0]
            idx = idx[idx != s+j]
            if len(idx):
                rows.extend([s+j]*len(idx)); cols.extend(idx.tolist())
        if s % 2048 == 0: print("graph", th, s, flush=True)
    g = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(Htr), len(Htr)))
    ncomp, lab = connected_components(g, directed=False)
    sizes = np.bincount(lab)
    print(f"th={th}: components={ncomp} singleton={np.sum(sizes==1)} max={sizes.max()} "
          f"p95={np.percentile(sizes,95):.0f} frac_in_multi={(sizes[lab]>1).mean():.4f}")
