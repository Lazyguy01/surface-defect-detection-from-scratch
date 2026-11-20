"""Model-free near-duplicate audit of the training set at 32x32 grayscale.

For each train image find its most similar other train image (cosine on
normalized 32x32 grayscale, mean/std standardised) and report how similarity
relates to label agreement.  Also builds duplicate groups and checks whether
they straddle the competition 5-fold split.
"""
import numpy as np, pandas as pd, time
from PIL import Image
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).parent / "nppe-1-26-t-3-dl-gen-ai"
N = 40  # 40x40 grayscale


def feats(ids, folder):
    F = np.empty((len(ids), N * N), np.float32)
    for i, img_id in enumerate(ids):
        with Image.open(folder / f"{img_id}.jpg") as im:
            a = np.asarray(im.convert("L").resize((N, N), Image.BILINEAR), np.float32) / 255.0
        a = a.ravel()
        a = (a - a.mean()) / (a.std() + 1e-6)
        F[i] = a / (np.linalg.norm(a) + 1e-9)
        if (i + 1) % 2000 == 0:
            print("  ", i + 1, "/", len(ids), flush=True)
    return F


def main():
    tr = pd.read_csv(ROOT / "train.csv")
    ids = tr["id"].tolist(); y = tr["label"].values
    print("loading", len(ids), flush=True)
    t = time.time()
    F = feats(ids, ROOT / "train")
    print("features", F.shape, f"{time.time()-t:.1f}s", flush=True)

    # exact duplicate ids / bytes
    import hashlib
    md5 = {}
    for i in ids[:0]:
        pass
    # pairwise top-2 similarity in chunks
    n = len(F)
    best = np.full(n, -2.0, np.float32)
    second = np.full(n, -2.0, np.float32)
    arg = np.zeros(n, np.int64)
    arg2 = np.zeros(n, np.int64)
    t = time.time()
    for s in range(0, n, 512):
        sim = F[s:s + 512] @ F.T
        for j in range(sim.shape[0]):
            sim[j, s + j] = -2
        idx = np.argpartition(-sim, 2, axis=1)[:, :2]
        for j in range(sim.shape[0]):
            a, b = idx[j]
            if sim[j, a] < sim[j, b]:
                a, b = b, a
            arg[s + j] = a; best[s + j] = sim[j, a]
            arg2[s + j] = b; second[s + j] = sim[j, b]
    print("nn search", f"{time.time()-t:.1f}s", flush=True)

    mat = y // 2
    print("\ncosine similarity distribution of nearest neighbour")
    for q in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]:
        print(f"  p{q:3d} {np.percentile(best, q):.4f}")
    print("\nthreshold  count     frac   same_class  same_material")
    for th in [0.999, 0.995, 0.99, 0.98, 0.97, 0.95, 0.92, 0.90, 0.85]:
        m = best >= th
        print(f"  {th:.3f}   {m.sum():5d}  {m.mean():.4f}   "
              f"{(y[arg][m] == y[m]).mean() if m.any() else 0:.4f}       "
              f"{(mat[arg][m] == mat[m]).mean() if m.any() else 0:.4f}")

    # groups at a conservative threshold
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    for th in [0.98, 0.95, 0.92]:
        rows, cols = [], []
        for s in range(0, n, 512):
            sim = F[s:s + 512] @ F.T
            for j in range(sim.shape[0]):
                ii = np.where(sim[j] >= th)[0]
                ii = ii[ii != s + j]
                rows.extend([s + j] * len(ii)); cols.extend(ii.tolist())
        g = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        nc, lab = connected_components(g, directed=False)
        sizes = np.bincount(lab)
        # purity of groups w.r.t. class
        df = pd.DataFrame({"g": lab, "y": y})
        purity = df.groupby("g")["y"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
        big = sizes[lab] > 1
        print(f"\nth={th}: groups={nc} multi_frac={big.mean():.4f} max={sizes.max()} "
              f"p99={np.percentile(sizes,99):.0f}")
        if big.any():
            print(f"   purity of multi-image groups: mean={purity[sizes[lab]>1].mean():.4f} "
                  f"frac_pure={(purity[sizes[lab]>1]>0.99).mean():.4f}")
        # fold straddling
        skf = StratifiedKFold(5, shuffle=True, random_state=42)
        folds = np.zeros(n, int)
        for f, (_, va) in enumerate(skf.split(np.zeros(n), y)):
            folds[va] = f
        cross = df.groupby("g")["y"].size()
        # a group straddles folds if >1 unique fold
        gf = pd.DataFrame({"g": lab, "f": folds}).groupby("g")["f"].nunique()
        leaked = (gf > 1) & (sizes > 1)
        n_leak_imgs = sizes[gf[gf > 1].index].sum()
        print(f"   multi-image groups straddling folds: {leaked.sum()}  images={n_leak_imgs} "
              f"({n_leak_imgs/n:.4f})")


if __name__ == "__main__":
    main()
