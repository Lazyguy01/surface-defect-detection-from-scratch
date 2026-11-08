"""Diagnose train/test domain shift and near-duplicate structure."""
import os
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).parent / "nppe-1-26-t-3-dl-gen-ai"
train = pd.read_csv(ROOT / "train.csv")
test = pd.read_csv(ROOT / "test.csv")
print("train", len(train), "test", len(test))
print("train label sequence head:", train["label"].values[:40].tolist())
print("train label runs:", end=" ")
runs = 1
for a, b in zip(train["label"].values[:-1], train["label"].values[1:]):
    if a != b:
        runs += 1
print(runs, "runs for", len(train), "rows (random ~", len(train) * 19 / 20, ")")


def dhash(img, size=8):
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).flatten()


def stats_for(ids, folder):
    n = len(ids)
    out = {
        "mean_r": np.zeros(n), "mean_g": np.zeros(n), "mean_b": np.zeros(n),
        "std_r": np.zeros(n), "std_g": np.zeros(n), "std_b": np.zeros(n),
        "sat": np.zeros(n), "lap": np.zeros(n), "filesize": np.zeros(n),
        "gray_frac": np.zeros(n),
    }
    hashes = np.zeros((n, 64), dtype=np.uint8)
    thumbs = np.zeros((n, 16, 16, 3), dtype=np.float32)
    for i, img_id in enumerate(ids):
        p = folder / f"{img_id}.jpg"
        out["filesize"][i] = os.path.getsize(p)
        with Image.open(p) as im:
            im = im.convert("RGB")
            arr = np.asarray(im.resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
            hashes[i] = dhash(im, 8)
            thumbs[i] = np.asarray(im.resize((16, 16), Image.BILINEAR), dtype=np.float32) / 255.0
        out["mean_r"][i], out["mean_g"][i], out["mean_b"][i] = arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean()
        out["std_r"][i], out["std_g"][i], out["std_b"][i] = arr[..., 0].std(), arr[..., 1].std(), arr[..., 2].std()
        mx, mn = arr.max(2), arr.min(2)
        out["sat"][i] = (mx - mn).mean()
        g = arr.mean(2)
        lap = (4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
        out["lap"][i] = lap.var()
        d = np.abs(arr[..., 0] - arr[..., 1]) + np.abs(arr[..., 1] - arr[..., 2]) + np.abs(arr[..., 0] - arr[..., 2])
        out["gray_frac"][i] = (d < 0.02).mean()
        if (i + 1) % 2000 == 0:
            print("  ", folder.name, i + 1, "/", n, flush=True)
    return out, hashes, thumbs


STR = ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b", "sat", "lap", "filesize", "gray_frac"]

print("computing train stats...")
tr_stats, tr_hash, tr_thumb = stats_for(train["id"].tolist(), ROOT / "train")
print("computing test stats...")
te_stats, te_hash, te_thumb = stats_for(test["id"].tolist(), ROOT / "test")

print("\n%-10s %10s %10s %10s %10s" % ("stat", "train_mean", "test_mean", "train_std", "test_std"))
for k in STR:
    a, b = tr_stats[k], te_stats[k]
    print("%-10s %10.4f %10.4f %10.4f %10.4f" % (k, a.mean(), b.mean(), a.std(), b.std()))

# quantile shift
print("\nQuantiles (train | test):")
for k in ["mean_r", "mean_g", "mean_b", "sat", "lap", "filesize", "gray_frac"]:
    qs = [1, 5, 25, 50, 75, 95, 99]
    a = np.percentile(tr_stats[k], qs)
    b = np.percentile(te_stats[k], qs)
    print(k, " ".join(f"{x:.3f}|{y:.3f}" for x, y in zip(a, b)))

# Domain classifier: can we tell train from test?
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
n_tr = min(3000, len(train))
n_te = min(3000, len(test))
itr = rng.choice(len(train), n_tr, replace=False)
ite = rng.choice(len(test), n_te, replace=False)
X = np.concatenate([tr_thumb[itr].reshape(n_tr, -1), te_thumb[ite].reshape(n_te, -1)])
y = np.concatenate([np.zeros(n_tr), np.ones(n_te)])
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
auc = cross_val_score(clf, X, y, cv=3, scoring="roc_auc")
print("\nDomain classifier (16x16 RGB) AUC: %.4f +/- %.4f" % (auc.mean(), auc.std()))

# Pixel-level stats classifier
feat_tr = np.stack([tr_stats[k][itr] for k in STR], 1)
feat_te = np.stack([te_stats[k][ite] for k in STR], 1)
feat_tr[:, 8] = np.log1p(feat_tr[:, 8]); feat_te[:, 8] = np.log1p(feat_te[:, 8])
feat_tr[:, 7] = np.log1p(feat_tr[:, 7]); feat_te[:, 7] = np.log1p(feat_te[:, 7])
X2 = np.concatenate([feat_tr, feat_te]); y2 = np.concatenate([np.zeros(n_tr), np.ones(n_te)])
clf2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
auc2 = cross_val_score(clf2, X2, y2, cv=3, scoring="roc_auc")
print("Domain classifier (global stats) AUC: %.4f +/- %.4f" % (auc2.mean(), auc2.std()))

# Near-duplicate analysis with dHash
def nn_distances(query, ref, exclude_self=False, chunk=512):
    q = query.astype(np.int16)
    r = ref.astype(np.int16)
    mins = np.zeros(len(q), dtype=np.int16)
    argmins = np.zeros(len(q), dtype=np.int64)
    for s in range(0, len(q), chunk):
        d = (q[s:s + chunk, None, :] != r[None, :, :]).sum(2)
        if exclude_self:
            for j in range(d.shape[0]):
                d[j, s + j] = 999
        argmins[s:s + chunk] = d.argmin(1)
        mins[s:s + chunk] = d.min(1)
    return mins, argmins

print("\ndHash nearest-neighbour distances...")
tr_nn, _ = nn_distances(tr_hash, tr_hash, exclude_self=True)
te_nn, te_arg = nn_distances(te_hash, tr_hash)
for name, arr in [("train->train", tr_nn), ("test->train", te_nn)]:
    print(name, "min", arr.min(), "p1", np.percentile(arr, 1), "p5", np.percentile(arr, 5),
          "median", np.median(arr), "p95", np.percentile(arr, 95),
          "frac<=4", (arr <= 4).mean(), "frac<=8", (arr <= 8).mean(), "frac<=12", (arr <= 12).mean())

# Do near-duplicate test images agree with train labels? (diagnostic only)
if te_nn.min() <= 6:
    close = np.where(te_nn <= 6)[0]
    print("\nTest images with a train dHash neighbour <=6:", len(close))
    for j in close[:10]:
        print("  test", test['id'].iloc[j], "dist", te_nn[j], "train label", train['label'].iloc[te_arg[j]])

# Save montage
def montage():
    cols, rows = 8, 10
    cell = 112
    canvas = Image.new("RGB", (cols * cell, rows * cell), (255, 255, 255))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    # 2 per class from train
    picks = []
    for c in range(20):
        idx = train.index[train["label"] == c][:2].tolist()
        picks.extend(idx)
    # 40 random test
    picks_test = rng.choice(len(test), 40, replace=False)
    items = [(ROOT / "train" / f"{train['id'].iloc[i]}.jpg", f"T{c}") for i, c in zip(picks, np.repeat(np.arange(20), 2))]
    items += [(ROOT / "test" / f"{test['id'].iloc[i]}.jpg", "TEST") for i in picks_test]
    for k, (p, lab) in enumerate(items[: cols * rows]):
        r, c = divmod(k, cols)
        with Image.open(p) as im:
            im = im.convert("RGB").resize((cell, cell), Image.BILINEAR)
        canvas.paste(im, (c * cell, r * cell))
        draw.text((c * cell + 3, r * cell + 3), lab, fill=(255, 0, 0))
    canvas.save(Path(__file__).parent / "domain_montage.png")
    print("saved domain_montage.png")


montage()

# Save raw arrays for later
np.savez_compressed(
    Path(__file__).parent / "domain_stats.npz",
    train_hash=tr_hash, test_hash=te_hash, tr_nn=tr_nn, te_nn=te_nn, te_arg=te_arg,
    **{f"tr_{k}": v for k, v in tr_stats.items()},
    **{f"te_{k}": v for k, v in te_stats.items()},
)
print("saved domain_stats.npz")
