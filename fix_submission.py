"""Rebuild the submission from the saved fold arrays, comparing post-processing variants.

Usage:
    python3 fix_submission.py oof_arrays.npz

The Kaggle notebook wrote /kaggle/working/oof_arrays.npz. Download it from the
notebook Output tab and pass its path here.  No retraining is needed.
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score, classification_report

HERE = Path(__file__).parent
DATA = HERE / "nppe-1-26-t-3-dl-gen-ai"


def fuse_condition(p, cp, alpha):
    p_mat = p.reshape(len(p), 10, 2).sum(-1)
    p_factor = np.stack([p_mat * cp, p_mat * (1.0 - cp)], axis=-1).reshape(len(p), 20)
    p_factor = p_factor / (p_factor.sum(1, keepdims=True) + 1e-12)
    q = p * np.power(p_factor + 1e-9, alpha)
    return q / q.sum(1, keepdims=True)


def score(p, y):
    return f1_score(y, p.argmax(1), average="macro")


def tune_pair_bias(p, y, iters=3):
    bias = np.zeros(20)
    best = score(p * np.exp(bias), y)
    grid = np.linspace(-0.8, 0.8, 33)
    for _ in range(iters):
        improved = False
        for m in range(10):
            base = bias.copy()
            local_best, local_t = best, 0.0
            for t in grid:
                b = base.copy(); b[2*m] = t; b[2*m+1] = -t
                s = score(p * np.exp(b), y)
                if s > local_best + 1e-6:
                    local_best, local_t = s, t
            if local_best > best + 1e-6:
                bias[2*m] = local_t; bias[2*m+1] = -local_t
                best = local_best; improved = True
        if not improved:
            break
    return bias, best


def tune_class_bias(p, y, init, iters=2):
    bias = init.copy()
    best = score(p * np.exp(bias), y)
    grid = np.linspace(-0.5, 0.5, 21)
    for _ in range(iters):
        improved = False
        for c in range(20):
            base = bias.copy(); cur = base[c]
            local_best, local_v = best, cur
            for v in grid:
                b = base.copy(); b[c] = v
                s = score(p * np.exp(b), y)
                if s > local_best + 1e-6:
                    local_best, local_v = s, v
            if local_best > best + 1e-6:
                bias[c] = local_v; best = local_best; improved = True
        if not improved:
            break
    return bias, best


def material_topk(p, target_defect_counts, use_pred_material=True):
    """Assign labels so each material has exactly its target defect count.

    Material is taken from the argmax of the 10-way material distribution
    (materials are easy); the defect/no-defect decision is then the top-k
    ranking inside each predicted material.
    """
    n = len(p)
    p3 = p.reshape(n, 10, 2)
    mat = p3.sum(-1).argmax(1)
    cond_prob = p3[:, :, 0] / (p3.sum(-1) + 1e-12)
    pred = np.zeros(n, dtype=np.int64)
    for m in range(10):
        idx = np.where(mat == m)[0]
        k = int(target_defect_counts[m])
        if len(idx) == 0:
            continue
        order = idx[np.argsort(-cond_prob[idx])]
        pred[order[:k]] = 2 * m
        pred[order[k:]] = 2 * m + 1
    return pred


def global_hard_counts(p, target_counts):
    """Optimal balanced assignment via LP (transportation problem)."""
    from scipy.optimize import linprog
    import scipy.sparse as sp
    n, c = p.shape
    cost = -np.log(p + 1e-12).ravel()
    rows, cols, vals = [], [], []
    # each image gets one label
    for i in range(n):
        for j in range(c):
            rows.append(i); cols.append(i*c+j); vals.append(1.0)
    # each class gets target count
    for j in range(c):
        for i in range(n):
            rows.append(n+j); cols.append(i*c+j); vals.append(1.0)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n+c, n*c))
    b = np.concatenate([np.ones(n), np.asarray(target_counts, dtype=float)])
    res = linprog(cost, A_eq=A, b_eq=b, bounds=(0, 1), method="highs")
    if not res.success:
        print("LP failed:", res.message)
        return None
    x = res.x.reshape(n, c)
    return x.argmax(1)


def cv_score(fn, p, y, folds, n_folds=5):
    vals = []
    for f in range(n_folds):
        va = folds == f
        tr = ~va
        if va.sum() == 0 or tr.sum() == 0:
            continue
        # fn returns a prediction for p[va], fitted on p[tr], y[tr]
        pred = fn(p[tr], y[tr], p[va])
        vals.append(f1_score(y[va], pred, average="macro"))
    return float(np.mean(vals)) if vals else float("nan")


def bias_fn(p_tr, y_tr, p_va):
    b, _ = tune_pair_bias(p_tr, y_tr)
    b2, _ = tune_class_bias(p_tr, y_tr, b)
    return (p_va * np.exp(b2)).argmax(1)


def pair_bias_fn(p_tr, y_tr, p_va):
    b, _ = tune_pair_bias(p_tr, y_tr)
    return (p_va * np.exp(b)).argmax(1)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    z = np.load(sys.argv[1])
    print("keys:", list(z.keys()))
    y = z["y"].astype(np.int64)
    folds = z["folds"].astype(np.int64)
    oof_p = z["oof_p"].astype(np.float64)
    oof_cp = z["oof_cp"].astype(np.float64)
    test_p = z["test_p"].astype(np.float64)
    test_cp = z["test_cp"].astype(np.float64)
    done = z["done_folds"].tolist() if "done_folds" in z else sorted(set(folds.tolist()))
    mask = np.isin(folds, done)
    p = oof_p[mask]; cp = oof_cp[mask]; yy = y[mask]; ff = folds[mask]
    alpha = float(z["best_alpha"]) if "best_alpha" in z else 0.1
    print(f"OOF samples {len(yy)} folds {done} alpha {alpha}")
    p = fuse_condition(p, cp, alpha)
    tp = fuse_condition(test_p, test_cp, alpha)

    print("\n--- OOF scores ---")
    raw = score(p, yy)
    print(f"raw argmax            {raw:.4f}")
    b_pair, s_pair = tune_pair_bias(p, yy)
    print(f"pair bias (fit all)   {s_pair:.4f}")
    b_cls, s_cls = tune_class_bias(p, yy, b_pair)
    print(f"pair+class (fit all)  {s_cls:.4f}")
    cv_raw = cv_score(lambda a,b,c: c.argmax(1), p, yy, ff)
    cv_pair = cv_score(pair_bias_fn, p, yy, ff)
    cv_cls = cv_score(bias_fn, p, yy, ff)
    print(f"5-fold CV raw         {cv_raw:.4f}")
    print(f"5-fold CV pair        {cv_pair:.4f}")
    print(f"5-fold CV pair+class  {cv_cls:.4f}")

    # condition fusion alpha check
    print("\n--- fusion alpha OOF ---")
    for a in [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]:
        print(f"alpha {a:.1f}: {score(fuse_condition(p, cp, a), yy):.4f}")

    # target counts from train proportions
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    train_counts = np.bincount(train["label"].values, minlength=20).astype(float)
    target = train_counts * (len(test) / len(train))
    target = np.floor(target).astype(int)
    rem = len(test) - target.sum()
    if rem > 0:
        frac = train_counts * (len(test) / len(train)) - np.floor(train_counts * (len(test) / len(train)))
        target[np.argsort(-frac)[:rem]] += 1
    print("\ntarget counts:", target.tolist())

    # per-material top-k on OOF
    target_defect = target[0::2]
    oof_pred_topk = material_topk(p, target_defect)
    s_topk = f1_score(yy, oof_pred_topk, average="macro")
    print(f"OOF material-topk     {s_topk:.4f}")

    # global hard counts on OOF (may be slow)
    print("\nrunning global hard-count LP on OOF (this can take a minute)...")
    oof_pred_hard = global_hard_counts(p, np.bincount(yy, minlength=20))
    if oof_pred_hard is not None:
        s_hard = f1_score(yy, oof_pred_hard, average="macro")
        print(f"OOF global-hard-count {s_hard:.4f}")

    # choose test variant by CV score (conservative)
    variants = {}
    variants["plain"] = tp.argmax(1)
    variants["pair_bias"] = (tp * np.exp(b_pair * 0.8)).argmax(1)
    variants["pair_class_bias"] = (tp * np.exp(b_cls * 0.6)).argmax(1)
    variants["material_topk"] = material_topk(tp, target_defect)
    print("\ngenerating test variants...")
    hard = global_hard_counts(tp, target)
    if hard is not None:
        variants["global_hard"] = hard

    for name, pred in variants.items():
        counts = np.bincount(pred, minlength=20)
        print(f"{name:18s} counts={counts.tolist()}")

    # default: plain if CV says calibration is not clearly better
    best_name = "plain"
    if cv_cls > cv_raw + 0.005:
        best_name = "pair_class_bias"
    elif cv_pair > cv_raw + 0.005:
        best_name = "pair_bias"
    print(f"\nselected by CV: {best_name}")
    pred = variants[best_name]
    sub = pd.DataFrame({"id": test["id"], "label": pred.astype(int)})
    out = HERE / "submission_fixed.csv"
    sub.to_csv(out, index=False)
    print("saved", out, "rows", len(sub))

    # also save every variant, so a different choice can be submitted
    for name, pred in variants.items():
        pd.DataFrame({"id": test["id"], "label": pred.astype(int)}).to_csv(
            HERE / f"submission_{name}.csv", index=False
        )
    print("saved all variants")


if __name__ == "__main__":
    main()
