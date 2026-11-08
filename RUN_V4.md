# NPPE1-26T3-DLGenAI — v4 Fixed Run Guide

**Upload to Kaggle:** `nppe1_v4_solution.ipynb`  
**Recommended Kaggle Settings:** Accelerator = **GPU T4 x2** (or P100), Persistence = No persistence (ok, fits in 1 session), Internet = **OFF**, Dataset = `nppe-1-26-t-3-dl-gen-ai`.

---

## What Was Fixed Before Your First v4 Run

1. **Float32 mean/std overflow fixed** -> computes exact `float64` dataset mean `[0.5481, 0.5037, 0.4518]` and std `[0.2106, 0.2011, 0.2083]` (previous v3/v4 collapsed to `[0.30, 0.30, 0.30]` / `[0.20, 0.20, 0.20]`).
2. **Condition head fusion inversion fixed** -> `head_cond` targets `is_defect` (1 = defect, 0 = no_defect), and `fuse()` blends defect probability directly into even slots (`2*m`) and `1 - p` into odd slots (`2*m + 1`).
3. **Defect-destroying augmentations removed** -> removed `RandomErasing`, `CutMix`, `GaussianBlur`, `grayscale`, `posterize`, `solarize`, and tight `0.55` crops. Uses exact 8-way D4 symmetry, gentle crops (`0.84–1.0`, 20% untouched sharp pixels), and camera lighting jitter.
4. **High-resolution stem + Multi-Scale `Avg + Std + Max` pooling + CBAM Spatial Attention** -> preserves 1–2px hairline scratches while extracting surface roughness statistics across Stages 2, 3, and 4.
5. **Fast GPU-vectorized augmentations & TTA** -> eliminates CPU PIL bottlenecks so 4 diverse 5-fold architectures (`SEResNet34CBAM`, `SEConvNeXtBN`, `SEDenseNet121`, `HighResSEResNet`) × `120` epochs + 15-epoch consensus pseudo-labeling fit inside **`time_budget_min = 420` (7h)** safely inside a single Kaggle Commit (~5–6h expected runtime).

---

## How to Run

1. Upload `nppe1_v4_solution.ipynb` to Kaggle, enable **GPU T4 x2**, turn **Internet OFF**, attach competition data.
2. **(Optional 1-minute check)** In `CELL 1`, set `debug = True`, run all cells to verify GPU/data paths end to end, then set `debug = False`.
3. **(Full run)** Leave `debug = False` and click **Save & Run All (Commit)**.
   - Trains 5 folds × 120 epochs each of `seresnet34`, `convnext`, `densenet121`, and `highres_resnet` (2x spatial resolution `112->56->28->14` for hairline defects).
   - Runs OOF-gated 15-epoch consensus pseudo-labeling on `seresnet34`, `convnext`, and `densenet121`.
   - Blends all completed architectures via OOF macro-F1 and builds `/kaggle/working/submission.csv`.
4. Submit `/kaggle/working/submission.csv` (and check `/kaggle/working/v4_fixed/submission_{plain,sinkhorn,hier,prior_adj}.csv` if you want to compare post-processing variants on your remaining daily submissions).
