# NPPE1-26T3-DLGenAI — Notebook Evolution, Changes, Rationale, and `0.40685` Post-Mortem

This document records the complete engineering history before and through today's `0.40685` submission:
1. What each earlier notebook ([1-notebook-0.40score.txt](file://./workspace), [2-notebook-0.39score.ipynb](file://./workspace), [train_v3.py](file://./workspace), and the uploaded pre-fix `nppe1_v4_solution.ipynb`) actually did.
2. Which exact findings and bugs forced each change implemented in [train_v4.py](file://./workspace) / [nppe1_v4_solution.ipynb](file://./workspace).
3. What happened during the 7-hour Kaggle run (`OOF = 0.5341` vs `LB = 0.40685`), and what post-run forensic checks ruled out vs. what remains unresolved.

---

## 1. Score History Across All Runs

| Run | Source | Backbone & Training Setup | Validation / OOF Macro-F1 | Kaggle Public LB | Key Outcome / Bottleneck |
|---|---|---|---|---|---|
| **Run 1** | [1-notebook-0.40score.txt](file://./workspace) | `MultiScaleSEResNet` (`depth=34`, `23.06M` params), 45 ep, `bs=64`, `lr=1e-3`, `Cutout` (`p=0.30`) | `0.4624` printed *(unbiased Fold 0 `VAL[256]` = `0.4146`)* | **`0.40`** | Severe overfitting (`train loss ~0.75–0.78`, `val loss ~3.46–3.68`) + destructive Cutout + optimistic per-epoch `alpha` selection |
| **Run 2** | [2-notebook-0.39score.ipynb](file://./workspace) | `ResNet18DualPool` (`11.20M` params), 30 ep, `bs=32`, `lr=3e-4`, no Cutout, 20-way only | `0.4409` raw / `0.4508` calibrated | **`0.39`** | Undertrained (`30` epochs, `lr=3e-4`), aggressive `7×7 s=2 + MaxPool` stem, non-nested OOF calibration |
| **Run 3** | [train_v3.py](file://./workspace) / [make_notebook_v3.py](file://./workspace) | `SurfaceNet` (ResNet-18 + SE + 10-way `cond_head`), 80 ep, `MixUp` (`p=0.5`), `ema=0.999` | — *(bugged run)* | **`0.36`** | `float32` mean saturation bug (`~0.3037` collapsed stats) + **inverted `fuse_condition` polarity** |
| **Pre-fix v4** | Uploaded `nppe1_v4_solution.ipynb` *(before edits)* | `SurfaceNet` (`depth=18`), 130 ep, `rrc(0.55)`, RandAugment, RandomErasing, CutMix + MixUp (`0.60`), optional SimCLR (`use_ssl=False`) | *Not run on Kaggle* | *Fixed before running* | Inherited `float32` mean overflow + inverted `fuse()` polarity + defect-destroying augmentations + slow CPU PIL DataLoader |
| **Run 4 (`v4_fixed`)** | [train_v4.py](file://./workspace) / [nppe1_v4_solution.ipynb](file://./workspace) | `SEResNet34CBAM` (5/5 folds, `24.26M`) + `SEConvNeXtBN` (3/5 folds, `13.44M`), `120` ep (`time_budget_min=420`) | **`0.5341`** blended+fused (`0.5094` / `0.5090` base) | **`0.40685`** | Fixed normalization/head/augmentations, hit `420 min` budget on single GPU; **`-0.127` OOF-to-LB collapse** |

---

## 2. Detailed Findings That Forced Changes Before Run 4

### Finding 1 — `float32` Mean/Std Overflow (`train_v3.py` & Pre-Fix v4)
- **What the old code did:** Both [train_v3.py](file://./workspace) (`X_train[::...].astype(np.float32) / 255.0; .mean(0)`) and the uploaded pre-fix v4 notebook (`X_train[:: max(1, len(X_train) // 1500)].astype(np.float32) / 255.0`) accumulated tens of millions of RGB pixel values directly in `float32`.
- **Why it broke:** A single `float32` mantissa has ~7 decimal digits (`2^24 ≈ 1.67e7`). Summing `~75M` pixels (`1500 × 224 × 224`) in `float32` loses low-order additions once the running sum passes `~1.67e7`, collapsing channel means and stds (to `[0.3037, 0.3037, 0.3037]` in v3 logs / `[0.2024, 0.2024, 0.2024]` in initial v4).
- **What we implemented in [train_v4.py](file://./workspace):** Chunked `np.float64` sum and sum-of-squares accumulation (`chunk = X_train_np[s:s+512].astype(np.float64) / 255.0`), verified to produce exact dataset statistics:
  - `mean (float64): [0.5481, 0.5037, 0.4518]`
  - `std: [0.2106, 0.2011, 0.2083]`

### Finding 2 — Inverted Condition-Head Polarity (`train_v3.py` & Pre-Fix v4)
- **Dataset ground truth ([classes.csv](file://./workspace)):**
  - Even label `2*m` (`0, 2, 4, ..., 18`) = **`defect`**
  - Odd label `2*m + 1` (`1, 3, 5, ..., 19`) = **`no_defect`**
- **What the old code did:**
  - In [train_v3.py](file://./workspace) (`ta = (y_a % 2).float()`) and pre-fix v4 (`(ya % 2).float()`), the 10-way condition head was trained so target **`1.0` = `no_defect` (odd)** and **`0.0` = `defect` (even)**.
  - Yet in [fuse_condition](file://./workspace) and pre-fix v4 `fuse()`, both stacked `[pm * cp, pm * (1.0 - cp)]`, placing `cp = P(no_defect)` into **slot `0` (`defect`)** and `1 - cp = P(defect)` into **slot `1` (`no_defect`)** — actively flipping condition probabilities upside down!
- **What we implemented in [train_v4.py](file://./workspace) & [fuse](file://./workspace):**
  - Changed condition BCE target to **`da = 1.0 - (ya % 2).float()`** (`1.0 = defect`, `0.0 = no_defect`), verified slot `0 = defect` and `1 - cp = no_defect` in `fuse()`, added 10-way `head_mat` fusion (`alpha_mat`, `alpha_cond`) + `aux_joint_hier = 0.20` hierarchical consistency loss directly on the 20-way logits (`logsumexp` material loss + within-material `logits[2*m] - logits[2*m+1]` BCE).
  - *Observed effect in Run 4:* hierarchical fusion improved nested OOF Macro-F1 from `0.5232` → `0.5341` (`alpha_mat=0.40, alpha_cond=0.45`).

### Finding 3 — Augmentations Manufacturing Fake Defects or Erasing Hairline Defects
- **What Run 1 & Pre-fix v4 did:**
  - Run 1 ([1-notebook-0.40score.txt](file://./workspace)) zeroed out `10–24px` rectangles (`p=0.30`). As documented in [README.md](file://./workspace), pasting synthetic black rectangles onto `no_defect` textures taught the network to treat patch discontinuities as defects (`rubber_no_defect` collapsed to `0.2956` F1).
  - Pre-fix v4 compounded this with `rrc(scale=(0.55, 1.0))` (chopping off up to 45% of the image where localized defects sit), `GaussianBlur(0.3, 1.0)` (smearing out 1–2px scratches), `grayscale` (`p=0.10`), `posterize`/`solarize`/`equalize`/`autocontrast` (`randaug_lite`), `random_erase(p=0.25, sh=0.18)`, and `CutMix` (`50%` of `mix_prob=0.60`), pasting foreign texture patches across class boundaries.
- **What we implemented in [augment_batch](file://./workspace) & [mix_batch](file://./workspace):**
  - Removed `CutMix`, `RandomErasing`, `GaussianBlur`, grayscale, `posterize`, `solarize`, `equalize`, and `autocontrast`.
  - Kept exact 8-way D4 dihedral symmetry (`hflip × vflip × transpose`), gentle `affine_grid` crop (`scale=(0.84, 1.0)`, `p=0.80` leaving 20% uninterpolated sharp pixels), camera brightness/contrast/saturation (`0.82–1.18`) and white balance (`0.94–1.06`) jitter, and gentle MixUp (`mixup_alpha=0.25`, `mix_prob=0.35`) turned off during `clean_head = 8` and `clean_tail = 25`.

### Finding 4 — Stem Resolution Loss, Texture Pooling, Optimizer Weight Decay, EMA Lag, and DataLoader Bottleneck
- **Findings in Run 2 / v3 / Pre-fix v4:**
  1. Standard `7×7 stride-2 + 3×3 MaxPool` stems crushed `224×224` down to `56×56` in two steps before Stage 1, hurting thin hairline scratch retention (`highres` observation).
  2. `DualPool` (`Avg + Max`) omitted feature standard deviation (`Std` across spatial locations, which measures surface roughness/texture uniformity).
  3. `AdamW` applied `weight_decay = 0.05` globally to BatchNorm `weight`/`bias` and linear biases.
  4. `ema_decay = 0.999` lagged badly relative to fast cosine decay.
  5. Pre-fix v4's CPU PIL `DataLoader` + RandAugment + `full_data_models` needed ~5–6h just for 1× ResNet-18.
- **What we implemented in [train_v4.py](file://./workspace):**
  - Replaced `7×7 + MaxPool` with a 3-conv `3×3` [make_stem()](file://./workspace), added `CBAM SpatialAttn` + `SEBlock`, and extracted float32-safe [tri_pool()](file://./workspace) (`Avg + Std + Max`) from Stages 2, 3, and 4 + `BatchNorm1d(feat_dim)` in [SurfaceHead](file://./workspace).
  - Restricted `weight_decay = 0.04` to `p.ndim >= 2` in [make_optimizer()](file://./workspace), lowered `ema_decay` to `0.996`.
  - Preloaded `X_train_t` into GPU VRAM (`1.49 GB`) and vectorized `augment_batch` + 8-view TTA on GPU (~`27–28s/epoch` on T4 vs PIL bottleneck).
  - Built 4 diverse pure-PyTorch architectures (`SEResNet34CBAM` `24.26M`, `SEConvNeXtBN` `13.44M`, `SEDenseNet121` `11.55M`, `HighResSEResNet` `9.94M`) + OOF-gated consensus pseudo-labeling (`do_pseudo`) + nested-CV fusion and prior-matching selection.

### Finding 5 — Optimistic OOF Leakage From Non-Nested Tuning (Runs 1–2 & Pre-Fix v4)
- Run 1 took each fold's max over `find_best_alpha` across 45 epochs; Run 2 fit 20 class multipliers directly across all OOF without CV; pre-fix v4 grid-searched `alpha` and Sinkhorn directly on full OOF.
- We replaced this in [build_submission()](file://./workspace) with nested 5-fold CV for `(alpha_mat, alpha_cond)` and `prior_adj`, plus a `+0.0015` CV gain gate before switching away from `plain` argmax.

### Finding 6 — GPU Quota Revision Before Launch (4h40m Misread → ~25h Remaining)
- Initially constrained to `200 min` under the impression only 4h40m remained; once you clarified `04:40 / 30 hrs` had been used (~25h remaining), we upgraded `CFG` to all `4` architectures × `120` epochs + `15` pseudo epochs with `time_budget_min = 420` (7h guard).
- **Important limitation left in [train_v4.py](file://./workspace):** Despite Kaggle showing `gpu[0]: Tesla T4` and `gpu[1]: Tesla T4`, the code ran on **`gpu[0]` only** (single-GPU), so `seresnet34` took `56.9m/fold` and `convnext` took `54.6m/fold`.

---

## 3. What Actually Happened in Today's 7-Hour Run (`0.5341 OOF` → `0.40685 LB`)

From your complete Kaggle execution log (`v4_fixed`):
1. **`seresnet34` (5/5 folds completed, ~284.3 min total):**
   - Fold 0..4 TTA `val_f1`: `0.5030`, `0.5154`, `0.4975`, `0.5123`, `0.5170` → **raw OOF = `0.5094`**.
   - Diagnostic sign inside training curves: training loss dropped to `~0.530–0.545` in the clean tail (`ep 100–120`), while `val_f1` largely plateaued around `0.50–0.51` from epoch ~50–63 onward.
2. **`convnext` (3/5 folds completed, `time_budget_min = 420` hit at Fold 2 Ep 61):**
   - Fold 0: `0.5155` TTA (`54.8m`), Fold 1: `0.5099` TTA (`54.4m`), Fold 2 (stopped at Ep 61): `0.4990` TTA (`27.6m`) → **raw OOF = `0.5090`**.
3. **Skipped by 420-min cap:** `densenet121`, `highres_resnet`, and `do_pseudo()` (`training stage done after 421.1 min`).
4. **Ensemble & Submission:**
   - Ensemble weights: `{'seresnet34': 0.5, 'convnext': 0.5}` → blended OOF **`0.5232`** → fused (`alpha_mat=0.40, alpha_cond=0.45`) OOF **`0.5341`** (`material_acc = 0.7600`, `condition_acc = 0.7198`, `selected: plain`).
   - Verified `3,325` rows, `format gate: OK against sample_submission.csv`.
   - **Kaggle Public LB score: `0.40685`** (**`-0.12725`** below OOF).

---

## 4. Post-`0.40685` Forensic Audit: What Was Ruled Out vs. What Remains Unresolved

After seeing `0.5341 OOF → 0.40685 LB`, we ran direct checks against the local dataset (`9,908` train / `3,325` test), Run 1 checkpoints (`results/best_model_fold_0..4`), and [train_v4.py](file://./workspace) / [nppe1_v4_solution.ipynb](file://./workspace):

### Ruled Out by Direct Verification
1. **Notebook / code generation mismatch:** `nppe1_v4_solution.ipynb` code matches `train_v4.py` identically (`True`), `fuse()` polarity puts defect in even slots (`[0, 19]` verified), and `test.csv == sample_submission.csv` (`True`).
2. **Garbage/collapsed test predictions:** Run 4's `test pred counts` (`[184, 134, 156, 177, 191, 131, 176, 158, 223, 157, 135, 193, 160, 199, 147, 133, 143, 157, 175, 196]`) match expected train proportions (`Corr = 0.759` across 10 materials, `0.6964` across 20 classes; predicted defect rate `50.83%` vs train `53.35%`) and align closely with Run 1 ([results/submission.csv](file://./workspace), `Corr = 0.7587`).
3. **Large global covariate/domain shift:**
   - Image dimensions & JPEG quantization: `(224, 224)` and single quant signature `21b08d5c` on both train and test.
   - `4×4` patch grid HistGB adversarial AUC: `0.5250`.
   - Full-res `224×224` gradient / Laplacian / patch-variance HistGB adversarial AUC: `0.5456 ± 0.0110`.
   - `18` global image+FFT stats HistGB adversarial AUC: `0.5476 ± 0.0242`; `48-d` D4-invariant radial/edge HistGB AUC: `0.5779`.
   - Run 1 `1536-d` CNN embeddings ([embeddings.npz](file://./workspace)): LR adversarial AUC `0.5455–0.5579` (`max |z| = 2.8024`, `0.0%` dims `|z| > 3`).
   - Shift/scale/rotation-invariant `84-d` color+gradient histograms: median NN cosine `0.9797` (train→train) vs `0.9780` (test→train).
   - Visual montages ([train_vs_test_inspect.png](file://./workspace), [nn_pairs.png](file://./workspace)): physical items appear in both `train` and `test` (e.g., `TE_2897` & `TR_18` blue-checked towel, `T:17` handlebar, `T:19` gray fabric).

### Verified Clues & Open Question Before Any Next GPU Run
1. **Run 1's `0.4624` OOF was inflated by evaluation method:** Direct evaluation of Run 1's saved `best_model_fold_0` on `VAL[256]` measured **`0.4146` F1** (`mat_acc=0.6016`, `cond_acc=0.6914`) — very close to its `0.40` LB — and its `max_p` confidence on `VAL` (`0.6090`) vs `TEST` (`0.5921`) was nearly identical.
2. **Near-duplicate asymmetry in CNN embedding space ([embeddings.npz](file://./workspace)):** When both Fold 0 `val` and `test` were completely unseen by `best_model_fold_0`:
   - Very close matches (`cos_dist < 0.025`, where `val_acc = 0.6154`): **`val_frac = 0.055`** (`13/236`) vs **`test_frac = 0.020`** (`30/1500`).
   - Far/unseen images (`cos_dist >= 0.060`): **`val_frac = 0.110`** vs **`test_frac = 0.202`**.
3. **Why `-0.127` (`0.5341 → 0.40685`) is still NOT fully explained locally:**
   - Across `Run 2` (`~0.45 → 0.39`), `Run 1` (`~0.415/0.462 → 0.40`), and `Run 4` (`0.5341 → 0.40685`), random `StratifiedKFold(5)` OOF rose `+0.12` while LB stayed pinned near `0.40`.
   - Even the `3.5%` duplicate gap in `embeddings.npz` cannot by itself explain a full `-0.127` drop when global domain AUC is `~0.55` and top leaderboard competitors score `0.50–0.63974`.
   - **Required next step (0 GPU cost):** Download `/kaggle/working/v4_fixed/oof_arrays.npz` (and optionally `submission_{prior_adj,sinkhorn,hier}.csv` and `seresnet34_best_0.pt`) from your Kaggle Version Output into `./workspace so we can directly inspect `v4_fixed`'s own `val` vs `test` probability distributions, `fuse()` impact (`plain` vs `prior_adj`/`sinkhorn`/`hier`), and CUDA/CPU inference behavior before spending another GPU minute.
