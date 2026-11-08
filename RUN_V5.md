# v5 Run Guide — `nppe1_v5_ssl_solution.ipynb`

## What changed vs v4 (0.40685 LB)

v4's 0.534 OOF did **not** transfer because random `StratifiedKFold` let other photos of the same
physical object leak into validation. The official train/test split is grouped by object /
near-duplicate cluster, so v4 was reward-hacking object identity.

v5 fixes the three causes found in the downloaded v4 checkpoints:

| Cause in v4 | v5 fix |
|---|---|
| Random folds leaked the same object into val | Object-grouped CV (32×32 colour/layout clusters at cosine ≥ 0.97) |
| 120 epochs memorised objects/backgrounds (train loss 0.5, unseen-object material accuracy −7…−13%) | 55 epochs, encoder LR 0.3×, EMA + SWA, fixed cosine schedule, no best-epoch cherry-picking |
| Scratch CNN had weak representations on unseen glass/rubber/metal/plastic | MoCo v2 pretraining from random init on **competition train+test images only** (80 epochs, no labels, no external weights) |

Plus model-generated transductive pseudo-labels on test and label-free material smoothing inside
test near-duplicate groups.

## Kaggle settings

1. Upload `nppe1_v5_ssl_solution.ipynb` as a new notebook.
2. **Add the competition data** (the same `nppe-1-26-t-3-dl-gen-ai` Data tab).
3. **Accelerator: GPU T4 or P100.** Internet: **off** is fine.
4. Use **Save Version → Run All** (commit), or keep the interactive tab open. GPU sessions idle-timeout
   after ~20 minutes without activity, so an unattended interactive run can be killed.
5. Do not interrupt unless it is close to the deadline.

`CFG.time_budget_min = 350` (5 h 50 m) is a hard cap: if the run is slow it trains fewer folds or
skips pseudo-labeling, but it always writes `/kaggle/working/submission.csv`.

## Phase checkpoints (so you know it is healthy)

Watch the logs for these lines:

1. `object groups: ... clusters | multi-image clusters ... | max ... | thresh 0.970`
   - Expected: ~9.5k clusters, ~132 multi-image clusters, max ~195, ~5.9% of images in multi-clusters.
   - If the max cluster is >18% of train, the code raises the threshold automatically.
2. `fold sizes: [...]` — grouped, unequal by design (large object clusters are indivisible).
3. `=== MoCo v2 self-supervised pretraining ... ===`
   - `ssl ep 001/80 loss ...` then every 10 epochs. Initial loss is ~8.3 with the 4,096-key queue and should fall toward ~2–3.
   - If it stalls above ~4.0, the encoder is discarded and fine-tuning starts from scratch (safe fallback).
4. `[seresnet34] FOLD f ...` five times.
   - Each fold: 55 epochs, `loss` should end around 0.7–1.1 (not 0.45 like v4).
   - `grouped TTA val 0.xx` is the honest unseen-object score. Expect ~0.42–0.50; it does **not**
     need to match v4's inflated 0.53.
5. `pseudo ensemble: mean_conf=... kept=...` — if `kept < 0.20`, pseudo is skipped.
6. `selected: ... | OOF ...` and `format gate: OK against sample_submission.csv`.

## What to submit

Submit **`/kaggle/working/submission.csv`** (3,325 rows + header).

Variants saved for comparison (only if you have submissions left):

- `working/v5_ssl/submission_plain.csv` — no prior/hierarchical post-processing.
- `working/v5_ssl/submission_hier.csv` — material-count matching + within-material defect top-k.
- `working/v5_ssl/submission_sinkhorn.csv` — count-matched Sinkhorn.
- `working/v5_ssl/submission_prior_adj.csv` — prior-temperature adjustment (usually identical to plain).

The notebook already picks a variant only when it beats plain OOF by >0.0015; otherwise it uses plain.
With limited submissions, submit `submission.csv` first. If it improves on 0.40966, keep it. Only spend
another submission on `submission_plain.csv` if you want to check whether pseudo-labeling helped.

## If the notebook times out / crashes

- Re-run `Run all` in the same Kaggle session: completed `<arch>_fold_<f>.npz` files under
  `working/v5_ssl/checkpoints/` are skipped.
- The grouped folds are deterministic (seed 42), so a resume uses the same split.
- Pseudo-labeling needs the fold models still in RAM; after a restart it is skipped, and the base
  ensemble is used. The submission is still valid.
- To force a completely clean run, delete `working/v5_ssl/` before running.

## Local smoke test (already passed)

`NPPE_DEBUG=1 python3 train_v5.py` runs the whole pipeline on a 96×96 subset in ~1.5 min and writes
`working/v5debug_ssl/submission.csv` with 32 rows. It verifies data loading, folds, MoCo, fine-tuning,
TTA, pseudo-labeling, fusion and the submission format gate.
