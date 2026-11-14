"""Generate nppe1_v5_ssl_solution.ipynb from train_v5.py."""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
text = (HERE / "train_v5.py").read_text()

cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})


def code(t):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": t.strip("\n")})


HEAD = {
    1: "## 1. Configuration",
    2: "## 2. Data, object-grouped folds and run directory",
    3: "## 3. Load images, compute exact float64 normalisation, build grouped CV",
    4: "## 4. GPU-vectorized defect-preserving augmentation",
    5: "## 5. Scratch architecture (SE-CBAM ResNet34, multi-scale pooling)",
    "5B": "## 5B. MoCo v2 self-supervised pretraining (competition images only)",
    6: "## 6. Training, hierarchical loss, GPU TTA and fusion helpers",
    7: "## 7. Grouped 5-fold fine-tuning with EMA + SWA (resumable)",
    8: "## 8. Model-generated transductive pseudo-label refinement",
    9: "## 9. Ensemble fusion, object-group smoothing and submission gate",
}

md(r"""
# NPPE1-26T3-DLGenAI — v5: Object-Grouped + MoCo-Pretrained From-Scratch Solution

**Rules compliant:** all networks are initialized from random noise in pure PyTorch. No pretrained weights, no external data, no manual labels. Self-supervised pretraining uses **only the competition `train/` + `test/` images** (no labels), which is permitted.

## Why v5 should transfer better than v4

v4 reached **0.534 OOF but only 0.407 LB**. Diagnostics on the downloaded v4 checkpoints showed why:

* The official train/test split is **grouped by physical object / near-duplicate cluster**. Random `StratifiedKFold` let other photos of the *same object* leak into validation, inflating OOF by ~6 points.
* v4 trained 120 epochs to train-loss ~0.5, memorising object identity/background. On unseen test objects, material accuracy dropped 7–13% on glass, hard plastic, rubber, cable and uncoated metal.
* 82% of high-confidence OOF errors were defect/no-defect flips on the same object; test images with an intact twin in train were confidently predicted with the twin's condition.

v5 changes exactly those things:

1. **Object-grouped CV** — 32×32 colour/layout descriptors are clustered at cosine ≥ 0.97; whole clusters are kept in one fold, so validation measures unseen-object generalisation like the real test set.
2. **MoCo v2 from scratch** — 80 epochs on all 13,233 competition images (`train/` + `test/`), no labels, no external weights. The projection head is discarded and only the convolutional encoder is transferred.
3. **Short regularised fine-tuning** — 55 epochs, lower encoder LR (`0.3×`), EMA + SWA over the last 5 epochs, fixed cosine schedule, label smoothing, gentle MixUp, no best-epoch cherry-picking.
4. **Transductive pseudo-label refinement** — the 5-fold ensemble labels the test set, then each fold is fine-tuned for 6 epochs with confident soft targets. Pseudo-labels are model-generated; no manual labels.
5. **Label-free test-group smoothing** — material probabilities are averaged inside test near-duplicate groups, then defect/no-defect is preserved.

Expected wall-clock on a Kaggle GPU: **~4.5–5.5 hours** (`time_budget_min = 350`), leaving buffer before the deadline. If the notebook is interrupted, re-running resumes completed folds from `working/v5_ssl/checkpoints/`.
""")

matches = list(re.finditer(r"^# ===== CELL ([0-9A-Z]+) =====\s*$", text, re.M))
pre = text[: matches[0].start()].strip()
if pre:
    code(pre)

for i, m in enumerate(matches):
    num = m.group(1)
    end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
    body = text[m.end():end].strip("\n")
    key = num if num in HEAD else int(num)
    if key in HEAD:
        md(HEAD[key])
    code(body)

md(r"""
## Outputs

* `/kaggle/working/submission.csv` — the file to submit (3,325 rows + header, ids in `sample_submission.csv` order).
* `working/v5_ssl/submission_{plain,prior_adj,sinkhorn,hier}.csv` — the four decision-rule variants.
* `working/v5_ssl/oof_arrays.npz` — grouped OOF/test probabilities for further analysis.
* `working/v5_ssl/checkpoints/` — per-fold predictions, histories and config fingerprints.

## Run settings

* **Accelerator: GPU (T4 or P100).** Internet can stay off.
* Do **not** change `CFG.seed`, `CFG.group_thresh` or `CFG.img_size` between runs; the config fingerprint guards against stale caches.
* The run is resumable: completed `<arch>_fold_<f>.npz` files are skipped. Delete `working/v5_ssl/checkpoints/*.npz` to force a clean retrain.
* `CFG.time_budget_min = 350` is a hard safety cap. If training runs long, the notebook automatically trains fewer folds / skips pseudo-labeling rather than dying, and still writes `submission.csv`.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = HERE / "nppe1_v5_ssl_solution.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out, "cells", len(cells), "size", out.stat().st_size)
