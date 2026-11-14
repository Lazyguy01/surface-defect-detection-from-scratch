"""Generate nppe1_v4_solution.ipynb from train_v4.py."""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
text = (HERE / "train_v4.py").read_text()

cells = []


def md(t):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})


def code(t):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": t.strip("\n")})


HEAD = {
    1: "## 1. Configuration",
    2: "## 2. Data, folds and run directory",
    3: "## 3. Load images into RAM/VRAM and compute exact float64 normalisation",
    4: "## 4. GPU-vectorized defect-preserving augmentation",
    5: "## 5. Diverse scratch architectures (SE-CBAM-ResNet34, SE-ConvNeXt-BN, SE-DenseNet121, HighRes-SE-ResNet)",
    6: "## 6. Training, hierarchical loss, GPU TTA and fusion helpers",
    7: "## 7. Multi-architecture 5-fold training loop (resumable)",
    8: "## 8. OOF-gated consensus pseudo-label refinement",
    9: "## 9. Ensemble blending, prior calibration and submission gate",
}

md(r"""
# NPPE1-26T3-DLGenAI — v4 Fixed From-Scratch Multi-Architecture Solution

**Rules compliant:** 100% trained from random initialization in pure PyTorch, zero pretrained weights, zero external data, zero manual labels.

## Key Fixes Applied

1. **Exact float64 RGB normalization**: fixes the float32 mantissa overflow that collapsed previous dataset means to `[0.20, 0.20, 0.20]` / `[0.30, 0.30, 0.30]` instead of true `[0.5481, 0.5037, 0.4518]`.
2. **Fixed condition-head fusion**: aligns `head_cond` targets (`is_defect`, 1=defect, 0=no_defect) directly with even (`defect`) and odd (`no_defect`) slots during probability fusion.
3. **Defect-preserving augmentations**: removes `RandomErasing`, `CutMix`, `GaussianBlur`, `grayscale`, `posterize`, and `solarize` that manufactured fake defects or hid hairline cracks; uses exact D4 dihedral symmetry, gentle crop (`0.84–1.0`, 20% uninterpolated), physical camera jitter, and mild MixUp (`0.25`) with clean head (`8` ep) & tail (`22` ep).
4. **Fine-defect spatial & texture representation**: replaces aggressive `7x7 stride-2 + MaxPool` stem with a high-res 3-conv `3x3` stem + Multi-Scale `Avg + Std + Max` pooling across Stages 2, 3, and 4 + `BatchNorm1d` feature normalization + within-material hierarchical consistency loss.
5. **Fast GPU-resident pipeline**: loads NCHW `uint8` tensors into RAM/VRAM and runs per-sample augmentations & 8-view TTA vectorized on GPU (~3–4x faster than CPU PIL DataLoader).
6. **4-Architecture 5-Fold Ensemble**: `SEResNet34CBAM` + `SEConvNeXtBN` + `SEDenseNet121` + `HighResSEResNet` (2x spatial resolution `112->56->28->14` for hairline defects) trained for `120` epochs each, plus 15-epoch OOF-gated consensus pseudo-labeling and CV-validated prior matching (`time_budget_min = 420` to finish cleanly inside a single Kaggle Commit).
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
## Notes

* Everything is stored under `working/<run_tag>/` (`v4_fixed`) with strict config metadata fingerprinting so stale checkpoints can never leak into a run.
* Four submission variants (`submission_plain.csv`, `submission_prior_adj.csv`, `submission_sinkhorn.csv`, `submission_hier.csv`) are saved alongside `/kaggle/working/submission.csv`.
* If interrupted, re-run the training cell — completed `<arch>_fold_<f>.npz` files are skipped automatically.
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

out = HERE / "nppe1_v4_solution.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
print("wrote", out, "cells", len(cells), "size", out.stat().st_size)
