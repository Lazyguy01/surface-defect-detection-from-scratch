# Final-hour plan (deadline 17:00 IST)

## 0. IMMEDIATE — protect the best score
Kaggle > Submissions > **reselect the 0.40966 submission as final**.
Exact copy recovered at `results/ensemble_shots/v3_base_040966.csv`
(first 10 rows match the 0.40966 notebook log).

Do NOT leave 0.37161 selected.

## Do not submit
- `results/submission.csv` -> v5, scored 0.37161.
- `results/v5_ssl/submission_*.csv` -> same weaker v5 model.
- raw v4+v5 blends (`blend45_*.csv`) -> untested, OOF says ~0.40 at best.

## Shot 1 (safe, 4th submission)
`results/ensemble_shots/v3_fcons106_samemat.csv`

Starts from the 0.40966 predictions. Changes 106/3325 labels (3.2%):
- v4 AND v5 confidently agree on a different label,
- same material as v3, so only defect <-> no_defect flips.

On OOF, v4/v5 high-confidence agreement is ~74-79% accurate; v3 condition is
~70%. Material accuracy cannot drop because no material changes.

## If shot 1 scores > 0.40966 (5th submission)
`results/ensemble_shots/v3_fcons106_fcond149_union.csv`

179 condition-only changes: union of the 106 consensus flips and 149 flips from
v4's fused condition head (margin >= 0.20). More aggressive, same material only.

## If shot 1 scores <= 0.40966 (5th submission, optional)
`results/ensemble_shots/v3_fcond149_m0p2.csv`

149 condition-only flips using v4/v5 fused condition confidence at v3's material
(material must be unanimous). Different signal from shot 1; only worth trying if
you still have a slot. Otherwise reselect 0.40966 and stop.

## Why no new training run
No GPU here, no Kaggle credentials, ~1.5h left. 5-fold retrain + TTA + pseudo
needs 3h+. A single full-data scratch model has no validation and is unlikely to
beat 0.40966. The targeted condition correction is the only positive-EV action.
