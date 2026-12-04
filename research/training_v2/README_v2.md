# SWaMS India — v2 model (DINOv2-base + logistic-regression head)

Final model for the plant water-need classifier (VL / L / M / H). It replaces the MobileNetV2 in `training/`
(which is kept untouched for comparison). Report: `reports/SWaMS_v2_Report.pdf`.

## Use the model (no training needed)
```
pip install torch transformers pillow numpy
python training_v2/predict.py photo1.jpg photo2.jpg
```
Returns the class, all four probabilities, and `UNCERTAIN` if the top probability is below 0.60.
First run downloads `facebook/dinov2-base` (~330 MB) from Hugging Face. Needs `swams_head.npz` (in this folder).

## Re-run the whole pipeline (from the package root)
```
# 1. features (about 40 min on a 16-core CPU). Set SWAMS_DATA if images are not in ./dataset
SWAMS_DATA=./dataset python training_v2/extract_features.py dinov2b
# 2. choose settings (leave-species-out CV) + train head + evaluate all test sets
python training_v2/train_classifier.py        # writes results.json + swams_head.joblib
python training_v2/export_head.py             # writes swams_head.npz (numpy-only head)
# 3. report
python training_v2/make_report_v2.py          # writes reports/SWaMS_v2_Report.pdf
```
Pre-computed features are in `features/`, so steps 2-3 run in about a minute without the images.
`extract_features.py` also supports `dinov2s` and `clip` (tried, not selected).
Extra packages for steps 2-3: `scikit-learn scipy joblib pandas reportlab matplotlib`.

## Files
| File | Purpose |
|---|---|
| predict.py | Inference on photos (final model) |
| extract_features.py | Frozen backbone -> feature vectors (flip-averaged) per split |
| train_classifier.py | Species-held-out CV selection, head training, temperature scaling, evaluation |
| export_head.py | Joblib head -> numpy `.npz` |
| make_report_v2.py | Builds figures + PDF report from results.json |
| tricks.py | Experiment: classifier variants (no gain; kept for the record) |
| results.json | All metrics and confusion matrices of the final model |
| results_dinov2s_*.json | Earlier DINOv2-small results |
| features/ | Cached features (dinov2b = final) |

## Windows / OneDrive note
If the dataset lives in OneDrive, files may be cloud-only and reads stall. Copy `dataset/` to a normal folder
and point `SWAMS_DATA` at it.
