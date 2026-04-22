# Implementation Plan
**Project:** Safe and Explainable AI for Brain Tumor Diagnosis  
**Course:** CSC 7333 — Machine Learning, LSU  
**Due:** April 26, 2026  
**Repo:** ml-group3-brain-tumor

---

## Team & Ownership

| Member | Role | Deliverable | Notebook |
|---|---|---|---|
| Tyrae McDuffie | Project lead, Streamlit dashboard | Dashboard + coordination | `06_dashboard_tyrae.ipynb` |
| Milad Khanlou | Data engineering | Data pipeline | `01_data_pipeline_milad.ipynb` |
| Julian Johnson | Model training | EfficientNet-B3, ResNet50 | `02_training_julian.ipynb` |
| Kevin Lightfoot | Evaluation | 6 experiments, all charts | `03_evaluation_kevin.ipynb` |
| Hameedreza Gucci | Explainability | Grad-CAM heatmaps | `04_gradcam.ipynb` |
| Sebastian Escobar | Uncertainty | MC Dropout analysis | `05_mc_dropout.ipynb` |
| Chidera Nnadiekwe | Data + Docs | Raw data, written report | — |

---

## Architecture Overview

```
Raw MRI Images (~4500 images, 15 classes — 14 tumor types + Normal, shared via Teams)
        │
        ▼
[Milad] Data Pipeline (01)
  - Extract zip → data/raw/{class}/image.jpg
  - Remove corrupted images
  - Augment minority classes (Albumentations)
  - Stratified 70/15/15 split → data/splits/*.csv
        │
        ▼
[Julian] Model Training (02)
  - EfficientNet-B3 (primary)
      Stage 1: frozen backbone, train head only
      Stage 2: full fine-tuning
  - ResNet50 (baseline comparison)
  - Variant runs: focal loss, no-aug, frozen-only checkpoints
        │
        ├──────────────────────────────────────────────────────┐
        ▼                                                      ▼
[Kevin] Evaluation (03)                            [Hameedreza] Grad-CAM (04)
  6 experiments comparing model variants              Heatmaps for every class
  → docs/exp*.csv, charts                             → docs/gradcam_grid.png
        │
        ▼
[Sebastian] MC Dropout (05)
  Uncertainty scores on test set
  → docs/uncertainty_scores.csv
        │
        ▼ (fed back into Kevin Exp 6)
[Tyrae] Streamlit Dashboard (dashboard/app.py)
  Reads CSVs directly from docs/ — no external services needed
  Run with: streamlit run dashboard/app.py
```

---

## File Dependency Chain

The notebooks must be run **in order** — each one depends on the previous:

```
01 (Milad) → data/raw/ populated
02 (Julian) → models/*.pth saved
03 (Kevin) → reads models/*.pth, docs/*.csv
04 (Hameedreza) → reads models/efficientnet_best.pth
05 (Sebastian) → reads models/efficientnet_best.pth → writes docs/uncertainty_scores.csv
03 Exp 6 (Kevin) → reads docs/uncertainty_scores.csv from Sebastian
```

---

## The Six Experiments (Kevin — 30-point section)

| # | Question | Models Compared | Output File |
|---|---|---|---|
| 1 | EfficientNet-B3 vs ResNet50 | efficientnet_best vs resnet50_best | exp1_arch_comparison.csv |
| 2 | Per-class performance | Best model | exp2_per_class.csv |
| 3 | Cross-entropy vs Focal Loss | efficientnet_best vs efficientnet_focal | exp3_focal_loss.csv |
| 4 | With vs without augmentation | efficientnet_best vs efficientnet_noaug | exp4_augmentation.csv |
| 5 | Frozen vs fine-tuned backbone | efficientnet_best vs efficientnet_frozen | exp5_frozen_vs_finetuned.csv |
| 6 | Uncertainty vs errors | uncertainty_scores.csv from Sebastian | exp6_uncertainty_correlation.png |

**Julian:** To run Experiments 3, 4, 5 Kevin needs these additional checkpoints:
- `models/efficientnet_focal.pth` — train with `get_criterion('focal')` in `src/train.py`
- `models/efficientnet_noaug.pth` — train with augmentation disabled in `src/data_loader.py`
- `models/efficientnet_frozen.pth` — save Stage 1 best checkpoint before starting Stage 2

---

## Dashboard Design (Tyrae)

The dashboard reads result CSVs directly from `docs/` — no external database needed.
Run it locally with: `streamlit run dashboard/app.py`

**Pages:**
```
Page 1: Dataset Overview          ← class_distribution.png (Milad)
Page 2: Model Comparison          ← exp1_arch_comparison.csv, exp2_per_class.csv (Kevin)
Page 3: Experiment Results        ← exp3, exp4, exp5 CSVs (Kevin)
Page 4: Explainability (Grad-CAM) ← gradcam_grid.png (Hameedreza)
Page 5: Uncertainty Analysis      ← uncertainty_scores.csv (Sebastian)
```

Missing files show placeholder messages — dashboard works at any stage of completion.

---

## Grading Rubric Mapping

| Rubric Item | Points | Who | Where |
|---|---|---|---|
| Innovation | 20 | All | Grad-CAM + MC Dropout + Power BI = differentiators |
| ML depth + practical design | 20 | Julian, Milad | Two architectures, 2-stage training, proper splits |
| Extensiveness of experiments | 30 | Kevin (+Sebastian) | 6 experiments, all with charts + interpretations |
| Report + video quality | 20 | Chidera + Tyrae | Written report + MP4 ≤ 20 min |
| Collaboration + timeliness | 10 | All | Git history, PRs, meeting notes |

---

## Key Dates

| Date | Milestone |
|---|---|
| April 11 | Repo scaffold complete |
| April 14 | Milad: data pipeline complete, splits saved |
| April 17 | Julian: both models trained, all checkpoints saved |
| April 20 | Kevin: Experiments 1–5 complete; Sebastian: uncertainty CSV saved |
| April 22 | Hameedreza: Grad-CAM grid saved; Kevin: Experiment 6 complete |
| April 24 | Tyrae: dashboard complete; Chidera: report draft done |
| April 26 | **Final submission** |
