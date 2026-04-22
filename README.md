# Safe and Explainable AI for Brain Tumor Diagnosis
**CSC 7333 — Group 3 | LSU Spring 2026**

A multi-class brain tumor classification system using deep CNNs with transfer learning, Grad-CAM explainability, and uncertainty quantification via Monte Carlo Dropout.

---

## Team & Notebook Assignments

| Member | Role | Your Notebook |
|--------|------|---------------|
| Tyrae McDuffie | Project lead, Streamlit dashboard | `notebooks/06_dashboard_tyrae.ipynb` |
| Milad Khanlou | Data pipeline, cleaning, augmentation, Snowflake | `notebooks/01_data_pipeline_milad.ipynb` |
| Chidera Nnadiekwe | Raw data provider, documentation lead | `notebooks/07_docs_chidera.ipynb` |
| Julian Johnson | Model training (EfficientNet-B3, ResNet50) | `notebooks/02_training_julian.ipynb` |
| Kevin Lightfoot | Evaluation & experiments (30-pt section) | `notebooks/03_evaluation_kevin.ipynb` |
| Hameedreza Gucci | Grad-CAM explainability | `notebooks/04_gradcam.ipynb` |
| Sebastian Escobar | MC Dropout uncertainty quantification | `notebooks/05_mc_dropout.ipynb` |

---

## Project Overview

**Dataset:** ~4,500 brain MRI images across **15 classes** — 14 tumor types plus a Normal class:
astrocytoma, carcinoma, ependymoma, ganglioglioma, germinoma, glioblastoma, granuloma,
medulloblastoma, meningioma, neurocytoma, oligodendroglioma, papilloma, schwannoma,
tuberculoma, **normal**.

**Goal:** Train and compare two CNN architectures (EfficientNet-B3 vs ResNet50), generate visual explanations with Grad-CAM, quantify prediction uncertainty with MC Dropout, and present results in an interactive Power BI dashboard.

**Due:** April 26, 2026 at 11:59 PM CST

---

## New Here? Start With These Two Guides

Before touching any code or notebooks, read these — they will answer most of your questions:

- [docs/NOTEBOOK_GUIDE.md](docs/NOTEBOOK_GUIDE.md) — **What is a notebook? How do I open and run one?** Start here if you've never used Jupyter before.
- [CONTRIBUTING.md](CONTRIBUTING.md) — **Git workflow.** How to get your branch, do your work, and submit it. Read this before making any changes.

---

## Folder Structure

```
ml-group3-brain-tumor/
├── data/
│   ├── raw/            ← Dataset images go here (NOT pushed to GitHub — too large)
│   │   └── {class_name}/image.jpg    ← one folder per class (15 total)
│   ├── processed/      ← augmented images (NOT pushed)
│   └── splits/         ← train/val/test CSVs (pushed — small text files)
├── notebooks/          ← one notebook per team member — open yours and follow the instructions
│   ├── 01_data_pipeline_milad.ipynb
│   ├── 02_training_julian.ipynb
│   ├── 03_evaluation_kevin.ipynb
│   ├── 04_gradcam.ipynb
│   ├── 05_mc_dropout.ipynb
│   ├── 06_dashboard_tyrae.ipynb
│   └── 07_docs_chidera.ipynb
├── src/                ← shared Python utilities (already written — imported by notebooks)
│   ├── data_loader.py  ← dataset + dataloader helpers
│   ├── train.py        ← training loop + model builder
│   ├── evaluate.py     ← metrics + plotting helpers
│   ├── gradcam.py      ← Grad-CAM utilities
│   └── uncertainty.py  ← MC Dropout utilities
├── models/             ← saved model checkpoints (NOT pushed — too large)
├── results/            ← exported charts and metric CSVs
├── dashboard/          ← Power BI files (Tyrae)
├── docs/               ← guides, diagrams, report figures
│   ├── NOTEBOOK_GUIDE.md
│   └── implementation_plan.md
├── CONTRIBUTING.md     ← Git workflow — read before making changes
└── requirements.txt
```

---

## Setup — Start Here

### Step 1: Clone the repo

Open a terminal (on Mac: press `Cmd + Space`, type `Terminal`, press Enter) and run:

```bash
git clone https://github.com/MasterCodeKeeper/ml-group3-brain-tumor.git
cd ml-group3-brain-tumor
```

### Step 2: Create and switch to your branch

Read [CONTRIBUTING.md](CONTRIBUTING.md) for the full branching guide. Short version:

```bash
git checkout develop
git pull
git checkout -b yourname/your-task
# Example: git checkout -b julian/model-training
```

### Step 3: Install Python dependencies

Run the one-command setup script for your operating system. It creates a virtual environment, installs all packages, and registers the Jupyter kernel in VS Code.

**Mac / Linux:**
```bash
bash setup.sh
```

**Windows:**
```
setup.bat
```

> This may take 5–10 minutes on first run (PyTorch is large). After it finishes, you're done — no other install steps needed.

If you see any errors, make sure Python 3.9+ is installed: `python3 --version` (Mac) or `python --version` (Windows). Download from [python.org](https://www.python.org/downloads/) if needed.

**After running the setup script, select the right kernel in VS Code:**
1. Open your notebook in the `notebooks/` folder
2. Click **"Select Kernel"** in the top-right corner of VS Code
3. Choose **"Brain Tumor ML (.venv)"**

This step is required or you'll see `ModuleNotFoundError` when running cells.

### Step 4: Get large files from Teams

Some files are too large for git and are shared via Microsoft Teams instead. You only need the ones relevant to your notebook.

**Teams location:** `ml-group3 > Files > shared-assets/`

```
shared-assets/
├── BrainTumor.zip              ← Everyone needs this (the raw dataset)
└── models/
    ├── efficientnet_best.pth   ← Kevin, Hameedreza, Sebastian need this
    ├── resnet50_best.pth       ← Kevin needs this
    ├── efficientnet_focal.pth  ← Kevin needs this
    ├── efficientnet_noaug.pth  ← Kevin needs this
    └── efficientnet_frozen.pth ← Kevin needs this
```

- **Milad** uploads the dataset ZIP to Teams once (from Chidera)
- **Julian** uploads all 5 `.pth` files to Teams after finishing notebook 02
- **Everyone else** downloads only what they need and places it in the correct local folder

Model checkpoints go in your local `models/` folder. The pre-flight check cell at the top of each notebook will tell you exactly which files are missing and where to get them.

### Step 5: Get the dataset (everyone needs this)

Download the dataset from Teams: `ml-group3 > Files > shared-assets/BrainTumor.zip`

Extract it so the folder looks like:
```
data/raw/normal/img001.jpg
data/raw/glioblastoma/img001.jpg
data/raw/meningioma/img001.jpg
...
```
Each subfolder name = the class label. 15 folders total (14 tumor types + `normal`).

**Mac/Linux shortcut** — if you extracted the ZIP to your Downloads folder:
```bash
cp -r ~/Downloads/BrainTumor/* ~/Desktop/ml-group3-brain-tumor/data/raw/
```

### Step 6: Open your notebook

In VS Code, open the `notebooks/` folder and click your notebook file.
The first cell in every notebook is a **"How to Run This Notebook"** guide — start there.

If you've never used a notebook before, read [docs/NOTEBOOK_GUIDE.md](docs/NOTEBOOK_GUIDE.md) first.

---

## Notebook Run Order

**The notebooks depend on each other — run them in this order:**

```
1. Milad      → 01_data_pipeline_milad.ipynb   (prepares all images + split CSVs)
2. Julian     → 02_training_julian.ipynb        (trains models, saves checkpoints)
3. Kevin      → 03_evaluation_kevin.ipynb       (runs 6 experiments — 30-pt section)
4. Hameedreza → 04_gradcam.ipynb               (generates Grad-CAM heatmaps)
5. Sebastian  → 05_mc_dropout.ipynb            (computes uncertainty scores)
   └── Kevin re-runs Experiment 6 after Sebastian is done
6. Tyrae      → 06_dashboard_tyrae.ipynb       (verifies files, launches Streamlit dashboard)
7. Chidera    → 07_docs_chidera.ipynb          (meeting notes, DSU logs, report guide)
```

Each notebook has a pre-flight check cell at the top that will tell you if your prerequisites are ready.

---

## Key Experiments (30% of grade)

Kevin's notebook covers all six. The **written interpretation** in each section is where the points come from — running the code is just the setup.

| # | Question | Depends On |
|---|----------|------------|
| 1 | EfficientNet-B3 vs ResNet50 — which architecture wins? | Julian (both checkpoints) |
| 2 | Per-class performance — which tumor types are hardest? | Julian |
| 3 | With vs without focal loss — does imbalance correction help? | Julian (`efficientnet_focal.pth`) |
| 4 | With vs without augmentation — how much does it matter? | Julian (`efficientnet_noaug.pth`) |
| 5 | Frozen vs fine-tuned backbone — does fine-tuning help? | Julian (`efficientnet_frozen.pth`) |
| 6 | Uncertainty correlation — do uncertain predictions = wrong ones? | Sebastian (`uncertainty_scores.csv`) |

---

## Data Flow

```
Chidera provides dataset (via Teams)
        ↓
Milad: extract + clean + augment + split (15 classes)
        → data/raw/{class}/image.jpg
        → data/splits/train.csv, val.csv, test.csv
        ↓
Julian: train EfficientNet-B3 + ResNet50
        → models/efficientnet_best.pth
        → models/resnet50_best.pth
        → models/efficientnet_focal.pth   (Exp 3)
        → models/efficientnet_noaug.pth   (Exp 4)
        → models/efficientnet_frozen.pth  (Exp 5)
        ↓                    ↓                    ↓
Kevin: 6 experiments    Hameedreza: Grad-CAM   Sebastian: MC Dropout
→ docs/exp*.csv         → docs/gradcam_grid.png  → docs/uncertainty_scores.csv
        ↓
Tyrae: Power BI dashboard (connected to Snowflake)
```

---

## Questions?

Open a GitHub Issue or message Tyrae on Teams.
