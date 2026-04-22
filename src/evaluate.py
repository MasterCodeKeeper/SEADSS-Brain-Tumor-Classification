"""
evaluate.py — Metrics computation and experiment comparison utilities
Owner: Kevin Lightfoot

Provides the helper functions used in notebook 03 (the 30-point section).
Import these into the notebook so the code cells stay focused on logic.

HOW TO USE (from a notebook):
    from src.evaluate import load_model, get_predictions, plot_confusion_matrix
"""

from pathlib import Path
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import timm
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# EDIT THIS SECTION — Kevin, adjust these if paths or class count differ
# ─────────────────────────────────────────────────────────────────────────────

NUM_CLASSES = 15      # 14 tumor types + 1 Normal class — must match Julian's training config
MODELS_DIR  = Path(__file__).parent.parent / 'models'
DOCS_DIR    = Path(__file__).parent.parent / 'docs'

# EDIT: update this list once you run the data pipeline and know the actual class names.
# This is just a placeholder — the real list comes from datasets.ImageFolder.classes
PLACEHOLDER_CLASS_NAMES = [f'class_{i}' for i in range(NUM_CLASSES)]  # 15 total (14 tumors + Normal)

# ─────────────────────────────────────────────────────────────────────────────
# END EDIT SECTION
# ─────────────────────────────────────────────────────────────────────────────

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_model(arch: str, checkpoint_path: Path, num_classes: int = NUM_CLASSES):
    """
    Loads a trained model from a checkpoint file.

    Args:
        arch:            Architecture name, same string used during training.
                         EDIT: use 'efficientnet_b3' or 'resnet50' as appropriate.
        checkpoint_path: Path to the .pth file Julian saved.
                         EDIT: double-check these paths match what Julian's notebook saves.
        num_classes:     Number of output classes.

    Returns:
        model in eval mode on DEVICE
    """
    assert Path(checkpoint_path).exists(), (
        f"Checkpoint not found: {checkpoint_path}\n"
        "Ensure Julian's notebook (02) has been run and the model was saved."
    )
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model


def get_predictions(model, loader: DataLoader):
    """
    Runs the model on every batch in loader.

    Returns:
        y_true: numpy array of ground-truth class indices
        y_pred: numpy array of predicted class indices
    """
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Inference'):
            images = images.to(DEVICE)
            preds  = model(images).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def compute_metrics(y_true, y_pred, class_names):
    """
    Computes per-class precision, recall, F1, and support.

    Returns a DataFrame sorted by F1 ascending (worst classes first).
    EDIT: change sort_values('F1') to sort_values('Recall') to sort differently.
    """
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    df = pd.DataFrame({
        'Class':     class_names,
        'Precision': prec.round(4),
        'Recall':    rec.round(4),
        'F1':        f1.round(4),
        'Support':   support,
    })
    return df.sort_values('F1')


def print_summary(y_true, y_pred, class_names):
    """Prints sklearn's full classification report."""
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))


def plot_confusion_matrix(y_true, y_pred, class_names, title: str, save_path=None):
    """
    Draws and optionally saves a confusion matrix heatmap.

    EDIT: change figsize if the matrix looks cramped (more classes = bigger figure needed).
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        xticklabels=class_names,
        yticklabels=class_names,
        cmap='Blues',
        ax=ax,
    )
    ax.set_title(title, fontsize=13)
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    plt.tight_layout()
    if save_path:
        DOCS_DIR.mkdir(exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f'Saved → {save_path}')
    plt.show()


def plot_f1_comparison(df_dict: dict, title: str, save_path=None):
    """
    Bar chart comparing F1 scores from multiple experiments side-by-side.

    Args:
        df_dict: dict mapping a label to an array of per-class F1 scores.
                 Example: {'EfficientNet': f1_eff, 'ResNet50': f1_res}
        title:   Chart title.

    EDIT: add entries to df_dict to compare more than 2 models.
    """
    classes = list(df_dict.values())[0]  # all dicts should have same length
    n       = len(list(df_dict.values())[0])
    x       = range(n)
    width   = 0.8 / len(df_dict)

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (label, f1_scores) in enumerate(df_dict.items()):
        offsets = [xi + (i - len(df_dict) / 2 + 0.5) * width for xi in x]
        ax.bar(offsets, f1_scores, width, label=label, alpha=0.85)

    ax.set_xticks(list(x))
    # EDIT: replace with actual class names after running the data pipeline
    ax.set_xticklabels([f'c{i}' for i in x], rotation=45, ha='right')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('F1 Score')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    if save_path:
        DOCS_DIR.mkdir(exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f'Saved → {save_path}')
    plt.show()


def save_experiment_csv(df: pd.DataFrame, filename: str):
    """Saves an experiment results DataFrame to docs/. Kevin, name files clearly."""
    DOCS_DIR.mkdir(exist_ok=True)
    out = DOCS_DIR / filename
    df.to_csv(out, index=False)
    print(f'Saved → {out}')
