"""
uncertainty.py — Monte Carlo Dropout uncertainty estimation utilities
Owner: Sebastian Escobar

Provides the MC Dropout logic used in notebook 05.
The output CSV from run_mc_dropout() is read by Kevin's notebook (Experiment 6).

HOW TO USE (from a notebook):
    from src.uncertainty import enable_mc_dropout, run_mc_dropout, compute_entropy
"""

from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# EDIT THIS SECTION — Sebastian, tune these before your final run
# ─────────────────────────────────────────────────────────────────────────────

N_PASSES    = 30    # EDIT: number of MC forward passes per image.
                    # 30 is a good default. Increase to 50+ for smoother estimates.
                    # Each additional pass multiplies inference time linearly.

DOCS_DIR    = Path(__file__).parent.parent / 'docs'
OUTPUT_CSV  = DOCS_DIR / 'uncertainty_scores.csv'  # Kevin reads this exact path — do not rename

# ─────────────────────────────────────────────────────────────────────────────
# END EDIT SECTION
# ─────────────────────────────────────────────────────────────────────────────

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def enable_mc_dropout(model: nn.Module) -> nn.Module:
    """
    Configures the model for MC Dropout inference.

    Key insight: model.eval() turns OFF dropout (deterministic predictions).
    We want dropout ON but BatchNorm still using its stored running statistics.
    This function achieves that by setting only dropout layers back to train mode.

    EDIT: if the model you use doesn't have nn.Dropout/nn.Dropout2d layers,
    MC Dropout won't work as-is. Check with:
        [m for m in model.modules() if isinstance(m, (nn.Dropout, nn.Dropout2d))]
    EfficientNet-B3 has dropout before its classifier head — that is sufficient.
    """
    model.eval()  # Baseline: everything deterministic (BatchNorm uses running stats)
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d)):
            module.train()  # Re-enable stochasticity for dropout layers only
    dropout_count = sum(
        1 for m in model.modules()
        if isinstance(m, (nn.Dropout, nn.Dropout2d))
    )
    print(f'MC Dropout enabled on {dropout_count} dropout layer(s).')
    return model


def run_mc_dropout(
    model: nn.Module,
    loader: DataLoader,
    n_passes: int = N_PASSES,
) -> tuple:
    """
    Runs n_passes stochastic forward passes on every batch in loader.

    Returns:
        all_probs_mc: numpy array of shape [N_test, n_passes, num_classes]
        all_true:     numpy array of shape [N_test] — ground-truth class indices

    EDIT: n_passes can be overridden here without changing the constant above.
    On CPU, each pass of the full test set takes ~30s for ~650 images.
    With n_passes=30, expect ~15 minutes on CPU.
    With a GPU (even a laptop GPU), expect ~1-2 minutes total.
    """
    all_probs_mc, all_true = [], []

    print(f'Running {n_passes} MC passes...')
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='MC Inference'):
            images = images.to(DEVICE)
            batch_passes = []
            for _ in range(n_passes):
                logits = model(images)
                probs  = torch.softmax(logits, dim=1).cpu().numpy()  # [B, C]
                batch_passes.append(probs)
            # Stack to [n_passes, B, C], then transpose to [B, n_passes, C]
            batch_array = np.stack(batch_passes, axis=0).transpose(1, 0, 2)
            all_probs_mc.append(batch_array)
            all_true.extend(labels.numpy())

    all_probs_mc = np.concatenate(all_probs_mc, axis=0)  # [N_test, n_passes, C]
    all_true     = np.array(all_true)
    return all_probs_mc, all_true


def compute_entropy(mean_probs: np.ndarray) -> np.ndarray:
    """
    Computes predictive entropy from mean probability vectors.

    H(p) = -sum(p * log(p))
    Range: [0, log(num_classes)]  where 0 = certain, max = uniform/maximally uncertain.

    Args:
        mean_probs: [N, num_classes] array — mean probs across MC passes.

    Returns:
        entropy: [N] array — one entropy value per sample.
    """
    epsilon = 1e-8  # prevents log(0)
    return -np.sum(mean_probs * np.log(mean_probs + epsilon), axis=1)


def build_results_dataframe(
    all_probs_mc: np.ndarray,
    all_true: np.ndarray,
    class_names: list,
) -> pd.DataFrame:
    """
    Combines MC Dropout results into a DataFrame ready for saving and analysis.

    The output CSV must have exactly these columns (Kevin depends on them):
        entropy, variance, is_correct, true_label, pred_label

    EDIT: add extra columns here if you want to track additional metrics.
    """
    mean_probs  = all_probs_mc.mean(axis=1)           # [N, C]
    pred_labels = mean_probs.argmax(axis=1)            # [N]
    entropy     = compute_entropy(mean_probs)           # [N]
    variance    = all_probs_mc.var(axis=1).mean(axis=1) # [N] — avg per-class variance
    is_correct  = (pred_labels == all_true).astype(int)

    df = pd.DataFrame({
        'entropy':    entropy.round(6),
        'variance':   variance.round(6),
        'is_correct': is_correct,
        'true_label': [class_names[i] for i in all_true],
        'pred_label': [class_names[i] for i in pred_labels],
    })
    return df


def save_results(df: pd.DataFrame, output_path: Path = OUTPUT_CSV) -> None:
    """
    Saves the results DataFrame to CSV.

    Kevin reads this exact file in notebook 03 Experiment 6.
    Do NOT rename without also updating notebook 03 and Kevin.
    """
    DOCS_DIR.mkdir(exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f'Saved {len(df)} rows → {output_path}')
    print(f'  Accuracy  : {df["is_correct"].mean():.3f}')
    print(f'  Mean entropy: {df["entropy"].mean():.4f}')


def threshold_analysis(df: pd.DataFrame, quantile: float = 0.75) -> None:
    """
    Prints how many errors fall above the high-uncertainty threshold.

    This is the key clinical safety metric:
    'If we flag the top X% most uncertain predictions for human review,
     what fraction of all errors would we catch?'

    EDIT: change quantile to 0.90 if you want to look at the top-10% most uncertain.
    """
    threshold    = df['entropy'].quantile(quantile)
    high_unc     = df['entropy'] >= threshold
    errors_flagged = df.loc[high_unc, 'is_correct'].eq(0).sum()
    total_errors   = df['is_correct'].eq(0).sum()

    print(f'\n=== Threshold Analysis (top {(1 - quantile)*100:.0f}% most uncertain) ===')
    print(f'Entropy threshold    : {threshold:.4f}')
    print(f'Total errors         : {total_errors}')
    print(f'Errors flagged       : {errors_flagged}')
    if total_errors > 0:
        pct = errors_flagged / total_errors * 100
        print(f'Error recall @ flag  : {pct:.1f}%')
        print(f'(Flagging top-{(1-quantile)*100:.0f}% uncertain would catch {pct:.1f}% of all errors)')
