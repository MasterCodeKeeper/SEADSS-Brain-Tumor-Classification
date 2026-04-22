"""
train.py — Training loop utilities
Owner: Julian Johnson

Provides the core training functions used in notebook 02.
Separating the logic here makes the notebook cleaner and allows
Kevin / Hameedreza to re-use the training helpers without copy-paste.

HOW TO USE (from a notebook):
    from src.train import build_model, train_model
"""

from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import timm
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# EDIT THIS SECTION — Julian, adjust these training hyperparameters
# ─────────────────────────────────────────────────────────────────────────────

NUM_CLASSES   = 15    # 14 tumor types + 1 Normal class

# Learning rates: Stage 1 (frozen backbone) uses higher LR; Stage 2 (fine-tune) uses lower
STAGE1_LR     = 1e-3  # EDIT: if Stage 1 loss doesn't decrease, try 5e-4
STAGE2_LR     = 1e-4  # EDIT: if Stage 2 overfits, try 5e-5

STAGE1_EPOCHS = 5     # EDIT: increase to 10 if you have GPU time
STAGE2_EPOCHS = 10    # EDIT: increase to 20 if you have GPU time

MODELS_DIR    = Path(__file__).parent.parent / 'models'

# ─────────────────────────────────────────────────────────────────────────────
# END EDIT SECTION
# ─────────────────────────────────────────────────────────────────────────────

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def build_model(arch: str, num_classes: int = NUM_CLASSES, pretrained: bool = True):
    """
    Builds a timm model with a custom classification head.

    Args:
        arch:        Model name. EDIT to use a different architecture.
                     Valid options tested with this project:
                       'efficientnet_b3'  — primary model
                       'resnet50'         — baseline comparison
        num_classes: Number of output classes.
        pretrained:  Start from ImageNet weights (True) or random (False).
                     EDIT: set to False to test experiment 5 (frozen-only baseline).

    Returns:
        model (nn.Module) moved to DEVICE
    """
    model = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)
    model = model.to(DEVICE)
    return model


def freeze_backbone(model: nn.Module, arch: str):
    """
    Freezes all layers except the classification head.

    Used in Stage 1 training — only the new head updates.
    The backbone retains its ImageNet features.

    EDIT: if your model architecture uses a different head name, update
    the `head_keywords` list below.
    """
    # EDIT: add the head layer name for any new architecture you add
    head_keywords = ['classifier', 'fc', 'head']

    frozen_count = 0
    for name, param in model.named_parameters():
        is_head = any(kw in name for kw in head_keywords)
        if not is_head:
            param.requires_grad = False
            frozen_count += 1

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Backbone frozen. Trainable parameters: {trainable:,}")
    return model


def unfreeze_all(model: nn.Module):
    """Unfreezes all layers for Stage 2 fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"All layers unfrozen. Trainable parameters: {trainable:,}")
    return model


def train_one_epoch(model, loader, optimizer, criterion):
    """Runs one full training pass over loader. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss, correct, n = 0.0, 0, 0

    for images, labels in tqdm(loader, desc='Train', leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        n          += images.size(0)

    return total_loss / n, correct / n


def evaluate_one_epoch(model, loader, criterion):
    """Runs one inference pass. Returns (avg_loss, accuracy). No gradients."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Val  ', leave=False):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct    += (outputs.argmax(1) == labels).sum().item()
            n          += images.size(0)

    return total_loss / n, correct / n


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    epochs: int,
    checkpoint_path: Path,
):
    """
    Full training loop with best-checkpoint saving.

    Trains for `epochs` epochs, saves the model state whenever val_acc improves.

    Args:
        checkpoint_path: Where to save the best model.
                         EDIT: Julian, make sure this matches what Kevin expects.
                         Kevin loads: 'models/efficientnet_best.pth'
                                      'models/resnet50_best.pth'
                                      'models/efficientnet_focal.pth'   (Exp 3)
                                      'models/efficientnet_noaug.pth'   (Exp 4)
                                      'models/efficientnet_frozen.pth'  (Exp 5)

    Returns:
        history dict with keys: train_loss, val_loss, train_acc, val_acc
    """
    MODELS_DIR.mkdir(exist_ok=True)
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        vl_loss, vl_acc = evaluate_one_epoch(model, val_loader, criterion)

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(vl_acc)

        print(
            f"Epoch {epoch:>3}/{epochs} | "
            f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.3f} | "
            f"Val Loss: {vl_loss:.4f}  Acc: {vl_acc:.3f}"
        )

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  --> New best saved → {checkpoint_path.name} (val_acc={best_val_acc:.3f})")

    return history


def get_criterion(loss_type: str = 'cross_entropy'):
    """
    Returns the loss function.

    EDIT: Julian, this is where you swap in focal loss for Experiment 3.
    Change loss_type to 'focal' and train again, saving to 'models/efficientnet_focal.pth'.

    Args:
        loss_type: 'cross_entropy' (default) or 'focal'
    """
    if loss_type == 'cross_entropy':
        return nn.CrossEntropyLoss()

    elif loss_type == 'focal':
        # Focal loss down-weights easy examples so the model focuses on hard ones.
        # Especially useful for class imbalance.
        # EDIT: adjust gamma (focusing parameter). Higher = more focus on hard examples.
        #   gamma=0 → equivalent to cross-entropy
        #   gamma=2 → standard focal loss (Lin et al. 2017)
        try:
            from torchvision.ops import sigmoid_focal_loss
        except ImportError:
            raise ImportError(
                "Install torchvision >= 0.12 for focal loss, or pip install focal-loss-torch"
            )

        # Simple wrapper: one-hot encode targets, then apply focal loss
        class FocalLossWrapper(nn.Module):
            def __init__(self, num_classes=NUM_CLASSES, gamma=2.0, alpha=0.25):
                super().__init__()
                # EDIT: gamma controls focus. alpha controls class weight.
                self.gamma      = gamma
                self.alpha      = alpha
                self.num_classes = num_classes

            def forward(self, inputs, targets):
                targets_one_hot = torch.zeros_like(inputs).scatter_(
                    1, targets.unsqueeze(1), 1.0
                )
                return sigmoid_focal_loss(
                    inputs, targets_one_hot,
                    alpha=self.alpha,
                    gamma=self.gamma,
                    reduction='mean'
                )

        return FocalLossWrapper()

    else:
        raise ValueError(f"Unknown loss_type: {loss_type!r}. Use 'cross_entropy' or 'focal'.")
