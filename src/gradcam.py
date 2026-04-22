"""
gradcam.py — Grad-CAM heatmap generation utilities
Owner: Hameedreza Gucci

Wraps the pytorch-grad-cam library so notebook 04 stays clean.

HOW TO USE (from a notebook):
    from src.gradcam import build_cam, generate_overlay, save_heatmap_grid
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


# ─────────────────────────────────────────────────────────────────────────────
# EDIT THIS SECTION — Hameedreza, adjust if you change models or image size
# ─────────────────────────────────────────────────────────────────────────────

IMG_SIZE = 224          # EDIT: must match Julian's training IMG_SIZE

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

DOCS_DIR = Path(__file__).parent.parent / 'docs'

# ─────────────────────────────────────────────────────────────────────────────
# END EDIT SECTION
# ─────────────────────────────────────────────────────────────────────────────

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

_preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def get_target_layer(model, arch: str):
    """
    Returns the last convolutional layer — the best Grad-CAM target.

    EDIT: if you add a new architecture, add its target layer lookup here.
    The last conv block has the richest spatial features.

    Currently supported:
        'efficientnet_b3' → model.blocks[-1]
        'resnet50'        → model.layer4[-1]
    """
    if 'efficientnet' in arch:
        return [model.blocks[-1]]
    elif 'resnet' in arch:
        return [model.layer4[-1]]
    else:
        # EDIT: add your architecture here if it's different
        raise ValueError(
            f"Unknown arch: {arch!r}\n"
            "Add its target layer to src/gradcam.py → get_target_layer()"
        )


def load_image(img_path):
    """
    Loads an image and returns both a model-ready tensor and a display-ready numpy array.

    Returns:
        tensor:   shape [1, 3, H, W], normalized, on DEVICE — fed to the model
        rgb_norm: shape [H, W, 3], float32 in [0, 1] — used for heatmap overlay
    """
    img = Image.open(img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    rgb_norm = np.array(img, dtype=np.float32) / 255.0
    tensor   = _preprocess(img).unsqueeze(0).to(DEVICE)
    return tensor, rgb_norm


def predict(model, tensor):
    """
    Runs inference and returns (predicted_class_index, confidence_score).

    EDIT: not usually necessary to edit this, but if you want the top-3
    predictions, modify to return probs[0].topk(3) instead.
    """
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)
    pred_idx   = probs.argmax(dim=1).item()
    confidence = probs[0, pred_idx].item()
    return pred_idx, confidence


def build_cam(model, arch: str, method: str = "gradcam"):
    """
    Builds a GradCAM context manager pointed at the correct target layer.

    Usage:
        with build_cam(model, 'efficientnet_b3') as cam:
            grayscale = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(idx)])[0]
            method:
                'gradcam'   -> Grad-CAM
                'gradcam++' -> Grad-CAM++
    """
    target_layer = get_target_layer(model, arch)
    method = method.lower().strip()
    if method in ["gradcam", "grad-cam"]:
        cam_class = GradCAM
    elif method in ["gradcam++", "grad-cam++", "gradcampp"]:
        cam_class = GradCAMPlusPlus
    else:
        raise ValueError(f"Unsupported CAM method: {method}")

    return cam_class(model=model, target_layers=target_layer)


def generate_overlay(cam_context,
    tensor,
    rgb_norm,
    target_class_idx,
    eigen_smooth: bool = False,
    aug_smooth: bool = False):
    """
    Generates a Grad-CAM overlay for one image.

    Args:
        cam_context:      Active GradCAM context (from build_cam).
        tensor:           [1, 3, H, W] model input tensor.
        rgb_norm:         [H, W, 3] float32 [0,1] original image.
        target_class_idx: Class to visualize attribution for (usually the predicted class).

    Returns:
        overlay: uint8 RGB overlay
        grayscale_cam: raw heatmap in [H, W]
    """
    grayscale_cam = cam_context(
        input_tensor=tensor,
        targets=[ClassifierOutputTarget(target_class_idx)],
        eigen_smooth=eigen_smooth,
        aug_smooth=aug_smooth,
    )[0]  # [H, W]
    overlay = show_cam_on_image(rgb_norm, grayscale_cam, use_rgb=True)
    return overlay, grayscale_cam


def save_heatmap_grid(results: list, save_path: Path, cols: int = 4, title: str = "Grad-CAM Heatmaps"):
    """
    Saves a grid of (original MRI | Grad-CAM overlay) pairs.

    Args:
        results:   List of dicts, each with keys:
                   'class_name', 'pred_name', 'confidence', 'correct', 'rgb', 'overlay'
        save_path: Where to write the PNG.
        cols:      Number of tumor classes per row.
                   EDIT: change to 3 if 4 columns look too small in your report.
    """
    n = len(results)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows * 2, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten()

    for i, r in enumerate(results):
        orig_ax = axes[i * 2]
        cam_ax = axes[i * 2 + 1]

        orig_ax.imshow(r['rgb'])
        orig_ax.set_title(f"True: {r['class_name']}", fontsize=8)
        orig_ax.axis('off')

        cam_ax.imshow(r['overlay'])
        color = 'green' if r['correct'] else 'red'
        status = '✓' if r['correct'] else '✗'
        cam_ax.set_title(
            f"{status} Pred: {r['pred_name']}\n({r['confidence']:.1%})",
            fontsize=8, color=color
        )
        cam_ax.axis('off')

    for j in range(n * 2, len(axes)):
        axes[j].axis('off')

    fig.suptitle(title, fontsize=14, y=1.01)
    plt.tight_layout()
    DOCS_DIR.mkdir(exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved → {save_path}")
