"""
data_loader.py — PyTorch dataset and dataloader utilities
Owner: Milad Khanlou

This module wraps all the data-loading logic so Julian, Kevin, and others
can import a single function instead of copy-pasting transform/split code
across every notebook.

HOW TO USE (from a notebook):
    from src.data_loader import get_dataloaders
    train_loader, val_loader, test_loader, class_names = get_dataloaders()
"""

import pandas as pd
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ─────────────────────────────────────────────────────────────────────────────
# EDIT THIS SECTION — adjust these constants to match your dataset
# ─────────────────────────────────────────────────────────────────────────────

# Root folder containing one subfolder per tumor class (output of Milad's pipeline)
DATA_DIR   = Path(__file__).parent.parent / 'data' / 'processed'

# Split CSVs saved by Milad's pipeline before augmentation
SPLITS_DIR = Path(__file__).parent.parent / 'data' / 'splits'

# Image size fed into the model (EfficientNet-B3 and ResNet50 both use 224)
IMG_SIZE = 224

# These are ImageNet normalization stats — correct for pretrained models
# DO NOT change unless you know why
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ─────────────────────────────────────────────────────────────────────────────
# END EDIT SECTION
# ─────────────────────────────────────────────────────────────────────────────


class CSVImageDataset(Dataset):
    """Loads images from a CSV file produced by Milad's pipeline.

    Each CSV has two columns: 'path' (relative to repo root) and 'label'.
    """
    def __init__(self, df, class_to_idx, transform=None):
        self.records      = df.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform    = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rel  = self.records.loc[idx, 'path']          # ../data/processed/ClassName/file.jpg
        path = DATA_DIR.parent.parent / rel.lstrip('../')
        img  = Image.open(path).convert('RGB')
        lbl  = self.class_to_idx[self.records.loc[idx, 'label']]
        if self.transform:
            img = self.transform(img)
        return img, lbl


def get_transforms():
    """Returns (train_transform, eval_transform)."""
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, eval_transform


def get_dataloaders(
    data_dir: Path = DATA_DIR,
    splits_dir: Path = SPLITS_DIR,
    batch_size: int = 32,
    num_workers: int = 2,
):
    """
    Loads images from Milad's split CSVs and returns DataLoaders.

    Args:
        data_dir:    Root of data/processed/ — used to derive class names.
        splits_dir:  Folder containing train.csv, val.csv, test.csv.
        batch_size:  Images per batch. Reduce to 16 if you run out of GPU memory.
        num_workers: CPU workers for loading. Set to 0 if you hit multiprocessing errors.

    Returns:
        train_loader, val_loader, test_loader, class_names
        class_names is a sorted list like ['Astrocytoma', 'Glioblastoma', ...]
    """
    assert data_dir.exists(), (
        f"data/processed/ not found: {data_dir}\n"
        "Run Milad's notebook (01_data_pipeline_milad.ipynb) first."
    )
    assert splits_dir.exists(), (
        f"data/splits/ not found: {splits_dir}\n"
        "Run Milad's notebook (01_data_pipeline_milad.ipynb) first."
    )

    train_df = pd.read_csv(splits_dir / 'train.csv')
    val_df   = pd.read_csv(splits_dir / 'val.csv')
    test_df  = pd.read_csv(splits_dir / 'test.csv')

    class_names  = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    train_transform, eval_transform = get_transforms()

    train_ds = CSVImageDataset(train_df, class_to_idx, transform=train_transform)
    val_ds   = CSVImageDataset(val_df,   class_to_idx, transform=eval_transform)
    test_ds  = CSVImageDataset(test_df,  class_to_idx, transform=eval_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"Split  : Train={len(train_ds)} | Val={len(val_ds)} | Test={len(test_ds)}")
    print(f"Classes: {class_names}")

    return train_loader, val_loader, test_loader, class_names
