"""
dataset_swin1.py — Data loading and augmentation
===============================================================

FEATURES
---------------------------------------------------------------
✓ Correct deterministic validation transforms
✓ Mixup + CutMix
✓ Hard negative map utilities
✓ Supports:
    - normal train/val loading
    - 5-fold cross validation
✓ Proper transform propagation
✓ Filtering small classes
✓ Progressive resize compatible
===============================================================
"""

import os
import json
from collections import Counter

import numpy as np
import torch

from torchvision import datasets, transforms

from torch.utils.data import DataLoader

# ===============================================================
# CONFIG
# ===============================================================

MIN_SAMPLES_PER_CLASS = 25

# ===============================================================
# GLOBAL TRANSFORMS
# ===============================================================

train_transform = transforms.Compose([

    transforms.RandomResizedCrop(224),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(15),

    transforms.RandomGrayscale(p=0.1),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),

    # IMPORTANT:
    # RandomErasing AFTER Normalize
    transforms.RandomErasing(p=0.3),
])

val_transform = transforms.Compose([

    transforms.Resize(256),

    transforms.CenterCrop(224),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ===============================================================
# STANDARD TRAIN/VAL LOADERS
# ===============================================================

def get_loaders(
    data_root,
    batch_size=32,
    filter_small_classes=True
):
    """
    Returns:
        train_loader,
        val_loader,
        num_classes
    """

    train_dir = os.path.join(data_root, "train")

    val_dir = os.path.join(data_root, "val")

    train_ds = datasets.ImageFolder(
        train_dir,
        transform=train_transform
    )

    val_ds = datasets.ImageFolder(
        val_dir,
        transform=val_transform
    )

    # ===========================================================
    # FILTER SMALL CLASSES
    # ===========================================================

    if filter_small_classes:

        train_ds, val_ds = _filter_small_classes(
            train_ds,
            val_ds,
            MIN_SAMPLES_PER_CLASS
        )

        print(
            f"--> [Filter] Keeping "
            f"{len(train_ds.classes)} / 102 classes "
            f"(min samples: {MIN_SAMPLES_PER_CLASS})"
        )

    # ===========================================================
    # DATALOADERS
    # ===========================================================

    train_loader = DataLoader(

        train_ds,

        batch_size=batch_size,

        shuffle=True,

        num_workers=4,

        pin_memory=True
    )

    val_loader = DataLoader(

        val_ds,

        batch_size=batch_size,

        shuffle=False,

        num_workers=4,

        pin_memory=True
    )

    return (
        train_loader,
        val_loader,
        len(train_ds.classes)
    )

# ===============================================================
# GET DATASET FOR K-FOLD CV
# ===============================================================

def get_dataset(
    data_root,
    train=True,
    filter_small_classes=True
):
    """
    Returns dataset object for StratifiedKFold.
    """

    split = "train" if train else "val"

    data_dir = os.path.join(data_root, split)

    transform = (
        train_transform
        if train
        else val_transform
    )

    dataset = datasets.ImageFolder(
        data_dir,
        transform=transform
    )

    # ===========================================================
    # FILTER SMALL CLASSES
    # ===========================================================

    if filter_small_classes:

        counts = Counter(dataset.targets)

        keep = sorted([
            c for c, n in counts.items()
            if n >= MIN_SAMPLES_PER_CLASS
        ])

        keep_set = set(keep)

        old_to_new = {
            old: new
            for new, old in enumerate(keep)
        }

        indices = [
            i for i, t in enumerate(dataset.targets)
            if t in keep_set
        ]

        dataset = _FilteredDataset(
            dataset,
            indices,
            old_to_new
        )

        print(
            f"--> [Filter] Keeping "
            f"{len(dataset.classes)} / 102 classes "
            f"(min samples: {MIN_SAMPLES_PER_CLASS})"
        )

    return dataset

# ===============================================================
# FILTER SMALL CLASSES
# ===============================================================

def _filter_small_classes(
    train_ds,
    val_ds,
    min_samples
):

    counts = Counter(train_ds.targets)

    keep = sorted([
        c for c, n in counts.items()
        if n >= min_samples
    ])

    keep_set = set(keep)

    old_to_new = {
        old: new
        for new, old in enumerate(keep)
    }

    train_indices = [
        i for i, t in enumerate(train_ds.targets)
        if t in keep_set
    ]

    val_indices = [
        i for i, t in enumerate(val_ds.targets)
        if t in keep_set
    ]

    return (

        _FilteredDataset(
            train_ds,
            train_indices,
            old_to_new
        ),

        _FilteredDataset(
            val_ds,
            val_indices,
            old_to_new
        )
    )

# ===============================================================
# FILTERED DATASET WRAPPER
# ===============================================================

class _FilteredDataset(torch.utils.data.Dataset):
    """
    Wraps ImageFolder and remaps labels.

    IMPORTANT:
    transform property propagates to base dataset,
    so progressive resize works correctly.
    """

    def __init__(
        self,
        base,
        indices,
        mapping
    ):

        self.base = base

        self.indices = indices

        self.mapping = mapping

        self.targets = [
            mapping[base.targets[i]]
            for i in indices
        ]

        self.imgs = [
            (
                base.imgs[i][0],
                mapping[base.imgs[i][1]]
            )
            for i in indices
        ]

        self.classes = [
            base.classes[old]
            for old in sorted(mapping.keys())
        ]

    # ===========================================================
    # TRANSFORM PROPAGATION
    # ===========================================================

    @property
    def transform(self):
        return self.base.transform

    @transform.setter
    def transform(self, t):
        self.base.transform = t

    # ===========================================================
    # DATASET API
    # ===========================================================

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):

        image, _ = self.base[self.indices[idx]]

        return image, self.targets[idx]

# ===============================================================
# HARD NEGATIVE MAP
# ===============================================================

def build_hard_negative_map(
    confusion_matrix_np,
    top_k=5,
    save_path=None
):
    """
    Builds:
        {
            class_idx:
                [most confused classes]
        }
    """

    cm = confusion_matrix_np.astype(float).copy()

    np.fill_diagonal(cm, 0)

    hard_neg_map = {}

    for i in range(cm.shape[0]):

        row = cm[i]

        if row.sum() > 0:

            hard_neg_map[i] = (

                np.argsort(row)[-top_k:]

                [::-1]

                .tolist()
            )

        else:

            hard_neg_map[i] = []

    # ===========================================================
    # SAVE
    # ===========================================================

    if save_path is not None:

        with open(save_path, "w") as f:

            json.dump(
                {
                    str(k): v
                    for k, v in hard_neg_map.items()
                },
                f
            )

        print(
            f"--> Hard negative map saved to "
            f"{save_path}"
        )

    return hard_neg_map

# ===============================================================
# LOAD HARD NEGATIVE MAP
# ===============================================================

def load_hard_negative_map(path):

    with open(path) as f:

        data = json.load(f)

    return {
        int(k): v
        for k, v in data.items()
    }

# ===============================================================
# MIXUP
# ===============================================================

def apply_mixup(
    x,
    y,
    alpha=1.0
):

    x = x.clone()

    lam = (
        float(np.random.beta(alpha, alpha))
        if alpha > 0
        else 1.0
    )

    idx = torch.randperm(
        x.size(0)
    ).to(x.device)

    mixed_x = (
        lam * x +
        (1 - lam) * x[idx]
    )

    return (
        mixed_x,
        y,
        y[idx],
        lam
    )

# ===============================================================
# CUTMIX
# ===============================================================

def apply_cutmix(
    x,
    y,
    alpha=1.0
):

    x = x.clone()

    lam = float(
        np.random.beta(alpha, alpha)
    )

    idx = torch.randperm(
        x.size(0)
    ).to(x.device)

    y_a = y

    y_b = y[idx]

    W = x.size(2)

    H = x.size(3)

    cut_rat = np.sqrt(1.0 - lam)

    cut_w = int(W * cut_rat)

    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)

    cy = np.random.randint(H)

    bbx1 = np.clip(
        cx - cut_w // 2,
        0,
        W
    )

    bby1 = np.clip(
        cy - cut_h // 2,
        0,
        H
    )

    bbx2 = np.clip(
        cx + cut_w // 2,
        0,
        W
    )

    bby2 = np.clip(
        cy + cut_h // 2,
        0,
        H
    )

    x[:, :, bbx1:bbx2, bby1:bby2] = (
        x[idx, :, bbx1:bbx2, bby1:bby2]
    )

    lam = 1 - (
        (bbx2 - bbx1) *
        (bby2 - bby1) /
        (W * H)
    )

    return (
        x,
        y_a,
        y_b,
        lam
    )