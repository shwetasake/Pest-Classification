"""
dataset_repurposed.py — Data loading for Mixed IP102 (167 classes)

Mixed IP102 structure:
    classification/
        train/   — 167 folders, e.g. "beet_army_worm_adult", "beet_army_worm_larva"
        val/     — 167 folders
        test/    — 167 folders

Each folder name = species + life stage combined.
ImageFolder auto-assigns integer labels 0–166 alphabetically.

Key differences from dataset_swin1.py:
1. MIN_SAMPLES_PER_CLASS lowered to 10 (some life-stage combos are rare)
2. val uses deterministic transform (same as before)
3. get_loaders returns (train_loader, val_loader, num_classes) — same signature
4. build_hard_negative_map and load_hard_negative_map unchanged
"""

import os
import json
import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from collections import Counter

# Lower threshold because life-stage combos can be very rare
# e.g. "some_species_egg" may have only 5-10 samples
MIN_SAMPLES_PER_CLASS = 10


def get_loaders(data_root, batch_size=32, filter_small_classes=True):
    """
    Returns (train_loader, val_loader, num_classes).

    data_root should point to the Mixed IP102 classification folder:
        /path/to/Mixed_IP102/classification/
    which contains train/, val/, test/ subfolders each with 167 class folders.
    """
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.RandomGrayscale(p=0.1),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.3),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    train_dir = os.path.join(data_root, "train")
    val_dir   = os.path.join(data_root, "val")

    # Sanity check
    assert os.path.exists(train_dir), f"Train dir not found: {train_dir}"
    assert os.path.exists(val_dir),   f"Val dir not found: {val_dir}"

    train_ds = datasets.ImageFolder(train_dir, transform=train_transform)
    val_ds   = datasets.ImageFolder(val_dir,   transform=val_transform)

    # Log what ImageFolder found
    print(f"--> [Dataset] Found {len(train_ds.classes)} classes in train folder")
    print(f"--> [Dataset] Train samples: {len(train_ds)}")
    print(f"--> [Dataset] Val samples:   {len(val_ds)}")

    # Print class distribution summary
    counts = Counter(train_ds.targets)
    sizes  = sorted(counts.values())
    print(f"--> [Dataset] Class size range: min={sizes[0]}, "
          f"median={sizes[len(sizes)//2]}, max={sizes[-1]}")

    if filter_small_classes:
        train_ds, val_ds = _filter_small_classes(
            train_ds, val_ds, MIN_SAMPLES_PER_CLASS
        )
        print(f"--> [Filter] Keeping {len(train_ds.classes)} / "
              f"{len(counts)} classes "
              f"(min samples threshold: {MIN_SAMPLES_PER_CLASS})")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size,
        shuffle=False, num_workers=4, pin_memory=True
    )

    return train_loader, val_loader, len(train_ds.classes)


def get_test_loader(data_root, batch_size=32,filter_small_classes=True):
    """
    Separate test loader for final evaluation.
    Uses the same deterministic transform as val.
    """
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    test_dir = os.path.join(data_root, "test")
    assert os.path.exists(test_dir), f"Test dir not found: {test_dir}"

    

    test_ds = datasets.ImageFolder(test_dir, transform=test_transform)
    print(f"--> [Dataset] Test samples: {len(test_ds)} | "
          f"Classes: {len(test_ds.classes)}")
    

    return DataLoader(
        test_ds, batch_size=batch_size,
        shuffle=False, num_workers=4, pin_memory=True
    ), test_ds.classes


def _filter_small_classes(train_ds, val_ds, min_samples):
    """
    Remove classes with fewer than min_samples in train set.
    Remaps class indices so they remain contiguous (0, 1, 2, ...).

    Important for Mixed IP102: some species only have 'adult' images
    in the original IP102, so their 'egg' or 'pupa' life-stage folders
    may have very few or no images. Filtering prevents the model from
    training on essentially empty classes.
    """
    counts     = Counter(train_ds.targets)
    keep       = sorted([c for c, n in counts.items() if n >= min_samples])
    keep_set   = set(keep)
    old_to_new = {old: new for new, old in enumerate(keep)}

    train_indices = [i for i, t in enumerate(train_ds.targets)
                     if t in keep_set]
    val_indices   = [i for i, t in enumerate(val_ds.targets)
                     if t in keep_set]

    return (
        _FilteredDataset(train_ds, train_indices, old_to_new),
        _FilteredDataset(val_ds,   val_indices,   old_to_new)
    )


class _FilteredDataset(torch.utils.data.Dataset):
    """
    Wraps ImageFolder with remapped contiguous class indices.
    .transform property propagates to the underlying ImageFolder
    so progressive resize works correctly if added later.
    """
    def __init__(self, base, indices, mapping):
        self.base    = base
        self.indices = indices
        self.mapping = mapping
        self.targets = [mapping[base.targets[i]] for i in indices]
        self.imgs    = [(base.imgs[i][0], mapping[base.imgs[i][1]])
                        for i in indices]
        self.classes = [base.classes[old]
                        for old in sorted(mapping.keys())]

    @property
    def transform(self):
        return self.base.transform

    @transform.setter
    def transform(self, t):
        self.base.transform = t

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, _ = self.base[self.indices[idx]]
        return image, self.targets[idx]


# ---------------------------------------------------------------
# Hard negative map utilities (unchanged from dataset_swin1.py)
# ---------------------------------------------------------------

def build_hard_negative_map(confusion_matrix_np, top_k=3, save_path=None):
    """
    Build {class_idx: [top_k most-confused class indices]}.
    For Mixed IP102 this is especially useful: the model will
    frequently confuse same-species different-stage pairs
    (e.g. "beet_army_worm_adult" vs "beet_army_worm_larva")
    and same-stage different-species pairs. The hard negative map
    captures both confusion types automatically from the confusion matrix.
    """
    cm = confusion_matrix_np.astype(float).copy()
    np.fill_diagonal(cm, 0)

    hard_neg_map = {}
    for i in range(cm.shape[0]):
        row = cm[i]
        hard_neg_map[i] = (
            np.argsort(row)[-top_k:][::-1].tolist()
            if row.sum() > 0 else []
        )

    if save_path is not None:
        with open(save_path, "w") as f:
            json.dump({str(k): v for k, v in hard_neg_map.items()}, f)
        print(f"--> Hard negative map saved to {save_path}")

    return hard_neg_map


def load_hard_negative_map(path):
    with open(path) as f:
        return {int(k): v for k, v in json.load(f).items()}


# ---------------------------------------------------------------
# Augmentation (unchanged)
# ---------------------------------------------------------------

def apply_mixup(x, y, alpha=1.0):
    x   = x.clone()
    lam = float(np.random.beta(alpha, alpha)) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0)).to(x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def apply_cutmix(x, y, alpha=1.0):
    x   = x.clone()
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0)).to(x.device)
    y_a, y_b = y, y[idx]

    W, H    = x.size(2), x.size(3)
    cut_rat = np.sqrt(1.0 - lam)
    cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
    cx, cy  = np.random.randint(W), np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    x[:, :, bbx1:bbx2, bby1:bby2] = x[idx, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    return x, y_a, y_b, lam