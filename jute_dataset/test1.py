import torch
import torch.nn as nn
import torch.nn.functional as F

import os
import sys
import numpy as np

from tqdm import tqdm
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    average_precision_score
)

from sklearn.preprocessing import label_binarize

# ──────────────────────────────────────────────────────────────
# PATH SETUP
# ──────────────────────────────────────────────────────────────

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

SWIN_DIR = os.path.abspath(
    os.path.join(CURRENT_DIR, "..")
)

sys.path.insert(0, SWIN_DIR)

from arch_swin2 import get_model

# ──────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────

CONFIG = {

    "backbone": "swin_b",

    "data_path":
    r"/home/mca/SB_Research_Paper/Project/jute_pest_identification/Jute",

    "checkpoint":
    "./models/fold_1_jute1_DeWi-swin_b-Fusion-v3.pth",

    "batch_size": 16,

    "num_workers": 4,
}

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"\nDevice: {device}")

# ──────────────────────────────────────────────────────────────
# DATASET
# ──────────────────────────────────────────────────────────────

test_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])

dataset = ImageFolder(
    root=CONFIG["data_path"],
    transform=test_transform
)

loader = DataLoader(
    dataset,
    batch_size=CONFIG["batch_size"],
    shuffle=False,
    num_workers=CONFIG["num_workers"],
    pin_memory=True
)

num_classes = len(dataset.classes)

print(f"Classes: {num_classes}")
print(f"Images : {len(dataset)}")

# ──────────────────────────────────────────────────────────────
# MODEL
# ──────────────────────────────────────────────────────────────

model = get_model(
    num_classes=num_classes,
    backbone=CONFIG["backbone"]
).to(device)

checkpoint = torch.load(
    CONFIG["checkpoint"],
    map_location=device
)

model.load_state_dict(checkpoint)

print(f"\nLoaded checkpoint:")
print(CONFIG["checkpoint"])

model.eval()

# ──────────────────────────────────────────────────────────────
# TEST LOOP
# ──────────────────────────────────────────────────────────────

all_preds = []
all_labels = []
all_probs = []

running_correct = 0
running_total = 0

with torch.no_grad():

    loop = tqdm(loader, desc="Testing")

    for images, labels in loop:

        images = images.to(device)
        labels = labels.to(device)

        logits, _, _, _ = model(images)

        probs = torch.softmax(logits, dim=1)

        preds = torch.argmax(probs, dim=1)

        running_total += labels.size(0)

        running_correct += (
            preds == labels
        ).sum().item()

        all_preds.extend(
            preds.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

        all_probs.extend(
            probs.cpu().numpy()
        )

        acc = running_correct / running_total

        loop.set_postfix(
            acc=f"{acc:.4f}"
        )

# ──────────────────────────────────────────────────────────────
# NUMPY CONVERSION
# ──────────────────────────────────────────────────────────────

all_labels = np.array(all_labels)

all_preds = np.array(all_preds)

all_probs = np.array(all_probs)

# ──────────────────────────────────────────────────────────────
# STANDARD METRICS
# ──────────────────────────────────────────────────────────────

accuracy = accuracy_score(
    all_labels,
    all_preds
)

precision = precision_score(
    all_labels,
    all_preds,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_preds,
    average="weighted",
    zero_division=0
)

f1_weighted = f1_score(
    all_labels,
    all_preds,
    average="weighted",
    zero_division=0
)

f1_macro = f1_score(
    all_labels,
    all_preds,
    average="macro",
    zero_division=0
)

# ──────────────────────────────────────────────────────────────
# mAP
# ──────────────────────────────────────────────────────────────

labels_onehot = label_binarize(
    all_labels,
    classes=np.arange(num_classes)
)

ap_per_class = average_precision_score(
    labels_onehot,
    all_probs,
    average=None
)

mAP = np.mean(ap_per_class)

# ──────────────────────────────────────────────────────────────
# RESULTS
# ──────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("TEST RESULTS")
print("=" * 60)

print(f"Accuracy     : {accuracy:.4f}")
print(f"Precision    : {precision:.4f}")
print(f"Recall       : {recall:.4f}")
print(f"Weighted F1  : {f1_weighted:.4f}")
print(f"Macro F1     : {f1_macro:.4f}")
print(f"mAP          : {mAP:.4f}")

# ──────────────────────────────────────────────────────────────
# PER-CLASS AP
# ──────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("PER-CLASS AP")
print("=" * 60)

for i, ap in enumerate(ap_per_class):

    print(
        f"{dataset.classes[i]:25s} : {ap:.4f}"
    )

# ──────────────────────────────────────────────────────────────
# CLASSIFICATION REPORT
# ──────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    all_labels,
    all_preds,
    target_names=dataset.classes,
    digits=4
)

print(report)

# ──────────────────────────────────────────────────────────────
# CONFUSION MATRIX
# ──────────────────────────────────────────────────────────────

cm = confusion_matrix(
    all_labels,
    all_preds
)

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(cm)