"""
evaluation.py — FINAL (compatible with main.py + arch_v3)

✔ Supports: swin_b / resnet50 / convnext_b
✔ Matches dataset filtering + transforms
✔ Handles 4 outputs from model
✔ Saves:
    - classification report
    - confusion matrix
    - per-class accuracy
    - hard negative map (for next training)
"""

import torch
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    top_k_accuracy_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ✅ YOUR FILES
from arch_swin3 import get_model
from dataset_swin1 import build_hard_negative_map


# ---------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------
EVAL_CONFIG = {
    "backbone": "swin_b",

    "model_path": "/home/mca/SB_Research_Paper/Project/src/swin-b/models/best_swin3_DeWi-swin_b-Fusion-v3.pth",

    "data_path": "/home/mca/SB_Research_Paper/Project/IP102_Dataset/classification",

    "save_dir": "./eval_results",

    "batch_size": 32,
    "resolution": 224,
    "num_classes": 102,

    "split": "test",   # "val" or "test"
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(EVAL_CONFIG["save_dir"], exist_ok=True)


# ---------------------------------------------------------------
# DATA LOADER (MATCHES dataset.py)
# ---------------------------------------------------------------
def get_eval_loader(data_path, batch_size, resolution, split):
    resize_to = int(resolution * 256 / 224)

    transform = transforms.Compose([
        transforms.Resize(resize_to),
        transforms.CenterCrop(resolution),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    split_dir = os.path.join(data_path, split)
    if not os.path.exists(split_dir):
        print(f"--> '{split}' not found, falling back to 'val'")
        split_dir = os.path.join(data_path, "val")

    dataset = datasets.ImageFolder(split_dir, transform=transform)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    return loader, dataset.classes


# ---------------------------------------------------------------
# INFERENCE
# ---------------------------------------------------------------
def run_inference(model, loader):
    model.eval()

    all_labels = []
    all_preds  = []
    all_probs  = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)

            # ✅ IMPORTANT: 4 outputs
            logits, _, _, _ = model(images)

            probs = torch.softmax(logits, dim=1)

            all_labels.append(labels.numpy())
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    return (
        np.concatenate(all_labels),
        np.concatenate(all_preds),
        np.concatenate(all_probs)
    )


# ---------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------
def compute_metrics(labels, preds, probs, class_names, save_dir):
    num_classes = len(class_names)

    top1 = (labels == preds).mean() * 100
    top5 = top_k_accuracy_score(
        labels, probs, k=5,
        labels=list(range(num_classes))
    ) * 100

    print(f"\n{'='*50}")
    print(f"Top-1 Accuracy : {top1:.2f}%")
    print(f"Top-5 Accuracy : {top5:.2f}%")
    print(f"{'='*50}\n")

    report = classification_report(
        labels, preds,
        target_names=class_names,
        digits=4,
        zero_division=0
    )

    print(report)

    # Save report
    with open(os.path.join(save_dir, "classification_report.txt"), "w") as f:
        f.write(report)

    # Per-class accuracy
    per_class_acc = []
    for i in range(num_classes):
        mask = labels == i
        if mask.sum() > 0:
            per_class_acc.append((preds[mask] == i).mean())
        else:
            per_class_acc.append(0.0)

    return top1, top5, per_class_acc


# ---------------------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------------------
def save_confusion_matrix(labels, preds, save_dir):
    cm = confusion_matrix(labels, preds)

    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    plt.figure(figsize=(20, 16))
    sns.heatmap(cm_norm, cmap="Blues", vmin=0, vmax=1,
                xticklabels=False, yticklabels=False)

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")

    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"--> Confusion matrix saved: {path}")

    return cm


# ---------------------------------------------------------------
# PER CLASS BAR
# ---------------------------------------------------------------
def save_per_class_bar(per_class_acc, class_names, save_dir):
    accs = np.array(per_class_acc) * 100
    idx = np.argsort(accs)

    plt.figure(figsize=(10, max(12, len(class_names)*0.18)))

    colors = ["red" if a < 50 else "green" for a in accs[idx]]

    plt.barh(range(len(idx)), accs[idx], color=colors)
    plt.yticks(range(len(idx)), [class_names[i] for i in idx], fontsize=5)

    plt.xlabel("Accuracy (%)")
    plt.title("Per-class Accuracy")

    path = os.path.join(save_dir, "per_class_accuracy.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"--> Per-class accuracy saved: {path}")


# ---------------------------------------------------------------
# MAIN EVAL
# ---------------------------------------------------------------
def evaluate():
    print(f"\nDevice  : {device}")
    print(f"Backbone: {EVAL_CONFIG['backbone']}")
    print(f"Model   : {EVAL_CONFIG['model_path']}\n")

    # Load model
    model = get_model(
        num_classes=EVAL_CONFIG["num_classes"],
        backbone=EVAL_CONFIG["backbone"]
    ).to(device)

    model.load_state_dict(
        torch.load(EVAL_CONFIG["model_path"], map_location=device),
        strict=True
    )

    # Data
    loader, class_names = get_eval_loader(
        EVAL_CONFIG["data_path"],
        EVAL_CONFIG["batch_size"],
        EVAL_CONFIG["resolution"],
        EVAL_CONFIG["split"]
    )

    print(f"Samples: {len(loader.dataset)}")
    print(f"Classes: {len(class_names)}\n")

    # Inference
    labels, preds, probs = run_inference(model, loader)

    # Metrics
    top1, top5, per_class_acc = compute_metrics(
        labels, preds, probs,
        class_names, EVAL_CONFIG["save_dir"]
    )

    # Confusion matrix
    cm = save_confusion_matrix(labels, preds, EVAL_CONFIG["save_dir"])

    # Per-class plot
    save_per_class_bar(per_class_acc, class_names, EVAL_CONFIG["save_dir"])

    # Hard negative map
    hnm_path = os.path.join(EVAL_CONFIG["save_dir"], "hard_negative_map.json")

    build_hard_negative_map(cm, top_k=3, save_path=hnm_path)

    print(f"\nSaved hard negative map → {hnm_path}")

    print(f"\nFINAL RESULTS:")
    print(f"Top-1: {top1:.2f}% | Top-5: {top5:.2f}%\n")


if __name__ == "__main__":
    evaluate()