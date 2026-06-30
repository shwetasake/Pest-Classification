"""
evaluate.py — Evaluation for all three backbone variants

Set EVAL_CONFIG["backbone"] to match the model you are evaluating.
Automatically saves hard_negative_map.json for the next training run.

After running:
  1. Check classification_report.txt and confusion_matrix.png
  2. Set CONFIG["hard_neg_map_path"] in main.py to the saved JSON
  3. Set CONFIG["baseline_path"] to the best checkpoint
  4. Re-run training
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
    precision_recall_fscore_support,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from arch_swin2   import get_model
from dataset_swin1 import build_hard_negative_map

# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------
EVAL_CONFIG = {
    # Match the backbone used during training
    "backbone":    "swin_b",   # "resnet50" | "swin_b" | "convnext_b"

    # Point to the best checkpoint for that backbone
    # "model_path":  "./models/best_DeWi-swin_b-Fusion.pth",
    #FOR SWIN2 EVALUATION
    "model_path":  "/home/mca/SB_Research_Paper/Project/src/swin-b/models/best_2_DeWi-swin_b-Fusion-v3.pth",


    "data_path":   r"/home/mca/SB_Research_Paper/Project/IP102_Dataset/classification",
    "save_dir":    "./eval_results",
    "num_classes": 102,
    "batch_size":  32,
    "resolution":  224,

    # "val" for quick dev checks, "test" for final paper numbers
    "split":       "test",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(EVAL_CONFIG["save_dir"], exist_ok=True)


def get_eval_loader(data_path, batch_size, resolution, split):
    resize_to = int(resolution * 256 / 224)
    tf = transforms.Compose([
        transforms.Resize(resize_to),
        transforms.CenterCrop(resolution),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    split_dir = os.path.join(data_path, split)
    if not os.path.exists(split_dir):
        print(f"--> '{split}' not found, falling back to 'val'.")
        split_dir = os.path.join(data_path, "val")
    ds     = datasets.ImageFolder(split_dir, transform=tf)
    loader = DataLoader(ds, batch_size=batch_size,
                        shuffle=False, num_workers=4, pin_memory=True)
    return loader, ds.classes


def run_inference(model, loader):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="  Evaluating"):
            # logits, _, _ = model(images.to(device))  --- SWIN1
            #FOR SWIN2
            logits, _, _, _ = model(images.to(device))
            probs        = torch.softmax(logits, dim=1)
            all_labels.append(labels.cpu().numpy())
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    return (np.concatenate(all_labels),
            np.concatenate(all_preds),
            np.concatenate(all_probs))


def compute_metrics(all_labels, all_preds, all_probs, class_names, save_dir):
    num_classes = len(class_names)
    top1 = float((all_labels == all_preds).mean() * 100)
    top5 = float(top_k_accuracy_score(
        all_labels, all_probs, k=5,
        labels=list(range(num_classes))) * 100)

    print(f"\n{'='*55}")
    print(f"  Top-1 Accuracy : {top1:.2f}%")
    print(f"  Top-5 Accuracy : {top5:.2f}%")
    print(f"{'='*55}\n")

    report = classification_report(
        all_labels, all_preds,
        target_names=class_names, digits=4, zero_division=0)
    print(report)

    rpath = os.path.join(save_dir,
                          f"report_{EVAL_CONFIG['backbone']}.txt")
    with open(rpath, "w") as f:
        f.write(f"Backbone: {EVAL_CONFIG['backbone']}\n")
        f.write(f"Top-1: {top1:.2f}%\nTop-5: {top5:.2f}%\n\n{report}")
    print(f"--> Report saved to {rpath}")

    per_class_acc = []
    for c in range(num_classes):
        mask = (all_labels == c)
        per_class_acc.append(
            float((all_preds[mask] == c).mean()) if mask.sum() > 0 else 0.0)

    sorted_idx = np.argsort(per_class_acc)
    print("--- 5 Worst Classes ---")
    for idx in sorted_idx[:5]:
        print(f"  [{idx:>3}] {class_names[idx]:<40} "
              f"{per_class_acc[idx]*100:.1f}%")
    print("--- 5 Best Classes ---")
    for idx in sorted_idx[-5:][::-1]:
        print(f"  [{idx:>3}] {class_names[idx]:<40} "
              f"{per_class_acc[idx]*100:.1f}%")

    return top1, top5, per_class_acc


def save_confusion_matrix(all_labels, all_preds, save_dir):
    cm      = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
    fig, ax = plt.subplots(figsize=(28, 24))
    sns.heatmap(cm_norm, ax=ax, cmap="Blues",
                xticklabels=False, yticklabels=False,
                vmin=0, vmax=1, linewidths=0,
                cbar_kws={"label": "Recall per class"})
    ax.set_xlabel("Predicted class", fontsize=14)
    ax.set_ylabel("True class",      fontsize=14)
    ax.set_title(f"Confusion Matrix — {EVAL_CONFIG['backbone']}", fontsize=16)
    path = os.path.join(save_dir,
                         f"confusion_{EVAL_CONFIG['backbone']}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"--> Confusion matrix saved to {path}")
    return cm


def save_per_class_bar(per_class_acc, class_names, save_dir):
    accs = np.array(per_class_acc) * 100
    idx  = np.argsort(accs)
    fig, ax = plt.subplots(figsize=(10, max(12, len(class_names) * 0.18)))
    colors = ["#d9534f" if a < 50 else "#5cb85c" for a in accs[idx]]
    ax.barh(range(len(idx)), accs[idx], color=colors, height=0.8)
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([class_names[i] for i in idx], fontsize=5)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title(f"Per-class accuracy — {EVAL_CONFIG['backbone']} "
                 f"(red < 50%)")
    ax.axvline(x=50, color="gray", linestyle="--", linewidth=0.8)
    path = os.path.join(save_dir,
                         f"per_class_{EVAL_CONFIG['backbone']}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"--> Per-class bar chart saved to {path}")


def evaluate():
    print(f"\nDevice  : {device}")
    print(f"Backbone: {EVAL_CONFIG['backbone']}")
    print(f"Model   : {EVAL_CONFIG['model_path']}")
    print(f"Split   : {EVAL_CONFIG['split']}\n")

    if not os.path.exists(EVAL_CONFIG["model_path"]):
        print(f"[ERROR] Model not found: {EVAL_CONFIG['model_path']}")
        return

    model = get_model(
        num_classes=EVAL_CONFIG["num_classes"],
        backbone=EVAL_CONFIG["backbone"]
    ).to(device)
    model.load_state_dict(
        torch.load(EVAL_CONFIG["model_path"], map_location=device),
        strict=True
    )

    total_p = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_p:,}\n")

    loader, class_names = get_eval_loader(
        EVAL_CONFIG["data_path"], EVAL_CONFIG["batch_size"],
        EVAL_CONFIG["resolution"], EVAL_CONFIG["split"]
    )
    print(f"Eval samples: {len(loader.dataset)}")
    print(f"Classes     : {len(class_names)}\n")

    all_labels, all_preds, all_probs = run_inference(model, loader)

    top1, top5, per_class_acc = compute_metrics(
        all_labels, all_preds, all_probs,
        class_names, EVAL_CONFIG["save_dir"]
    )

    cm = save_confusion_matrix(all_labels, all_preds, EVAL_CONFIG["save_dir"])
    save_per_class_bar(per_class_acc, class_names, EVAL_CONFIG["save_dir"])

    # Auto-save hard negative map for next training run
    hnm_path = os.path.join(EVAL_CONFIG["save_dir"],
                             f"hard_negative_map_2_{EVAL_CONFIG['backbone']}.json")
    build_hard_negative_map(cm, top_k=3, save_path=hnm_path)

    # Save CSV
    pd.DataFrame(
        classification_report(all_labels, all_preds,
                              target_names=class_names,
                              output_dict=True, zero_division=0)
    ).transpose().to_csv(
        os.path.join(EVAL_CONFIG["save_dir"],
                     f"metrics_{EVAL_CONFIG['backbone']}.csv")
    )

    print(f"\n{'='*55}")
    print(f"  Final: Top-1 = {top1:.2f}% | Top-5 = {top5:.2f}%")
    print(f"\n  NEXT STEPS FOR RUN 2:")
    print(f"  1. In main.py CONFIG:")
    print(f"     hard_neg_map_path = '{hnm_path}'")
    print(f"     baseline_path     = './models/best_DeWi-"
          f"{EVAL_CONFIG['backbone']}-Fusion.pth'")
    print(f"  2. Re-run training")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    evaluate()