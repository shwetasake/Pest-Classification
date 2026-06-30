"""
evaluate_repurposed.py — Evaluation for Mixed IP102
"""

import torch
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import Counter
from torchvision import datasets
from sklearn.metrics import (classification_report, confusion_matrix,
                              top_k_accuracy_score)
import matplotlib
matplotlib.use("Agg")

from arch_swin3        import get_model
from dataset_swin4     import get_loaders, build_hard_negative_map, load_hard_negative_map
from torchvision       import transforms
from torch.utils.data  import DataLoader

EVAL_CONFIG = {
    "backbone":   "swin_b",
    "model_path": r"/home/mca/SB_Research_Paper/Project/src/swin-b/models_lifestage/best2.1_Mixed-IP102-swin_b-v1.pth",
    "data_path":  r"/home/mca/SB_Research_Paper/Project/Repurposed IP102 merged-class",
    "save_dir":   "./eval_results_repurposed",
    "batch_size": 32,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(EVAL_CONFIG["save_dir"], exist_ok=True)


def evaluate():
    # ── Step 1: get filtered class list (same as training) ──────────────
    train_ds_full = datasets.ImageFolder(
        os.path.join(EVAL_CONFIG["data_path"], "train")
    )
    counts           = Counter(train_ds_full.targets)
    kept_old_indices = sorted([c for c, n in counts.items() if n >= 10])
    class_names      = [train_ds_full.classes[i] for i in kept_old_indices]
    old_to_new       = {old: new for new, old in enumerate(kept_old_indices)}
    num_classes      = len(class_names)
    print(f"Filtered classes: {num_classes}  |  Names sample: {class_names[:3]}")

    # ── Step 2: build test loader ────────────────────────────────────────
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    test_ds = datasets.ImageFolder(
        os.path.join(EVAL_CONFIG["data_path"], "test"),
        transform=test_transform
    )
    test_loader = DataLoader(
        test_ds, batch_size=EVAL_CONFIG["batch_size"],
        shuffle=False, num_workers=4, pin_memory=True
    )
    print(f"Test samples: {len(test_ds)}")

    # ── Step 3: load model ───────────────────────────────────────────────
    model = get_model(num_classes=num_classes,
                      backbone=EVAL_CONFIG["backbone"]).to(device)
    model.load_state_dict(
        torch.load(EVAL_CONFIG["model_path"], map_location=device),
        strict=True
    )
    model.eval()

    # ── Step 4: inference ────────────────────────────────────────────────
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            logits, _, _, _ = model(images)
            probs = torch.softmax(logits, dim=1)
            all_labels.append(labels.cpu().numpy())
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_labels = np.concatenate(all_labels)
    all_preds  = np.concatenate(all_preds)
    all_probs  = np.concatenate(all_probs)

    # ── Step 5: remap test labels using old_to_new, drop unknown classes ─
    # Test set uses raw ImageFolder indices (0-166).
    # We need to remap them to filtered indices (0-141).
    # Samples whose class was filtered out are dropped.
    keep_mask  = np.array([l in old_to_new for l in all_labels])
    all_labels = np.array([old_to_new[l] for l in all_labels[keep_mask]])
    all_preds  = all_preds[keep_mask]
    all_probs  = all_probs[keep_mask]
    print(f"Test samples after dropping filtered classes: "
          f"{keep_mask.sum()} / {len(keep_mask)}")

    # ── Step 6: metrics ──────────────────────────────────────────────────
    top1 = float((all_labels == all_preds).mean() * 100)
    top5 = float(top_k_accuracy_score(
        all_labels, all_probs, k=5,
        labels=list(range(num_classes))
    ) * 100)

    print(f"\nTop-1 Accuracy : {top1:.2f}%")
    print(f"Top-5 Accuracy : {top5:.2f}%")

    report = classification_report(
        all_labels, all_preds,
        labels=list(range(num_classes)),
        target_names=class_names,
        digits=4, zero_division=0
    )
    print(report)

    # ── Step 7: save outputs ─────────────────────────────────────────────
    with open(os.path.join(EVAL_CONFIG["save_dir"], "report.txt"), "w") as f:
        f.write(f"Top-1: {top1:.2f}%\nTop-5: {top5:.2f}%\n\n{report}")

    cm       = confusion_matrix(all_labels, all_preds,
                                labels=list(range(num_classes)))
    hnm_path = os.path.join(EVAL_CONFIG["save_dir"],
                            "hard_negative_map_mixed_ip102_2.1.json")
    build_hard_negative_map(cm, top_k=3, save_path=hnm_path)
    print(f"\nHard negative map -> {hnm_path}")
    print("Set this in main CONFIG['hard_neg_map_path'] for run 2.")

    pd.DataFrame(
        classification_report(
            all_labels, all_preds,
            labels=list(range(num_classes)),
            target_names=class_names,
            output_dict=True, zero_division=0
        )
    ).transpose().to_csv(
        os.path.join(EVAL_CONFIG["save_dir"], "metrics.csv")
    )

    # Per-class accuracy — worst 10
    per_class_acc = []
    for c in range(num_classes):
        mask = (all_labels == c)
        per_class_acc.append(
            float((all_preds[mask] == c).mean()) if mask.sum() > 0 else 0.0
        )
    worst = np.argsort(per_class_acc)[:10]
    print("\n--- 10 Worst Classes ---")
    for idx in worst:
        print(f"  [{idx:>3}] {class_names[idx]:<50} "
              f"{per_class_acc[idx]*100:.1f}%")


if __name__ == "__main__":
    evaluate()