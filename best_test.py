"""
test.py — Evaluate trained HiTFuseNet model on IP102 test set
"""

import torch
import torch.nn as nn
import os
import numpy as np
from collections import Counter
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from arch_swin3 import get_model
from dataset_swin1 import get_loaders, load_hard_negative_map

# ---------------------------------------------------------------
# CONFIGURATION (must match training config)
# ---------------------------------------------------------------
CONFIG = {
    "backbone": "swin_b",
    "data_path": r"/home/mca/SB_Research_Paper/Project/IP102_Dataset/classification",
    "model_path": "/home/mca/SB_Research_Paper/Project/src/swin-b/models/best_swin3_DeWi-swin_b-Fusion-v3.pth",  # path to your best model
    "batch_size": 16,           # must match training batch size
    "dropout_rate": 0.2235,     # best dropout from random search
    "label_smoothing": 0.1,     # for consistency (not used in eval)
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def create_test_loader(data_path, batch_size):
    """Create test loader with same transform as validation."""
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    
    test_dir = os.path.join(data_path, "test")
    test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)
    
    # Apply same class filtering as in training (if any)
    # This is important: the test set must use the same class indices as training
    # For simplicity, we assume the test set already has the filtered classes
    # If you used filter_small_classes=True during training, you must apply same filtering here
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size,
        shuffle=False, num_workers=4, pin_memory=True
    )
    
    return test_loader, len(test_dataset.classes)

def evaluate_model(model, test_loader, device):
    """Evaluate model and return predictions and ground truth."""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            
            logits, _, _, _ = model(images)
            preds = logits.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels)

def compute_metrics(preds, labels, class_names=None):
    """Compute accuracy, precision, recall, F1-score."""
    accuracy = (preds == labels).sum() / len(labels)
    
    # Per-class metrics
    report = classification_report(labels, preds, target_names=class_names, output_dict=True, zero_division=0)
    
    macro_precision = report['macro avg']['precision']
    macro_recall = report['macro avg']['recall']
    macro_f1 = report['macro avg']['f1-score']
    weighted_precision = report['weighted avg']['precision']
    weighted_recall = report['weighted avg']['recall']
    weighted_f1 = report['weighted avg']['f1-score']
    
    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "full_report": report
    }

def main():
    print(f"\nDevice: {device}")
    print(f"Loading model from: {CONFIG['model_path']}")
    
    # First, get the number of classes from training to ensure consistency
    # We need to load the training loader to get the filtered class count
    train_loader, val_loader, num_classes = get_loaders(
        CONFIG["data_path"],
        batch_size=CONFIG["batch_size"],
        filter_small_classes=True
    )
    print(f"Number of classes (filtered): {num_classes}")
    
    # Create model with same configuration as training
    model = get_model(num_classes=num_classes, backbone=CONFIG["backbone"]).to(device)
    
    # Apply dropout rate (though dropout is disabled in eval mode)
    model.dropout.p = CONFIG["dropout_rate"]
    
    # Load trained weights
    if not os.path.exists(CONFIG["model_path"]):
        print(f"Error: Model file not found at {CONFIG['model_path']}")
        return
    
    state_dict = torch.load(CONFIG["model_path"], map_location=device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    
    if missing:
        print(f"Warning: Missing keys in checkpoint: {missing[:5]}...")
    if unexpected:
        print(f"Warning: Unexpected keys in checkpoint: {unexpected[:5]}...")
    
    print("Model loaded successfully")
    
    # Create test loader
    test_loader, test_num_classes = create_test_loader(CONFIG["data_path"], CONFIG["batch_size"])
    
    # Verify class count matches
    if test_num_classes != num_classes:
        print(f"Warning: Test set has {test_num_classes} classes, but model expects {num_classes}")
        print("This may cause misalignment. Ensure test set uses same filtered classes.")
    
    # Get class names for report
    test_dir = os.path.join(CONFIG["data_path"], "test")
    test_dataset = torchvision.datasets.ImageFolder(test_dir, transform=None)
    class_names = test_dataset.classes
    # Note: if filtered, these may not align perfectly – use with caution
    
    # Evaluate
    print("\nRunning evaluation on test set...")
    preds, labels = evaluate_model(model, test_loader, device)
    
    # Compute metrics
    metrics = compute_metrics(preds, labels, class_names)
    
    # Print results
    print("\n" + "="*60)
    print("TEST SET RESULTS")
    print("="*60)
    print(f"\nAccuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    print(f"\nMacro Average:")
    print(f"  Precision: {metrics['macro_precision']:.4f}")
    print(f"  Recall:    {metrics['macro_recall']:.4f}")
    print(f"  F1-Score:  {metrics['macro_f1']:.4f}")
    print(f"\nWeighted Average:")
    print(f"  Precision: {metrics['weighted_precision']:.4f}")
    print(f"  Recall:    {metrics['weighted_recall']:.4f}")
    print(f"  F1-Score:  {metrics['weighted_f1']:.4f}")
    
    # Optional: Save confusion matrix
    cm = confusion_matrix(labels, preds)
    np.save(os.path.join(os.path.dirname(CONFIG["model_path"]), "confusion_matrix.npy"), cm)
    print(f"\nConfusion matrix saved to: {os.path.dirname(CONFIG['model_path'])}/confusion_matrix.npy")
    
    # Optional: Save detailed classification report
    report_df = pd.DataFrame(metrics['full_report']).transpose()
    report_df.to_csv(os.path.join(os.path.dirname(CONFIG["model_path"]), "classification_report.csv"))
    print(f"Detailed report saved to: {os.path.dirname(CONFIG['model_path'])}/classification_report.csv")

if __name__ == "__main__":
    import torchvision
    import pandas as pd
    main()