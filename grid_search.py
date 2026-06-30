"""
random_search.py – Random hyperparameter search with early stopping
"""

import torch
import torch.nn as nn
import os
import random
import numpy as np
from collections import Counter
from tqdm import tqdm

# Your existing imports
from arch_swin3 import get_model
from dataset_swin1 import get_loaders, apply_mixup, apply_cutmix, load_hard_negative_map
from optim_swin3 import get_llrd_optimizer

# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------
BASE_CONFIG = {
    "data_path":   r"/home/mca/SB_Research_Paper/Project/IP102_Dataset/classification",
    "save_dir":    "./random_search_results",
    "hard_neg_map_path": "/home/mca/SB_Research_Paper/Project/src/swin-b/eval_results/hard_negative_map.json",
    "epochs_max":  15,          # max epochs per trial (early stopping may cut shorter)
    "patience":    5,           # early stopping patience
    "num_trials":  25,          # number of random combinations
    "gate_ent_coef": 0.01,
}

# ---------------------------------------------------------------
# Hyperparameter sampling ranges
# ---------------------------------------------------------------
def sample_hyperparams():
    return {
        "base_lr":       10 ** np.random.uniform(-4.5, -3.5),   # 3.16e-5 to 3.16e-4
        "batch_size":    random.choice([16, 32]),
        "triplet_margin": random.uniform(0.1, 0.4),
        "label_smoothing": random.choice([0.0, 0.1]),
        "dropout_rate":  random.uniform(0.2, 0.5),
        "weight_decay":  10 ** np.random.uniform(-3, -2),       # 0.001 to 0.01
    }

# ---------------------------------------------------------------
# Early stopping training for one trial
# ---------------------------------------------------------------
def train_one_trial(params, train_loader, val_loader, num_classes, device):
    base_lr = params["base_lr"]
    batch_size = params["batch_size"]
    triplet_margin = params["triplet_margin"]
    label_smoothing = params["label_smoothing"]
    dropout_rate = params["dropout_rate"]
    weight_decay = params["weight_decay"]

    model = get_model(num_classes=num_classes, backbone="swin_b").to(device)
    model.dropout.p = dropout_rate

    # Recreate loaders with the trial's batch size
    train_loader, val_loader, _ = get_loaders(
        BASE_CONFIG["data_path"],
        batch_size=batch_size,
        filter_small_classes=True
    )

    # Class weights
    counts = Counter(train_loader.dataset.targets)
    weights = [1.0 / counts.get(i, 1) for i in range(num_classes)]
    class_weights = torch.FloatTensor(weights).to(device)
    class_weights = class_weights / class_weights.sum() * num_classes
    criterion_ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    criterion_triplet = nn.TripletMarginLoss(margin=triplet_margin, p=2)

    # Hard negative map
    hard_neg_map = load_hard_negative_map(BASE_CONFIG["hard_neg_map_path"]) if os.path.exists(BASE_CONFIG["hard_neg_map_path"]) else None

    optimizer = get_llrd_optimizer(model, base_lr=base_lr, decay_rate=0.85, backbone="swin_b")
    for pg in optimizer.param_groups:
        pg['weight_decay'] = weight_decay

    # Freeze adaptive sigmas (short training)
    model.log_sigma_ce.requires_grad_(False)
    model.log_sigma_aux.requires_grad_(False)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=BASE_CONFIG["epochs_max"], eta_min=1e-7)

    best_val_acc = 0.0
    no_improve_epochs = 0
    deep_turn = True
    GATE_ENT_COEF = BASE_CONFIG["gate_ent_coef"]

    for epoch in range(BASE_CONFIG["epochs_max"]):
        model.train()
        cut_p = 0.3 if epoch < 20 else 0.1 if epoch < 65 else 0.05
        mix_alpha = 0.2 if epoch < 20 else 0.1

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            if deep_turn:
                logits, aux_logits, proj_features, gate_entropy = model(images)
                loss_ce = criterion_ce(logits, labels)
                loss_aux = criterion_ce(aux_logits, labels)
                # Triplet mining – use your existing function (imported from main or defined here)
                anc, pos, neg = mine_triplets(proj_features, labels, hard_neg_map)
                loss_triplet = criterion_triplet(anc, pos, neg) if anc is not None else torch.tensor(0.0, device=device)
                total_loss = loss_ce + loss_aux + 0.1 * loss_triplet - GATE_ENT_COEF * gate_entropy
            else:
                r = np.random.rand()
                if r < cut_p:
                    images, la, lb, lam = apply_cutmix(images, labels, alpha=mix_alpha)
                else:
                    images, la, lb, lam = apply_mixup(images, labels, alpha=1.0)
                logits, aux_logits, _, gate_entropy = model(images)
                loss_ce = lam * criterion_ce(logits, la) + (1-lam) * criterion_ce(logits, lb)
                loss_aux = lam * criterion_ce(aux_logits, la) + (1-lam) * criterion_ce(aux_logits, lb)
                total_loss = loss_ce + loss_aux - GATE_ENT_COEF * gate_entropy

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            deep_turn = not deep_turn

        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits, _, _, _ = model(images)
                _, pred = logits.max(1)
                correct += (pred == labels).sum().item()
                total += labels.size(0)
        val_acc = correct / total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        scheduler.step()
        if no_improve_epochs >= BASE_CONFIG["patience"]:
            print(f"Early stopping at epoch {epoch+1}")
            break

    return best_val_acc

# ---------------------------------------------------------------
# Utility: mine_triplets (copy from your main or import)
# ---------------------------------------------------------------
def mine_triplets(features, labels, hard_neg_map):
    # Placeholder – replace with your actual function
    from main_swin3 import mine_triplets
    return mine_triplets(features, labels, hard_neg_map)

# ---------------------------------------------------------------
# Main random search
# ---------------------------------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Random search on {device}, {BASE_CONFIG['num_trials']} trials")

    # Reference loader to get num_classes
    _, _, num_classes = get_loaders(BASE_CONFIG["data_path"], batch_size=32, filter_small_classes=True)

    best_val = 0.0
    best_params = None
    os.makedirs(BASE_CONFIG["save_dir"], exist_ok=True)

    for trial in range(BASE_CONFIG["num_trials"]):
        params = sample_hyperparams()
        print(f"\n--- Trial {trial+1}/{BASE_CONFIG['num_trials']} ---")
        print(f"Params: {params}")

        # Create fresh loaders (batch size may vary)
        train_loader, val_loader, _ = get_loaders(
            BASE_CONFIG["data_path"],
            batch_size=params["batch_size"],
            filter_small_classes=True
        )

        val_acc = train_one_trial(params, train_loader, val_loader, num_classes, device)
        print(f"Validation accuracy: {val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            best_params = params
            with open(os.path.join(BASE_CONFIG["save_dir"], "best_params.txt"), "w") as f:
                f.write(str(best_params) + f"\nBest val acc: {best_val:.4f}\n")

    print("\n=== Random Search Finished ===")
    print(f"Best validation accuracy: {best_val:.4f}")
    print(f"Best hyperparameters: {best_params}")