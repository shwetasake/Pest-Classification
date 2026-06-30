"""
main.py — Updated for arch_v3 (Swin-B + FPN + MSFE)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os
import time
import numpy as np
from collections import Counter
from tqdm import tqdm
from torchvision import transforms

# Updated imports to match your specific file naming
from arch_swin3 import get_model  
from dataset_swin1 import (get_loaders, apply_mixup, apply_cutmix,
                           load_hard_negative_map)
from optim_swin3 import get_llrd_optimizer

# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------
CONFIG = {
    "backbone":    "swin_b",
    "data_path":   r"/home/mca/SB_Research_Paper/Project/IP102_Dataset/classification",
    "save_dir":    "./models",
    "baseline_path": "/home/mca/SB_Research_Paper/Project/src/swin-b/models/best_swin3_DeWi-swin_b-Fusion-v3.pth",
    "resume_from_epoch": 0,
    "hard_neg_map_path": "/home/mca/SB_Research_Paper/Project/src/swin-b/eval_results/hard_negative_map.json",
    
    # Best hyperparameters from random search
    "batch_size":  16,
    "epochs":      80,
    "base_lr":     4.65412725034103e-05,
    "triplet_margin": 0.13913398286007897,
    "label_smoothing": 0.1,
    "dropout_rate": 0.22350977273000827,
    "weight_decay": 0.0042948706764252146,
    "gate_ent_coef": 0.01,
}

# Accessing global config safely
GATE_ENT_COEF = CONFIG["gate_ent_coef"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def mine_triplets(features, labels, hard_neg_map=None):
    f = F.normalize(features.detach(), p=2, dim=1)
    dist = torch.cdist(f, f, p=2)
    idx = torch.arange(len(labels), device=labels.device)
    anchors, positives, negatives = [], [], []

    for i in range(len(labels)):
        cls = labels[i].item()
        pos_mask = (labels == cls) & (idx != i)
        neg_mask = (labels != cls)
        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            continue

        pd = dist[i].clone()
        pd[~pos_mask] = -1e9
        pos_idx = pd.argmax().item()

        if hard_neg_map is not None:
            guided = torch.zeros_like(neg_mask)
            for hc in hard_neg_map.get(cls, []):
                guided = guided | (labels == hc)
            guided = guided & neg_mask
            active = guided if guided.sum() > 0 else neg_mask
        else:
            active = neg_mask

        nd = dist[i].clone()
        nd[~active] = 1e9
        neg_idx = nd.argmin().item()

        anchors.append(features[i])
        positives.append(features[pos_idx])
        negatives.append(features[neg_idx])

    if len(anchors) == 0:
        return None, None, None
    return torch.stack(anchors), torch.stack(positives), torch.stack(negatives)

def adaptive_loss(loss_ce, loss_aux, loss_triplet, log_sigma_ce, log_sigma_aux, triplet_weight=0.1):
    prec_ce = torch.exp(-2.0 * log_sigma_ce)
    prec_aux = torch.exp(-2.0 * log_sigma_aux)
    total = (prec_ce * loss_ce + log_sigma_ce +
             prec_aux * loss_aux + log_sigma_aux +
             triplet_weight * loss_triplet)
    return total, {
        "ce": loss_ce.item(),
        "aux": loss_aux.item(),
        "tri": loss_triplet.item(),
        "s_ce": float(torch.exp(log_sigma_ce).item()),
        "s_aux": float(torch.exp(log_sigma_aux).item()),
    }

def train_final_sota():
    backbone = CONFIG["backbone"]
    resume_epoch = CONFIG.get("resume_from_epoch", 0)
    os.makedirs(CONFIG["save_dir"], exist_ok=True)

    print(f"\nDevice  : {device}")
    print(f"Backbone: {backbone}")
    print(f"Gate entropy coef: {GATE_ENT_COEF}")
    print(f"Best hyperparameters: base_lr={CONFIG['base_lr']:.2e}, batch_size={CONFIG['batch_size']}, "
          f"triplet_margin={CONFIG['triplet_margin']:.3f}, label_smoothing={CONFIG['label_smoothing']}, "
          f"dropout={CONFIG['dropout_rate']:.3f}, weight_decay={CONFIG['weight_decay']:.2e}")

    # 1. Data (using best batch size)
    train_loader, val_loader, num_classes = get_loaders(
        CONFIG["data_path"],
        batch_size=CONFIG["batch_size"],
        filter_small_classes=True
    )

    # 2. Model
    model = get_model(num_classes=num_classes, backbone=backbone).to(device)

    # Apply best dropout rate
    model.dropout.p = CONFIG["dropout_rate"]
    print(f"--> Set fusion gate dropout to {CONFIG['dropout_rate']}")

    # Optionally load baseline checkpoint
    baseline = CONFIG.get("baseline_path", "")
    if baseline and os.path.exists(baseline):
        state = torch.load(baseline, map_location=device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"--> [Baseline] Loaded: {baseline}")
    else:
        print("--> [Baseline] None — ImageNet pretrained backbone only.")

    # 3. Class weights
    counts = Counter(train_loader.dataset.targets)
    weights = [1.0 / counts.get(i, 1) for i in range(num_classes)]
    class_weights = torch.FloatTensor(weights).to(device)
    class_weights = class_weights / class_weights.sum() * num_classes

    # 4. Hard negative map
    hard_neg_map = None
    hnm = CONFIG.get("hard_neg_map_path", "")
    if hnm and os.path.exists(hnm):
        hard_neg_map = load_hard_negative_map(hnm)
        print(f"--> [Hard Neg Map] Loaded: {hnm}")

    # 5. Losses (using best hyperparameters)
    criterion_ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=CONFIG["label_smoothing"])
    criterion_triplet = nn.TripletMarginLoss(margin=CONFIG["triplet_margin"], p=2)

    # 6. Optimizer with best base_lr and weight_decay
    optimizer = get_llrd_optimizer(
        model, base_lr=CONFIG["base_lr"],
        decay_rate=0.85, backbone=backbone
    )
    # Override weight decay
    for param_group in optimizer.param_groups:
        param_group['weight_decay'] = CONFIG["weight_decay"]
    print(f"--> Applied weight decay {CONFIG['weight_decay']} to all param groups")

    # 7. Adaptive sigmas
    model.log_sigma_ce.requires_grad_(False)
    model.log_sigma_aux.requires_grad_(False)

    # 8. Scheduler
    warmup_sched = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.05, end_factor=1.0, total_iters=10
    )
    cosine_sched = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["epochs"] - 10, eta_min=1e-7
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[10]
    )

    best_acc = 0.0
    run_name = f"DeWi-{backbone}-Fusion-v3"
    deep_turn = True

    # 9. Training loop
    for epoch in range(CONFIG["epochs"]):
        if epoch < resume_epoch:
            scheduler.step()
            continue

        if epoch == 10:
            model.log_sigma_ce.requires_grad_(True)
            model.log_sigma_aux.requires_grad_(True)
            print("--> [Epoch 10] Adaptive loss weights unfrozen.")

        model.train()
        start_time = time.time()
        running_loss = 0.0
        running_tri = 0.0
        running_gent = 0.0
        deep_count = 0

        # Augmentation intensity schedule
        cut_p = 0.3 if epoch < 20 else 0.1 if epoch < 65 else 0.05
        mix_alpha = 0.2 if epoch < 20 else 0.1

        train_loop = tqdm(train_loader, desc=f"Epoch {epoch+1:3d}/{CONFIG['epochs']}")

        for images, labels in train_loop:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            if deep_turn:
                # DEEP step: clean batch + triplet + CE
                logits, aux_logits, proj_features, gate_entropy = model(images)
                
                loss_ce = criterion_ce(logits, labels)
                loss_aux = criterion_ce(aux_logits, labels)

                anc, pos, neg = mine_triplets(proj_features, labels, hard_neg_map)
                loss_triplet = (criterion_triplet(anc, pos, neg) if anc is not None 
                                else torch.tensor(0.0, device=device))

                total_loss, log_dict = adaptive_loss(
                    loss_ce, loss_aux, loss_triplet,
                    model.log_sigma_ce, model.log_sigma_aux, triplet_weight=0.1
                )
                total_loss = total_loss - GATE_ENT_COEF * gate_entropy

                running_tri += loss_triplet.item()
                deep_count += 1
            else:
                # WIDE step: Mixup/CutMix, CE only
                r = np.random.rand()
                if r < cut_p:
                    images, la, lb, lam = apply_cutmix(images, labels, alpha=mix_alpha)
                else:
                    images, la, lb, lam = apply_mixup(images, labels, alpha=1.0)

                logits, aux_logits, _, gate_entropy = model(images)
                
                loss_ce = lam * criterion_ce(logits, la) + (1 - lam) * criterion_ce(logits, lb)
                loss_aux = lam * criterion_ce(aux_logits, la) + (1 - lam) * criterion_ce(aux_logits, lb)
                
                total_loss, log_dict = adaptive_loss(
                    loss_ce, loss_aux, torch.tensor(0.0, device=device),
                    model.log_sigma_ce, model.log_sigma_aux, triplet_weight=0.0
                )
                total_loss = total_loss - GATE_ENT_COEF * gate_entropy

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += total_loss.item()
            running_gent += gate_entropy.item()
            deep_turn = not deep_turn
            
            train_loop.set_postfix(
                next="D" if deep_turn else "W",
                ce=f"{log_dict['ce']:.3f}",
                gEnt=f"{gate_entropy.item():.3f}"
            )

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits, _, _, _ = model(images)
                _, predicted = logits.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = val_correct / val_total
        avg_loss = running_loss / len(train_loader)
        avg_gent = running_gent / len(train_loader)
        elapsed = time.time() - start_time

        scheduler.step()

        print(f"Epoch {epoch+1:3d} | Loss: {avg_loss:.4f} | Val: {val_acc:.4f} | Best: {best_acc:.4f} | G-Ent: {avg_gent:.3f} | Time: {elapsed:.0f}s")

        # Save checkpoints
        torch.save(model.state_dict(), os.path.join(CONFIG["save_dir"], f"latest_swin3_{run_name}.pth"))
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(CONFIG["save_dir"], f"best_swin3_{run_name}.pth"))
            print(f"--> New best model saved with val_acc: {val_acc:.4f}")

    print(f"\nTraining complete. Best validation accuracy: {best_acc:.4f}")

if __name__ == "__main__":
    train_final_sota()