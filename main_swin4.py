"""
main_repurposed.py — Training on Mixed IP102 (167 species×life-stage classes)

What changed from main.py (IP102 102-class version):
─────────────────────────────────────────────────────
1. Imports dataset_repurposed instead of dataset_swin1
   - MIN_SAMPLES_PER_CLASS = 10 (was 25) because life-stage combos are rare
   - get_test_loader added for final evaluation

2. num_classes is auto-detected from folders (expect ~130-167 after filter)
   model = get_model(num_classes=num_classes, backbone=backbone)
   No hardcoded 102 anywhere.

3. data_path points to Mixed IP102 folder structure
   (train/val/test each with 167 subfolders)

4. baseline_path = "" — starting fresh, no IP102 102-class checkpoint
   The Swin-B backbone still loads ImageNet pretrained weights via timm.
   Only the classification head (fc, aux_fc) is randomly initialized
   with the correct output size for this dataset.

5. hard_neg_map_path = "" initially — run evaluate_repurposed.py after
   first training run to generate the map, then set the path for run 2.

6. Everything else identical: FPN, MSFE, CBAM, GeM, fusion gate,
   triplet loss, adaptive loss weighting, DeWi alternating steps.
   The architecture doesn't care about num_classes beyond the final linear.

Why triplet loss still makes sense for Mixed IP102:
   With 167 classes, same-species-different-stage pairs are natural
   hard negatives (look very similar). The triplet loss + confusion-guided
   mining will specifically learn to push apart e.g.
   "beet_army_worm_adult" vs "beet_army_worm_larva" embeddings,
   which is exactly the core challenge of this dataset.
─────────────────────────────────────────────────────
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

from arch_swin3        import get_model
from dataset_swin4 import (get_loaders, apply_mixup, apply_cutmix,
                                 load_hard_negative_map)
from optim_swin3       import get_llrd_optimizer

# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------
CONFIG = {
    "backbone":    "swin_b",

    # Point this to your Mixed IP102 folder that contains train/val/test
    "data_path":   r"/home/mca/SB_Research_Paper/Project/Repurposed IP102 merged-class",

    "save_dir":    "./models_lifestage",

    # No pretrained checkpoint from 102-class run — start fresh
    # The Swin-B backbone itself still loads ImageNet weights via timm
    "baseline_path": "/home/mca/SB_Research_Paper/Project/src/swin-b/models_lifestage/best2_Mixed-IP102-swin_b-v1.pth",

    "resume_from_epoch": 0,

    # Leave empty for run 1; after evaluate_repurposed.py generates it,
    # set path here for run 2
    "hard_neg_map_path": "/home/mca/SB_Research_Paper/Project/src/swin-b/eval_results_repurposed/hard_negative_map_mixed_ip102.json",

    "batch_size":  32,
    "epochs":      100,
    "base_lr":     1e-4,
    "gate_ent_coef": 0.01,
}

GATE_ENT_COEF = CONFIG["gate_ent_coef"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------
# Triplet mining (identical to main.py)
# ---------------------------------------------------------------

def mine_triplets(features, labels, hard_neg_map=None):
    """
    Batch-hard triplet mining with optional confusion-guided negatives.

    For Mixed IP102 this is particularly powerful: without a hard_neg_map,
    the miner will naturally find same-species-different-stage pairs as
    hard negatives (they will be close in embedding space). With the map
    from a previous run's confusion matrix, it explicitly targets the
    most commonly confused class pairs.
    """
    f    = F.normalize(features.detach(), p=2, dim=1)
    dist = torch.cdist(f, f, p=2)
    idx  = torch.arange(len(labels), device=labels.device)
    anchors, positives, negatives = [], [], []

    for i in range(len(labels)):
        cls      = labels[i].item()
        pos_mask = (labels == cls) & (idx != i)
        neg_mask = (labels != cls)
        if pos_mask.sum() == 0 or neg_mask.sum() == 0:
            continue

        pd            = dist[i].clone()
        pd[~pos_mask] = -1e9
        pos_idx       = pd.argmax().item()

        if hard_neg_map is not None:
            guided = torch.zeros_like(neg_mask)
            for hc in hard_neg_map.get(cls, []):
                guided = guided | (labels == hc)
            guided = guided & neg_mask
            active = guided if guided.sum() > 0 else neg_mask
        else:
            active = neg_mask

        nd          = dist[i].clone()
        nd[~active] = 1e9
        neg_idx     = nd.argmin().item()

        anchors.append(features[i])
        positives.append(features[pos_idx])
        negatives.append(features[neg_idx])

    if len(anchors) == 0:
        return None, None, None
    return torch.stack(anchors), torch.stack(positives), torch.stack(negatives)


# ---------------------------------------------------------------
# Adaptive loss (identical to main.py)
# ---------------------------------------------------------------

def adaptive_loss(loss_ce, loss_aux, loss_triplet,
                  log_sigma_ce, log_sigma_aux, triplet_weight=0.1):
    prec_ce  = torch.exp(-2.0 * log_sigma_ce)
    prec_aux = torch.exp(-2.0 * log_sigma_aux)
    total = (prec_ce  * loss_ce  + log_sigma_ce  +
             prec_aux * loss_aux + log_sigma_aux  +
             triplet_weight * loss_triplet)
    return total, {
        "ce":    loss_ce.item(),
        "aux":   loss_aux.item(),
        "tri":   loss_triplet.item(),
        "s_ce":  float(torch.exp(log_sigma_ce).item()),
        "s_aux": float(torch.exp(log_sigma_aux).item()),
    }


# ---------------------------------------------------------------
# Training
# ---------------------------------------------------------------

def train():
    backbone     = CONFIG["backbone"]
    resume_epoch = CONFIG.get("resume_from_epoch", 0)
    os.makedirs(CONFIG["save_dir"], exist_ok=True)

    print(f"\nDevice       : {device}")
    print(f"Backbone     : {backbone}")
    print(f"Gate ent coef: {GATE_ENT_COEF}")
    print(f"Dataset      : Mixed IP102 (species × life-stage)")

    # 1. Data
    train_loader, val_loader, num_classes = get_loaders(
        CONFIG["data_path"],
        batch_size=CONFIG["batch_size"],
        filter_small_classes=True
    )
    print(f"--> {num_classes} classes after filtering | "
          f"Train: {len(train_loader.dataset)} | "
          f"Val: {len(val_loader.dataset)}")

    # 2. Model — num_classes is now auto-detected (130-167 depending on filter)
    model = get_model(num_classes=num_classes, backbone=backbone).to(device)

    baseline = CONFIG.get("baseline_path", "")
    if baseline and os.path.exists(baseline):
        # strict=False: allows loading a 102-class checkpoint even though
        # fc and aux_fc now have different output sizes.
        # fc and aux_fc will be randomly initialized with the correct size.
        # All other layers (backbone, FPN, MSFE, CBAM, GeM, gate) load normally.
        state = torch.load(baseline, map_location=device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        fc_missing = [k for k in missing if 'fc' in k]
        print(f"--> [Baseline] Loaded: {baseline}")
        print(f"    FC/aux_fc keys re-initialized (size mismatch): {fc_missing}")
    else:
        print("--> [Baseline] None — Swin-B loads ImageNet weights via timm.")

    # 3. Class weights
    # Mixed IP102 is severely imbalanced at the species×stage level.
    # Some species have all 4 life stages represented; others only adult.
    # Inverse-frequency weighting ensures rare stage combos contribute
    # proportionally to the loss.
    counts        = Counter(train_loader.dataset.targets)
    weights       = [1.0 / counts.get(i, 1) for i in range(num_classes)]
    class_weights = torch.FloatTensor(weights).to(device)
    class_weights = class_weights / class_weights.sum() * num_classes
    print(f"--> Class weights computed for {num_classes} classes")

    # 4. Hard negative map
    hard_neg_map = None
    hnm = CONFIG.get("hard_neg_map_path", "")
    if hnm and os.path.exists(hnm):
        hard_neg_map = load_hard_negative_map(hnm)
        print(f"--> [Hard Neg Map] Loaded: {hnm}")
    else:
        print("--> [Hard Neg Map] Not set — pure batch-hard mining for run 1.")
        print("    After run 1: run evaluate_repurposed.py to generate the map.")

    # 5. Losses
    criterion_ce      = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=0.1
    )
    criterion_triplet = nn.TripletMarginLoss(margin=0.2, p=2)

    # 6. Optimizer
    optimizer = get_llrd_optimizer(
        model, base_lr=CONFIG["base_lr"],
        decay_rate=0.85, backbone=backbone
    )

    # 7. Freeze adaptive sigmas for first 10 epochs
    model.log_sigma_ce.requires_grad_(False)
    model.log_sigma_aux.requires_grad_(False)

    # 8. Scheduler: warmup 10 epochs then cosine
    warmup_sched = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.05, end_factor=1.0, total_iters=10
    )
    cosine_sched = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["epochs"] - 10, eta_min=1e-7
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[10]
    )

    # 9. Logging
    best_acc  = 0.0
    run_name  = f"Mixed-IP102-{backbone}-v1"
    log_file  = os.path.join(CONFIG["save_dir"], f"log2.1_{run_name}.txt")
    with open(log_file, "a") as f:
        f.write(f"\n--- {run_name} | {num_classes} classes | "
                f"gate_ent={GATE_ENT_COEF} ---\n")

    deep_turn = True

    # 10. Training loop
    for epoch in range(CONFIG["epochs"]):

        if epoch < resume_epoch:
            scheduler.step()
            continue

        if epoch == 10:
            model.log_sigma_ce.requires_grad_(True)
            model.log_sigma_aux.requires_grad_(True)
            print("--> [Epoch 10] Adaptive loss weights unfrozen.")

        # Augmentation schedule
        if epoch < 20:
            cut_p, mix_alpha = 0.3, 0.2
        elif epoch < 65:
            cut_p, mix_alpha = 0.1, 0.1
        else:
            cut_p, mix_alpha = 0.05, 0.1

        model.train()
        start_time   = time.time()
        running_loss = 0.0
        running_tri  = 0.0
        running_gent = 0.0
        deep_count   = 0

        train_loop = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1:3d}/{CONFIG['epochs']}"
        )

        for images, labels in train_loop:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            if deep_turn:
                # DEEP step: clean images, all three losses
                logits, aux_logits, proj_features, gate_entropy = model(images)

                loss_ce  = criterion_ce(logits,     labels)
                loss_aux = criterion_ce(aux_logits, labels)

                anc, pos, neg = mine_triplets(
                    proj_features, labels, hard_neg_map
                )
                loss_triplet = (
                    criterion_triplet(anc, pos, neg)
                    if anc is not None
                    else torch.tensor(0.0, device=device)
                )

                total_loss, log_dict = adaptive_loss(
                    loss_ce, loss_aux, loss_triplet,
                    model.log_sigma_ce, model.log_sigma_aux,
                    triplet_weight=0.1
                )
                total_loss = total_loss - GATE_ENT_COEF * gate_entropy

                running_tri += loss_triplet.item()
                deep_count  += 1

            else:
                # WIDE step: Mixup/CutMix, CE losses only
                r = np.random.rand()
                if r < cut_p:
                    images, la, lb, lam = apply_cutmix(
                        images, labels, alpha=mix_alpha
                    )
                else:
                    images, la, lb, lam = apply_mixup(images, labels, alpha=1.0)

                logits, aux_logits, _, gate_entropy = model(images)

                loss_ce  = (lam * criterion_ce(logits,     la) +
                            (1 - lam) * criterion_ce(logits,     lb))
                loss_aux = (lam * criterion_ce(aux_logits, la) +
                            (1 - lam) * criterion_ce(aux_logits, lb))

                total_loss, log_dict = adaptive_loss(
                    loss_ce, loss_aux,
                    torch.tensor(0.0, device=device),
                    model.log_sigma_ce, model.log_sigma_aux,
                    triplet_weight=0.0
                )
                total_loss = total_loss - GATE_ENT_COEF * gate_entropy

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += total_loss.item()
            running_gent += gate_entropy.item()
            deep_turn     = not deep_turn

            train_loop.set_postfix(
                step="D" if not deep_turn else "W",
                ce  =f"{log_dict['ce']:.3f}",
                aux =f"{log_dict['aux']:.3f}",
                tri =f"{log_dict['tri']:.3f}",
                gEnt=f"{gate_entropy.item():.3f}",
            )

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits, _, _, _ = model(images)
                _, predicted    = logits.max(1)
                val_total      += labels.size(0)
                val_correct    += predicted.eq(labels).sum().item()

        val_acc  = val_correct / val_total
        avg_loss = running_loss / len(train_loader)
        avg_tri  = running_tri  / max(deep_count, 1)
        avg_gent = running_gent / len(train_loader)
        elapsed  = time.time() - start_time

        scheduler.step()

        print(f"Epoch {epoch+1:3d} | Loss: {avg_loss:.4f} | "
              f"Val: {val_acc:.4f} | Best: {best_acc:.4f} | "
              f"Tri: {avg_tri:.4f} | GEnt: {avg_gent:.3f} | "
              f"{elapsed:.0f}s")

        with open(log_file, "a") as f:
            f.write(f"Epoch {epoch+1}: Loss {avg_loss:.4f} | "
                    f"Val {val_acc:.4f} | Tri {avg_tri:.4f} | "
                    f"GEnt {avg_gent:.3f}\n")

        torch.save(
            model.state_dict(),
            os.path.join(CONFIG["save_dir"], f"latest2.1_{run_name}.pth")
        )
        if val_acc > best_acc:
            best_acc  = val_acc
            save_path = os.path.join(
                CONFIG["save_dir"], f"best2.1_{run_name}.pth"
            )
            torch.save(model.state_dict(), save_path)
            print(f"--> [NEW RECORD] {val_acc:.4f} -> {save_path}")

    print(f"\nTraining complete. Best val acc: {best_acc:.4f}")


if __name__ == "__main__":
    train()