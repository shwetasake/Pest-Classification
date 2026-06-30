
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

# ── point to arch_v3 ──────────────────────────────────────────
from arch_swin2  import get_model   # <-- only change from main.py
from dataset_swin1  import (get_loaders, apply_mixup, apply_cutmix,
                           load_hard_negative_map)
from optim_swin1   import get_llrd_optimizer


# ──────────────────────────────────────────────────────────────
# CONFIGURATION  (same as Run 2, update paths as needed)
# ──────────────────────────────────────────────────────────────
CONFIG = {
    "backbone":    "swin_l;",

    "data_path":   r"/home/mca/SB_Research_Paper/Project/IP102_Dataset/classification",
    "save_dir":    "./models",

    # Load the Run 2 best checkpoint (76.73%)
    # strict=False so the new MSFEProjector weights init from scratch
    "baseline_path": "/home/mca/SB_Research_Paper/Project/src/swin-b/models/best_DeWi-swin_b-Fusion.pth",

    # Resume: set to 0 for a fresh Run 3
    "resume_from_epoch": 0,

    # Set to the JSON from evaluate.py Run 2
    "hard_neg_map_path": "./eval_results/hard_negative_map_swin_b.json",

    "batch_size":  32,
    "epochs":      80,
    "base_lr":     1e-4,

    # ── new in v3 ──────────────────────────────────────────────
    # Gate entropy coefficient.
    # We ADD entropy to total_loss with a NEGATIVE sign, i.e.
    #   total_loss -= GATE_ENT_COEF * gate_entropy
    # so maximising entropy = reducing total_loss (gradient ascent on H).
    # Start at 0.01; if gate_w0 > 0.9 after 5 epochs, raise to 0.05.
    "gate_ent_coef": 0.01,
}

GATE_ENT_COEF = CONFIG["gate_ent_coef"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(CONFIG["save_dir"], exist_ok=True)


# ──────────────────────────────────────────────────────────────
# Triplet mining  (unchanged from Run 2)
# ──────────────────────────────────────────────────────────────

def mine_triplets(features, labels, hard_neg_map=None):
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

        nd            = dist[i].clone()
        nd[~active]   = 1e9
        neg_idx       = nd.argmin().item()

        anchors.append(features[i])
        positives.append(features[pos_idx])
        negatives.append(features[neg_idx])

    if len(anchors) == 0:
        return None, None, None
    return torch.stack(anchors), torch.stack(positives), torch.stack(negatives)


# ──────────────────────────────────────────────────────────────
# Adaptive loss  (unchanged)
# ──────────────────────────────────────────────────────────────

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


# ──────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────

def train_final_sota():
    backbone     = CONFIG["backbone"]
    resume_epoch = CONFIG.get("resume_from_epoch", 0)

    print(f"\nDevice  : {device}")
    print(f"Backbone: {backbone}")
    print(f"Gate entropy coef: {GATE_ENT_COEF}")

    # 1. Data
    train_loader, val_loader, num_classes = get_loaders(
        CONFIG["data_path"],
        batch_size=CONFIG["batch_size"],
        filter_small_classes=True
    )
    print(f"--> {num_classes} classes | "
          f"Train: {len(train_loader.dataset)} | "
          f"Val: {len(val_loader.dataset)}")

    # 2. Model  (arch_v3)
    model = get_model(num_classes=num_classes, backbone=backbone).to(device)

    baseline = CONFIG.get("baseline_path", "")
    if baseline and os.path.exists(baseline):
        state = torch.load(baseline, map_location=device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"--> [Baseline] Loaded: {baseline}")
        # MSFEProjector is new — expect those keys in missing
        msfe_missing = [k for k in missing if "low_level_projector" in k]
        other_missing = [k for k in missing if "low_level_projector" not in k]
        print(f"    MSFEProjector keys (new, expected): {len(msfe_missing)}")
        if other_missing:
            print(f"    Other missing keys (investigate): {other_missing}")
    else:
        print("--> [Baseline] None — ImageNet pretrained backbone only.")

    # 3. Class weights
    counts        = Counter(train_loader.dataset.targets)
    weights       = [1.0 / counts.get(i, 1) for i in range(num_classes)]
    class_weights = torch.FloatTensor(weights).to(device)
    class_weights = class_weights / class_weights.sum() * num_classes

    # 4. Hard negative map
    hard_neg_map = None
    hnm = CONFIG.get("hard_neg_map_path", "")
    if hnm and os.path.exists(hnm):
        hard_neg_map = load_hard_negative_map(hnm)
        print(f"--> [Hard Neg Map] Loaded: {hnm}")
    else:
        print("--> [Hard Neg Map] Not set — standard batch-hard mining.")

    # 5. Losses
    criterion_ce      = nn.CrossEntropyLoss(weight=class_weights,
                                             label_smoothing=0.1)
    criterion_triplet = nn.TripletMarginLoss(margin=0.2, p=2)

    # 6. Optimizer
    optimizer = get_llrd_optimizer(
        model, base_lr=CONFIG["base_lr"],
        decay_rate=0.85, backbone=backbone
    )

    # 7. Freeze adaptive sigmas for first 10 epochs
    model.log_sigma_ce.requires_grad_(False)
    model.log_sigma_aux.requires_grad_(False)

    # 8. Scheduler: warmup 0-9, cosine 10-64, reset at 65
    warmup_sched = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.05, end_factor=1.0, total_iters=10
    )
    cosine_sched = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=55, eta_min=1e-7
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[10]
    )

    # 9. Logging
    best_acc  = 0.0
    run_name  = f"DeWi-{backbone}-Fusion-v3"
    log_file  = os.path.join(CONFIG["save_dir"], f"2_{run_name}.txt")
    with open(log_file, "a") as f:
        f.write(f"\n--- Run 3 (arch_v3) start | {backbone} | "
                f"{num_classes} classes | gate_ent_coef={GATE_ENT_COEF} ---\n")

    deep_turn = True

    # 10. Training loop
    for epoch in range(CONFIG["epochs"]):

        if epoch < resume_epoch:
            continue

        # Unfreeze adaptive sigmas at epoch 10
        if epoch == 10:
            model.log_sigma_ce.requires_grad_(True)
            model.log_sigma_aux.requires_grad_(True)
            print("--> [Epoch 10] Adaptive loss weights unfrozen.")

        # Progressive resize at epoch 65
        if epoch == 65 and resume_epoch < 65 and backbone != "swin_b":
            print("--> [UPGRADING] Increasing resolution to 448×448...")
            high_res_train = transforms.Compose([
                transforms.Resize(512),
                transforms.RandomCrop(448),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.2),
            ])
            high_res_val = transforms.Compose([
                transforms.Resize(512),
                transforms.CenterCrop(448),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])
            ])
            train_loader.dataset.transform = high_res_train
            val_loader.dataset.transform   = high_res_val
            train_loader = torch.utils.data.DataLoader(
                train_loader.dataset, batch_size=16,
                shuffle=True, num_workers=4, pin_memory=True
            )
            val_loader = torch.utils.data.DataLoader(
                val_loader.dataset, batch_size=16,
                shuffle=False, num_workers=4, pin_memory=True
            )
            for pg in optimizer.param_groups:
                pg['lr'] = pg['lr'] * 0.1
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=CONFIG["epochs"] - 65, eta_min=1e-8
            )
            print("--> LR dropped 10x. Scheduler reset.")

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
        running_g0   = 0.0   # track mean gate weight for high branch
        deep_count   = 0

        train_loop = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1:3d}/{CONFIG['epochs']} [Train]"
        )

        for images, labels in train_loop:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            if deep_turn:
                # ── DEEP step: CE + aux + triplet + gate entropy ────────
                logits, aux_logits, proj_features, gate_entropy = model(images)
                loss_ce  = criterion_ce(logits,     labels)
                loss_aux = criterion_ce(aux_logits, labels)

                anc, pos, neg = mine_triplets(proj_features, labels,
                                              hard_neg_map)
                loss_triplet = (criterion_triplet(anc, pos, neg)
                                if anc is not None
                                else torch.tensor(0.0, device=device))

                total_loss, log_dict = adaptive_loss(
                    loss_ce, loss_aux, loss_triplet,
                    model.log_sigma_ce, model.log_sigma_aux,
                    triplet_weight=0.1
                )

                # Subtract entropy bonus: encourages balanced gate
                total_loss = total_loss - GATE_ENT_COEF * gate_entropy

                running_tri += loss_triplet.item()
                deep_count  += 1

                # Track gate balance (weight on high-branch)
                with torch.no_grad():
                    # Re-compute gate for logging — already computed inside
                    # _forward_head, but we don't expose it separately.
                    # We approximate: just log gate_entropy as proxy.
                    running_g0 += gate_entropy.item()

            else:
                # ── WIDE step: Mixup/CutMix, CE only ───────────────────
                r = np.random.rand()
                if r < cut_p:
                    images, la, lb, lam = apply_cutmix(images, labels,
                                                        alpha=mix_alpha)
                else:
                    images, la, lb, lam = apply_mixup(images, labels,
                                                       alpha=1.0)

                logits, aux_logits, _, gate_entropy = model(images)
                loss_ce  = (lam * criterion_ce(logits, la)
                            + (1-lam) * criterion_ce(logits, lb))
                loss_aux = (lam * criterion_ce(aux_logits, la)
                            + (1-lam) * criterion_ce(aux_logits, lb))
                loss_triplet = torch.tensor(0.0, device=device)

                total_loss, log_dict = adaptive_loss(
                    loss_ce, loss_aux, loss_triplet,
                    model.log_sigma_ce, model.log_sigma_aux,
                    triplet_weight=0.0
                )
                # Apply entropy bonus on wide steps too
                total_loss = total_loss - GATE_ENT_COEF * gate_entropy

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            deep_turn     = not deep_turn
            running_loss += total_loss.item()

            train_loop.set_postfix(
                next ="D" if deep_turn else "W",
                ce   =f"{log_dict['ce']:.3f}",
                aux  =f"{log_dict['aux']:.3f}",
                tri  =f"{log_dict['tri']:.3f}",
                gEnt =f"{gate_entropy.item():.3f}",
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
        avg_gent = running_g0   / max(deep_count, 1)
        elapsed  = time.time() - start_time

        scheduler.step()

        print(f"Epoch {epoch+1:3d} | Loss: {avg_loss:.4f} | "
              f"Val: {val_acc:.4f} | Best: {best_acc:.4f} | "
              f"AvgTri: {avg_tri:.4f} | GateEnt: {avg_gent:.3f} | "
              f"{elapsed:.0f}s")

        with open(log_file, "a") as f:
            f.write(f"Epoch {epoch+1}: Loss {avg_loss:.4f} | "
                    f"Val {val_acc:.4f} | Tri {avg_tri:.4f} | "
                    f"GateEnt {avg_gent:.3f}\n")

        torch.save(
            model.state_dict(),
            os.path.join(CONFIG["save_dir"], f"latest_2_{run_name}.pth")
        )

        if val_acc > best_acc:
            best_acc  = val_acc
            save_path = os.path.join(CONFIG["save_dir"],
                                     f"best_2_{run_name}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"--> [NEW RECORD] {val_acc:.4f} -> {save_path}")

    print(f"\nTraining complete. Best val acc: {best_acc:.4f}")


if __name__ == "__main__":
    train_final_sota()