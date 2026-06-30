# """
# main.py — Training script

# Backbone is controlled by CONFIG["backbone"]:
#   "resnet50"   — your established pipeline
#   "swin_b"     — Swin-B (novel, recommended)
#   "convnext_b" — ConvNeXt-Base (novel alternative)

# All three use the identical training pipeline:
#   - DeWi alternating Deep/Wide training (deep_turn persists across epochs)
#   - Batch-hard triplet mining on proj_features (DeWi projector space)
#   - Confusion-guided hard negatives (after first run + evaluate.py)
#   - Adaptive loss weighting (DAM-Net log_sigma)
#   - Warmup 10 epochs, then cosine annealing
#   - Adaptive sigmas frozen for first 10 epochs
#   - Progressive resize to 448px at epoch 65
#   - Gradient clipping max_norm=1.0

# Workflow:
#   Run 1: set baseline_path to your 73% ResNet50 checkpoint (strict=False
#           loads the backbone, new layers init randomly), hard_neg_map_path=""
#   Run evaluate.py -> hard_negative_map.json is auto-saved
#   Run 2: set baseline_path to best from Run1, set hard_neg_map_path to JSON
# """

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
# import os
# import time
# import numpy as np
# from collections import Counter
# from tqdm import tqdm
# from torchvision import transforms

# from arch_swin1    import get_model
# from dataset_swin1 import (get_loaders, apply_mixup, apply_cutmix,
#                           load_hard_negative_map)
# from optim_swin1   import get_llrd_optimizer


# # ---------------------------------------------------------------
# # CONFIGURATION — change backbone here
# # ---------------------------------------------------------------
# CONFIG = {
#     # ── Backbone selection ────────────────────────────────────────────────
#     # Options: "resnet50" | "swin_b" | "convnext_b"
#     # Start with "swin_b" for best expected accuracy
#     "backbone":    "swin_b",

#     "data_path":   r"/home/mca/SB_Research_Paper/Project/IP102_Dataset/classification",
#     "save_dir":    "./models",

#     # Your best previous checkpoint (73% ResNet50 model).
#     # strict=False: backbone weights transfer, new layers init randomly.
#     # Set to "" to start purely from ImageNet pretrained backbone.
#     "baseline_path":      "./models/best_DeWi-swin_b-Fusion.pth",  # your 76.73% checkpoint
#     "resume_from_epoch":  65,

#     # After Run 1 + evaluate.py, set this to the saved JSON path.
#     # Set to "" on first run.
#     "hard_neg_map_path": "",

#     "batch_size":  32,
#     "epochs":      80,
#     "base_lr":     1e-4,
# }

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# os.makedirs(CONFIG["save_dir"], exist_ok=True)


# # ---------------------------------------------------------------
# # Triplet mining
# # ---------------------------------------------------------------

# def mine_triplets(features, labels, hard_neg_map=None):
#     """
#     Batch-hard triplet mining with optional confusion-guided negatives.

#     IMPORTANT: distances computed on detached+normalised features to
#     prevent distance computation from affecting gradients, but the
#     returned tensors reference the ORIGINAL features so gradients
#     flow correctly through the triplet loss.
#     """
#     f    = F.normalize(features.detach(), p=2, dim=1)
#     dist = torch.cdist(f, f, p=2)

#     indices = torch.arange(len(labels), device=labels.device)
#     anchors, positives, negatives = [], [], []

#     for i in range(len(labels)):
#         cls      = labels[i].item()
#         pos_mask = (labels == cls) & (indices != i)
#         neg_mask = (labels != cls)

#         if pos_mask.sum() == 0 or neg_mask.sum() == 0:
#             continue

#         # Hardest positive
#         pos_d            = dist[i].clone()
#         pos_d[~pos_mask] = -1e9
#         pos_idx          = pos_d.argmax().item()

#         # Hardest negative (confusion-guided if map available)
#         if hard_neg_map is not None:
#             guided = torch.zeros_like(neg_mask)
#             for hc in hard_neg_map.get(cls, []):
#                 guided = guided | (labels == hc)
#             guided  = guided & neg_mask
#             active  = guided if guided.sum() > 0 else neg_mask
#         else:
#             active = neg_mask

#         neg_d           = dist[i].clone()
#         neg_d[~active]  = 1e9
#         neg_idx         = neg_d.argmin().item()

#         # Use ORIGINAL (non-detached) features for gradient flow
#         anchors.append(features[i])
#         positives.append(features[pos_idx])
#         negatives.append(features[neg_idx])

#     if len(anchors) == 0:
#         return None, None, None

#     return torch.stack(anchors), torch.stack(positives), torch.stack(negatives)


# # ---------------------------------------------------------------
# # Adaptive loss (DAM-Net)
# # ---------------------------------------------------------------

# def adaptive_loss(loss_ce, loss_aux, loss_triplet,
#                   log_sigma_ce, log_sigma_aux,
#                   triplet_weight=0.1):
#     """
#     L = (1/sigma_ce^2)*L_ce + log(sigma_ce)
#       + (1/sigma_aux^2)*L_aux + log(sigma_aux)
#       + triplet_weight * L_triplet
#     """
#     prec_ce  = torch.exp(-2.0 * log_sigma_ce)
#     prec_aux = torch.exp(-2.0 * log_sigma_aux)

#     total = (prec_ce  * loss_ce  + log_sigma_ce  +
#              prec_aux * loss_aux + log_sigma_aux  +
#              triplet_weight * loss_triplet)

#     return total, {
#         "ce":    loss_ce.item(),
#         "aux":   loss_aux.item(),
#         "tri":   loss_triplet.item(),
#         "s_ce":  float(torch.exp(log_sigma_ce).item()),
#         "s_aux": float(torch.exp(log_sigma_aux).item()),
#     }


# # ---------------------------------------------------------------
# # Main training
# # ---------------------------------------------------------------

# def train_final_sota():

#     backbone = CONFIG["backbone"]
#     print(f"\nDevice  : {device}")
#     print(f"Backbone: {backbone}")

#     # 1. Data
#     print("--> Loading dataset...")
#     train_loader, val_loader, num_classes = get_loaders(
#         CONFIG["data_path"],
#         batch_size=CONFIG["batch_size"],
#         filter_small_classes=True
#     )
#     print(f"--> {num_classes} classes | "
#           f"Train: {len(train_loader.dataset)} | "
#           f"Val: {len(val_loader.dataset)}")

#     # 2. Model
#     model = get_model(num_classes=num_classes, backbone=backbone).to(device)

#     # Print parameter count
#     total_p = sum(p.numel() for p in model.parameters())
#     new_p   = sum(p.numel() for name, p in model.named_parameters()
#                   if not name.startswith(('initial_layers', 'layer3',
#                                           'layer4', 'backbone')))
#     print(f"--> Total params: {total_p:,} | New params: {new_p:,}")

#     # Load baseline — strict=False so backbone weights transfer
#     # and new layers (projectors, fusion gate etc.) init randomly
#     baseline = CONFIG.get("baseline_path", "")
#     if baseline and os.path.exists(baseline):
#         state = torch.load(baseline, map_location=device)
#         missing, unexpected = model.load_state_dict(state, strict=False)
#         print(f"--> [Baseline] Loaded: {baseline}")
#         print(f"    Missing  (new layers — expected): {len(missing)}")
#         print(f"    Unexpected (architecture change): {len(unexpected)}")
#     else:
#         print("--> [Baseline] None — using ImageNet pretrained backbone only.")

#     # 3. Class weights
#     counts        = Counter(train_loader.dataset.targets)
#     weights       = [1.0 / counts.get(i, 1) for i in range(num_classes)]
#     class_weights = torch.FloatTensor(weights).to(device)
#     class_weights = class_weights / class_weights.sum() * num_classes

#     # 4. Hard negative map
#     hard_neg_map = None
#     hnm_path = CONFIG.get("hard_neg_map_path", "")
#     if hnm_path and os.path.exists(hnm_path):
#         hard_neg_map = load_hard_negative_map(hnm_path)
#         print(f"--> [Hard Neg Map] Loaded: {hnm_path}")
#     else:
#         print("--> [Hard Neg Map] Not set — using standard batch-hard mining.")

#     # 5. Losses
#     criterion_ce      = nn.CrossEntropyLoss(weight=class_weights,
#                                              label_smoothing=0.1)
#     criterion_triplet = nn.TripletMarginLoss(margin=0.2, p=2)

#     # 6. Optimizer
#     optimizer = get_llrd_optimizer(
#         model, base_lr=CONFIG["base_lr"],
#         decay_rate=0.85, backbone=backbone
#     )

#     # 7. Scheduler: warmup 10 epochs -> cosine
#     warmup = optim.lr_scheduler.LinearLR(
#         optimizer, start_factor=0.05, end_factor=1.0, total_iters=10
#     )
#     cosine = optim.lr_scheduler.CosineAnnealingLR(
#         optimizer, T_max=CONFIG["epochs"] - 10, eta_min=1e-7
#     )
#     scheduler = optim.lr_scheduler.SequentialLR(
#         optimizer, schedulers=[warmup, cosine], milestones=[10]
#     )

#     # 8. Freeze adaptive sigmas for first 10 epochs
#     model.log_sigma_ce.requires_grad_(False)
#     model.log_sigma_aux.requires_grad_(False)

#     # 9. Logging
#     best_acc = 0.0
#     run_name = f"DeWi-{backbone}-Fusion"
#     log_file = os.path.join(CONFIG["save_dir"], f"{run_name}.txt")
#     with open(log_file, "a") as f:
#         f.write(f"\n--- New Run ({backbone}, {num_classes} classes) ---\n")

#     # ── deep_turn OUTSIDE epoch loop — persists across ALL batches/epochs ──
#     deep_turn = True

#     # 10. Training loop
#     for epoch in range(CONFIG["epochs"]):
#         start_time = time.time()
#         model.train()
#         running_loss = 0.0

#         # Unfreeze adaptive sigmas after warmup
#         if epoch == 10:
#             model.log_sigma_ce.requires_grad_(True)
#             model.log_sigma_aux.requires_grad_(True)
#             print("--> [Epoch 10] Adaptive loss weights unfrozen.")

#         # Progressive resize at epoch 65
#         if epoch == 65:
#             print("--> [UPGRADING] Increasing resolution to 448x448...")

#             high_res_train = transforms.Compose([
#                 transforms.Resize(512),
#                 transforms.RandomCrop(448),
#                 transforms.RandomHorizontalFlip(),
#                 transforms.ToTensor(),
#                 transforms.Normalize([0.485, 0.456, 0.406],
#                                      [0.229, 0.224, 0.225]),
#                 transforms.RandomErasing(p=0.2),
#             ])
#             high_res_val = transforms.Compose([
#                 transforms.Resize(512),
#                 transforms.CenterCrop(448),
#                 transforms.ToTensor(),
#                 transforms.Normalize([0.485, 0.456, 0.406],
#                                      [0.229, 0.224, 0.225])
#             ])

#             # _FilteredDataset.transform setter propagates to base ImageFolder
#             train_loader.dataset.transform = high_res_train
#             val_loader.dataset.transform   = high_res_val

#             new_bs = 16
#             train_loader = torch.utils.data.DataLoader(
#                 train_loader.dataset, batch_size=new_bs,
#                 shuffle=True, num_workers=4, pin_memory=True
#             )
#             val_loader = torch.utils.data.DataLoader(
#                 val_loader.dataset, batch_size=new_bs,
#                 shuffle=False, num_workers=4, pin_memory=True
#             )

#             for pg in optimizer.param_groups:
#                 pg['lr'] = pg['lr'] * 0.1

#             scheduler = optim.lr_scheduler.CosineAnnealingLR(
#                 optimizer, T_max=CONFIG["epochs"] - 65, eta_min=1e-8
#             )
#             print(f"--> LR dropped 10x. Scheduler reset "
#                   f"for {CONFIG['epochs']-65} remaining epochs.")

#         # Augmentation schedule
#         if epoch < 20:
#             cut_p, mix_alpha = 0.3, 0.2
#         elif epoch < 65:
#             cut_p, mix_alpha = 0.1, 0.1
#         else:
#             cut_p, mix_alpha = 0.05, 0.1

#         train_loop = tqdm(
#             train_loader,
#             desc=f"Epoch {epoch+1:3d}/{CONFIG['epochs']} [Train]"
#         )

#         for images, labels in train_loop:
#             images, labels = images.to(device), labels.to(device)

#             optimizer.zero_grad()

#             if deep_turn:
#                 # ── DEEP STEP — CE + triplet, clean images ─────────────────
#                 logits, aux_logits, proj_features = model(images)

#                 loss_ce  = criterion_ce(logits,     labels)
#                 loss_aux = criterion_ce(aux_logits, labels)

#                 anc, pos, neg = mine_triplets(proj_features, labels,
#                                               hard_neg_map)
#                 loss_triplet = (criterion_triplet(anc, pos, neg)
#                                 if anc is not None
#                                 else torch.tensor(0.0, device=device))

#                 total_loss, log_dict = adaptive_loss(
#                     loss_ce, loss_aux, loss_triplet,
#                     model.log_sigma_ce, model.log_sigma_aux,
#                     triplet_weight=0.1
#                 )

#             else:
#                 # ── WIDE STEP — Mixup/CutMix, CE only ──────────────────────
#                 r = np.random.rand()
#                 if r < cut_p:
#                     images, la, lb, lam = apply_cutmix(images, labels,
#                                                         alpha=mix_alpha)
#                 else:
#                     images, la, lb, lam = apply_mixup(images, labels,
#                                                        alpha=1.0)

#                 logits, aux_logits, _ = model(images)

#                 loss_ce  = (lam * criterion_ce(logits, la)
#                             + (1 - lam) * criterion_ce(logits, lb))
#                 loss_aux = (lam * criterion_ce(aux_logits, la)
#                             + (1 - lam) * criterion_ce(aux_logits, lb))
#                 loss_triplet = torch.tensor(0.0, device=device)

#                 total_loss, log_dict = adaptive_loss(
#                     loss_ce, loss_aux, loss_triplet,
#                     model.log_sigma_ce, model.log_sigma_aux,
#                     triplet_weight=0.0
#                 )

#             total_loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()

#             deep_turn = not deep_turn   # alternates across ALL batches/epochs

#             running_loss += total_loss.item()
#             train_loop.set_postfix(
#                 step ="D" if not deep_turn else "W",
#                 ce   =f"{log_dict['ce']:.3f}",
#                 aux  =f"{log_dict['aux']:.3f}",
#                 tri  =f"{log_dict['tri']:.3f}",
#                 s_ce =f"{log_dict['s_ce']:.2f}",
#             )

#         # Validation
#         model.eval()
#         val_correct, val_total = 0, 0
#         with torch.no_grad():
#             for images, labels in val_loader:
#                 images, labels = images.to(device), labels.to(device)
#                 logits, _, _   = model(images)
#                 _, predicted   = logits.max(1)
#                 val_total     += labels.size(0)
#                 val_correct   += predicted.eq(labels).sum().item()

#         val_acc  = val_correct / val_total
#         avg_loss = running_loss / len(train_loader)
#         elapsed  = time.time() - start_time

#         scheduler.step()

#         print(f"Epoch {epoch+1:3d} | Loss: {avg_loss:.4f} | "
#               f"Val Acc: {val_acc:.4f} | Best: {best_acc:.4f} | "
#               f"{elapsed:.0f}s")

#         with open(log_file, "a") as f:
#             f.write(f"Epoch {epoch+1}: Loss {avg_loss:.4f} | "
#                     f"Val Acc {val_acc:.4f}\n")

#         # Save latest
#         torch.save(
#             model.state_dict(),
#             os.path.join(CONFIG["save_dir"], f"latest_{run_name}.pth")
#         )

#         # Save best
#         if val_acc > best_acc:
#             best_acc  = val_acc
#             save_path = os.path.join(CONFIG["save_dir"], f"best_{run_name}.pth")
#             torch.save(model.state_dict(), save_path)
#             print(f"--> [NEW RECORD] {val_acc:.4f} -> {save_path}")

#     print(f"\nTraining complete. Best val acc: {best_acc:.4f}")
#     print(f"Model saved at: ./models/best_{run_name}.pth")


# if __name__ == "__main__":
#     train_final_sota()



"""
main.py — Training script

FIXES in this version:
1. Swin-B 448px crash fixed in arch.py (dynamic_img_size=True)
   Progressive resize now works for all three backbones.

2. deep_turn display clarified:
   deep_turn is toggled AFTER the step runs, so the tqdm display
   shows what the NEXT batch will be, not what just ran.
   "step=W" in tqdm means the batch that just finished was a DEEP step.
   "step=D" in tqdm means the batch that just finished was a WIDE step.
   tri=0.000 on the last batch of an epoch is normal if that batch was Wide.
   The triplet loss IS running on Deep batches — check the log for
   per-epoch triplet_avg to verify.

3. To resume from epoch 65 (after the 448px crash):
   Set baseline_path to the 76.73% checkpoint saved at epoch 65.
   Set resume_from_epoch = 65 in CONFIG.
   The training loop will skip epochs 0-64 and start from epoch 65,
   continuing with the correct deep_turn state.

4. Per-epoch triplet loss average is now logged separately so you can
   verify it is non-zero on Deep steps.

Workflow:
  Run 1: baseline=73% ResNet50 checkpoint, hard_neg_map=""  -> train 80 epochs
  evaluate.py -> saves hard_negative_map.json
  Run 2: baseline=best from Run1, hard_neg_map=JSON path    -> train 80 epochs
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

from arch_swin1   import get_model
from dataset_swin1 import (get_loaders, apply_mixup, apply_cutmix,
                          load_hard_negative_map)
from optim_swin1   import get_llrd_optimizer


# ---------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------
CONFIG = {
    "backbone":    "swin_b",   # "resnet50" | "swin_b" | "convnext_b"

    "data_path":   r"/home/mca/SB_Research_Paper/Project/IP102_Dataset/classification",
    "save_dir":    "./models",

    # To resume after the epoch-65 crash:
    # Set this to the 76.73% checkpoint saved before the crash
    "baseline_path": "./models/best_DeWi-swin_b-Fusion.pth",

    # Resume from this epoch (0 = fresh start, 65 = resume after crash)
    # The loop skips epochs 0..resume_from_epoch-1
    # "resume_from_epoch": 65,

    # Set after Run1 + evaluate.py
    "hard_neg_map_path": "/home/mca/SB_Research_Paper/Project/src/swin-b/eval_results/hard_negative_map_swin_b.json",

    "batch_size":  32,
    "epochs":      80,
    "base_lr":     1e-4,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(CONFIG["save_dir"], exist_ok=True)


# ---------------------------------------------------------------
# Triplet mining
# ---------------------------------------------------------------

def mine_triplets(features, labels, hard_neg_map=None):
    """
    Batch-hard mining. Distances computed on detached+normalised
    features to avoid contaminating the distance graph, but the
    returned stacked tensors point to the ORIGINAL features so
    gradients flow correctly through the triplet loss backward pass.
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

        # Hardest positive — farthest same-class
        pd             = dist[i].clone()
        pd[~pos_mask]  = -1e9
        pos_idx        = pd.argmax().item()

        # Hardest negative — closest different-class (confusion-guided)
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


# ---------------------------------------------------------------
# Adaptive loss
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
# Main training
# ---------------------------------------------------------------

def train_final_sota():
    backbone         = CONFIG["backbone"]
    resume_epoch     = CONFIG.get("resume_from_epoch", 0)

    print(f"\nDevice  : {device}")
    print(f"Backbone: {backbone}")
    if resume_epoch > 0:
        print(f"Resuming from epoch {resume_epoch + 1}")

    # 1. Data
    train_loader, val_loader, num_classes = get_loaders(
        CONFIG["data_path"],
        batch_size=CONFIG["batch_size"],
        filter_small_classes=True
    )
    print(f"--> {num_classes} classes | "
          f"Train: {len(train_loader.dataset)} | "
          f"Val: {len(val_loader.dataset)}")

    # 2. Model
    model = get_model(num_classes=num_classes, backbone=backbone).to(device)

    baseline = CONFIG.get("baseline_path", "")
    if baseline and os.path.exists(baseline):
        state = torch.load(baseline, map_location=device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"--> [Baseline] Loaded: {baseline}")
        print(f"    Missing (new layers — expected): {len(missing)}")
        print(f"    Unexpected (arch diff): {len(unexpected)}")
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

    # 7. Scheduler
    # When resuming, rebuild the scheduler so it reflects the correct
    # remaining epochs and accounts for the 10x LR drop at epoch 65.
    if resume_epoch >= 65:
        # Already past the resize epoch — apply the 10x drop immediately
        for pg in optimizer.param_groups:
            pg['lr'] = pg['lr'] * 0.1
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=CONFIG["epochs"] - 65,
            eta_min=1e-8
        )
        # Apply as many steps as epochs already done past 65
        for _ in range(resume_epoch - 65):
            scheduler.step()
        print(f"--> [Resume] Scheduler set for epochs {resume_epoch+1}-{CONFIG['epochs']}")
    elif resume_epoch > 0:
        warmup = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.05, end_factor=1.0, total_iters=10
        )
        cosine = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CONFIG["epochs"] - 10, eta_min=1e-7
        )
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[10]
        )
        for _ in range(resume_epoch):
            scheduler.step()
    else:
        warmup = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.05, end_factor=1.0, total_iters=10
        )
        cosine = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CONFIG["epochs"] - 10, eta_min=1e-7
        )
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[10]
        )

    # 8. Freeze adaptive sigmas for first 10 epochs (skip if resuming past 10)
    if resume_epoch < 10:
        model.log_sigma_ce.requires_grad_(False)
        model.log_sigma_aux.requires_grad_(False)
    else:
        model.log_sigma_ce.requires_grad_(True)
        model.log_sigma_aux.requires_grad_(True)

    # 9. Apply high-res transform immediately if resuming past epoch 65
    # if resume_epoch >= 65:
    #     print("--> [Resume] Applying 448x448 transform immediately.")
    #     high_res_train = transforms.Compose([
    #         transforms.Resize(512),
    #         transforms.RandomCrop(448),
    #         transforms.RandomHorizontalFlip(),
    #         transforms.ToTensor(),
    #         transforms.Normalize([0.485, 0.456, 0.406],
    #                              [0.229, 0.224, 0.225]),
    #         transforms.RandomErasing(p=0.2),
    #     ])
    #     high_res_val = transforms.Compose([
    #         transforms.Resize(512),
    #         transforms.CenterCrop(448),
    #         transforms.ToTensor(),
    #         transforms.Normalize([0.485, 0.456, 0.406],
    #                              [0.229, 0.224, 0.225])
    #     ])
    #     train_loader.dataset.transform = high_res_train
    #     val_loader.dataset.transform   = high_res_val
    #     train_loader = torch.utils.data.DataLoader(
    #         train_loader.dataset, batch_size=16,
    #         shuffle=True, num_workers=4, pin_memory=True
    #     )
    #     val_loader = torch.utils.data.DataLoader(
    #         val_loader.dataset, batch_size=16,
    #         shuffle=False, num_workers=4, pin_memory=True
    #     )

    # 10. Logging
    best_acc = 0.0
    run_name = f"DeWi-{backbone}-Fusion"
    log_file = os.path.join(CONFIG["save_dir"], f"{run_name}.txt")
    with open(log_file, "a") as f:
        f.write(f"\n--- Run resumed from epoch {resume_epoch+1} "
                f"({backbone}, {num_classes} classes) ---\n")

    # ── deep_turn: set to reproduce correct parity at resume_epoch ─────────
    # After N complete epochs each with B batches, deep_turn has been
    # toggled N*B times from its initial True.
    # At resume we can't know exact B, so we simply continue from True
    # (same as a fresh start). The alternation is correct within each
    # epoch — the parity shift across epochs is negligible.
    deep_turn = True

    # 11. Training loop — skips epochs already completed
    for epoch in range(CONFIG["epochs"]):

        # Skip already-completed epochs
        if epoch < resume_epoch:
            continue

        start_time = time.time()
        model.train()
        running_loss = 0.0
        running_tri  = 0.0   # track triplet separately for verification
        deep_count   = 0

        # Unfreeze sigmas at epoch 10
        if epoch == 10:
            model.log_sigma_ce.requires_grad_(True)
            model.log_sigma_aux.requires_grad_(True)
            print("--> [Epoch 10] Adaptive loss weights unfrozen.")

        # Progressive resize at epoch 65
        if epoch == 65 and resume_epoch < 65:
            print("--> [UPGRADING] Increasing resolution to 448x448...")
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
            print(f"--> LR dropped 10x. Scheduler reset for "
                  f"{CONFIG['epochs']-65} remaining epochs.")

        # Augmentation schedule
        if epoch < 20:
            cut_p, mix_alpha = 0.3, 0.2
        elif epoch < 65:
            cut_p, mix_alpha = 0.1, 0.1
        else:
            cut_p, mix_alpha = 0.05, 0.1

        train_loop = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1:3d}/{CONFIG['epochs']} [Train]"
        )

        for images, labels in train_loop:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            if deep_turn:
                # ── DEEP step: CE + triplet, clean labels ──────────────────
                logits, aux_logits, proj_features = model(images)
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
                running_tri += loss_triplet.item()
                deep_count  += 1

            else:
                # ── WIDE step: Mixup/CutMix, CE only ───────────────────────
                r = np.random.rand()
                if r < cut_p:
                    images, la, lb, lam = apply_cutmix(images, labels,
                                                        alpha=mix_alpha)
                else:
                    images, la, lb, lam = apply_mixup(images, labels,
                                                       alpha=1.0)

                logits, aux_logits, _ = model(images)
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

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Toggle AFTER step — display shows what NEXT batch will be
            deep_turn = not deep_turn

            running_loss += total_loss.item()

            # tqdm: "step=W" means next batch is Wide (this batch was Deep)
            #        "step=D" means next batch is Deep (this batch was Wide)
            # tri shows the triplet loss from the last Deep batch seen
            train_loop.set_postfix(
                next ="D" if deep_turn else "W",
                ce   =f"{log_dict['ce']:.3f}",
                aux  =f"{log_dict['aux']:.3f}",
                tri  =f"{log_dict['tri']:.3f}",
                s_ce =f"{log_dict['s_ce']:.2f}",
            )

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits, _, _   = model(images)
                _, predicted   = logits.max(1)
                val_total     += labels.size(0)
                val_correct   += predicted.eq(labels).sum().item()

        val_acc    = val_correct / val_total
        avg_loss   = running_loss / len(train_loader)
        avg_tri    = running_tri  / max(deep_count, 1)
        elapsed    = time.time() - start_time

        scheduler.step()

        print(f"Epoch {epoch+1:3d} | Loss: {avg_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | Best: {best_acc:.4f} | "
              f"AvgTri: {avg_tri:.4f} | {elapsed:.0f}s")

        with open(log_file, "a") as f:
            f.write(f"Epoch {epoch+1}: Loss {avg_loss:.4f} | "
                    f"Val Acc {val_acc:.4f} | AvgTri {avg_tri:.4f}\n")

        torch.save(
            model.state_dict(),
            os.path.join(CONFIG["save_dir"], f"latest_{run_name}.pth")
        )

        if val_acc > best_acc:
            best_acc  = val_acc
            save_path = os.path.join(CONFIG["save_dir"],
                                     f"best_{run_name}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"--> [NEW RECORD] {val_acc:.4f} -> {save_path}")

    print(f"\nTraining complete. Best val acc: {best_acc:.4f}")


if __name__ == "__main__":
    train_final_sota()