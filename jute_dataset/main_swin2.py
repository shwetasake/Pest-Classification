import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os
import sys
import time
import numpy as np

from collections import Counter
from tqdm import tqdm

from torchvision import transforms
from torchvision.datasets import ImageFolder

from sklearn.model_selection import StratifiedKFold

from torch.utils.data import DataLoader, Subset

# ── point to arch_v3 ──────────────────────────────────────────

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

SWIN_DIR = os.path.abspath(
    os.path.join(CURRENT_DIR, "..")
)

sys.path.insert(0, SWIN_DIR)

from arch_swin2 import get_model
from dataset_swin1 import (
    apply_mixup,
    apply_cutmix,
    load_hard_negative_map
)
from optim_swin1 import get_llrd_optimizer


# ──────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────

CONFIG = {
    "backbone": "swin_b",

    "data_path":
    r"/home/mca/SB_Research_Paper/Project/jute_pest_identification/Jute",

    "save_dir": "./models",

    "baseline_path":
    "/home/mca/SB_Research_Paper/Project/src/swin-b/models/best_2_DeWi-swin_b-Fusion-v3.pth",

    "resume_from_epoch": 0,

    "hard_neg_map_path":
    "/home/mca/SB_Research_Paper/Project/src/swin-b/eval_results/hard_negative_map_2_swin_b.json",

    "k_folds": 3,
    "batch_size": 16,
    "epochs": 80,
    "base_lr": 1e-4,

    "gate_ent_coef": 0.01,
}

GATE_ENT_COEF = CONFIG["gate_ent_coef"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(CONFIG["save_dir"], exist_ok=True)


# ──────────────────────────────────────────────────────────────
# TRIPLET MINING
# ──────────────────────────────────────────────────────────────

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

    return (
        torch.stack(anchors),
        torch.stack(positives),
        torch.stack(negatives)
    )


# ──────────────────────────────────────────────────────────────
# ADAPTIVE LOSS
# ──────────────────────────────────────────────────────────────

def adaptive_loss(
    loss_ce,
    loss_aux,
    loss_triplet,
    log_sigma_ce,
    log_sigma_aux,
    triplet_weight=0.1
):

    prec_ce = torch.exp(-2.0 * log_sigma_ce)

    prec_aux = torch.exp(-2.0 * log_sigma_aux)

    total = (
        prec_ce * loss_ce
        + log_sigma_ce
        + prec_aux * loss_aux
        + log_sigma_aux
        + triplet_weight * loss_triplet
    )

    return total, {
        "ce": loss_ce.item(),
        "aux": loss_aux.item(),
        "tri": loss_triplet.item(),
        "s_ce": float(torch.exp(log_sigma_ce).item()),
        "s_aux": float(torch.exp(log_sigma_aux).item()),
    }


# ──────────────────────────────────────────────────────────────
# TRAINING
# ──────────────────────────────────────────────────────────────

def train_final_sota():

    backbone = CONFIG["backbone"]

    resume_epoch = CONFIG.get("resume_from_epoch", 0)

    print(f"\nDevice  : {device}")
    print(f"Backbone: {backbone}")
    print(f"Gate entropy coef: {GATE_ENT_COEF}")

    # ──────────────────────────────────────────────────────────
    # DATASET
    # ──────────────────────────────────────────────────────────

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    full_dataset_train = ImageFolder(
        root=CONFIG["data_path"],
        transform=train_transform
    )

    full_dataset_val = ImageFolder(
        root=CONFIG["data_path"],
        transform=val_transform
    )

    targets = full_dataset_train.targets

    num_classes = len(full_dataset_train.classes)

    print(f"\nTotal Images: {len(full_dataset_train)}")
    print(f"Total Classes: {num_classes}")

    skf = StratifiedKFold(
        n_splits=CONFIG["k_folds"],
        shuffle=True,
        random_state=42
    )

    fold_results = []

    # ──────────────────────────────────────────────────────────
    # HARD NEGATIVE MAP
    # ──────────────────────────────────────────────────────────

    hard_neg_map = None

    hnm = CONFIG.get("hard_neg_map_path", "")

    if hnm and os.path.exists(hnm):

        hard_neg_map = load_hard_negative_map(hnm)

        print(f"--> [Hard Neg Map] Loaded: {hnm}")

    else:
        print("--> [Hard Neg Map] Not set — standard mining.")

    # ──────────────────────────────────────────────────────────
    # LOGGING
    # ──────────────────────────────────────────────────────────

    run_name = f"DeWi-{backbone}-Fusion-v3"

    log_file = os.path.join(
        CONFIG["save_dir"],
        f"jute1_{run_name}.txt"
    )

    with open(log_file, "a") as f:

        f.write(
            f"\n--- Run start | {backbone} | "
            f"{num_classes} classes | "
            f"gate_ent_coef={GATE_ENT_COEF} ---\n"
        )

    # ──────────────────────────────────────────────────────────
    # K-FOLD LOOP
    # ──────────────────────────────────────────────────────────

    for fold, (train_idx, val_idx) in enumerate(
        skf.split(np.arange(len(full_dataset_train)), targets)
    ):

        print("\n" + "=" * 60)
        print(f"FOLD {fold+1}/{CONFIG['k_folds']}")
        print("=" * 60)

        # datasets

        train_subset = Subset(full_dataset_train, train_idx)

        val_subset = Subset(full_dataset_val, val_idx)

        # loaders

        train_loader = DataLoader(
            train_subset,
            batch_size=CONFIG["batch_size"],
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        val_loader = DataLoader(
            val_subset,
            batch_size=CONFIG["batch_size"],
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        print(f"Train Samples: {len(train_subset)}")
        print(f"Val Samples  : {len(val_subset)}")

        # ──────────────────────────────────────────────────────
        # MODEL
        # ──────────────────────────────────────────────────────

        model = get_model(
            num_classes=num_classes,
            backbone=backbone
        ).to(device)

        baseline = CONFIG.get("baseline_path", "")

        if baseline and os.path.exists(baseline):

            state = torch.load(
                baseline,
                map_location=device
            )

            for key in [
                "fc.weight",
                "fc.bias",
                "aux_fc.weight",
                "aux_fc.bias"
            ]:

                if key in state:
                    del state[key]

            model.load_state_dict(
                state,
                strict=False
            )

            print(f"--> Baseline loaded: {baseline}")

        # ──────────────────────────────────────────────────────
        # CLASS WEIGHTS
        # ──────────────────────────────────────────────────────

        train_targets = [targets[i] for i in train_idx]

        counts = Counter(train_targets)

        weights = [
            1.0 / counts.get(i, 1)
            for i in range(num_classes)
        ]

        class_weights = torch.FloatTensor(
            weights
        ).to(device)

        class_weights = (
            class_weights / class_weights.sum()
        ) * num_classes

        # ──────────────────────────────────────────────────────
        # LOSSES
        # ──────────────────────────────────────────────────────

        criterion_ce = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=0.1
        )

        criterion_triplet = nn.TripletMarginLoss(
            margin=0.2,
            p=2
        )

        # ──────────────────────────────────────────────────────
        # OPTIMIZER
        # ──────────────────────────────────────────────────────

        optimizer = get_llrd_optimizer(
            model,
            base_lr=CONFIG["base_lr"],
            decay_rate=0.85,
            backbone=backbone
        )

        model.log_sigma_ce.requires_grad_(False)
        model.log_sigma_aux.requires_grad_(False)

        # ──────────────────────────────────────────────────────
        # SCHEDULER
        # ──────────────────────────────────────────────────────

        warmup_sched = optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.05,
            end_factor=1.0,
            total_iters=10
        )

        cosine_sched = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=55,
            eta_min=1e-7
        )

        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[10]
        )

        # ──────────────────────────────────────────────────────
        # TRAINING STATE
        # ──────────────────────────────────────────────────────

        best_acc = 0.0

        patience = 10

        patience_counter = 0

        min_delta = 0.001

        deep_turn = True

        # ──────────────────────────────────────────────────────
        # EPOCH LOOP
        # ──────────────────────────────────────────────────────

        for epoch in range(CONFIG["epochs"]):

            if epoch < resume_epoch:
                continue

            # unfreeze adaptive loss

            if epoch == 10:

                model.log_sigma_ce.requires_grad_(True)

                model.log_sigma_aux.requires_grad_(True)

                print("--> Adaptive loss weights unfrozen.")

            # augmentation schedule

            if epoch < 20:
                cut_p, mix_alpha = 0.3, 0.2

            elif epoch < 65:
                cut_p, mix_alpha = 0.1, 0.1

            else:
                cut_p, mix_alpha = 0.05, 0.1

            model.train()

            start_time = time.time()

            running_loss = 0.0
            running_tri = 0.0
            running_g0 = 0.0

            deep_count = 0

            train_loop = tqdm(
                train_loader,
                desc=f"Epoch {epoch+1:3d}/{CONFIG['epochs']} [Train]"
            )

            # ──────────────────────────────────────────────
            # BATCH LOOP
            # ──────────────────────────────────────────────

            for images, labels in train_loop:

                images = images.to(device)

                labels = labels.to(device)

                optimizer.zero_grad()

                # ──────────────────────────────────────────
                # DEEP STEP
                # ──────────────────────────────────────────

                if deep_turn:

                    logits, aux_logits, proj_features, gate_entropy = model(images)

                    loss_ce = criterion_ce(
                        logits,
                        labels
                    )

                    loss_aux = criterion_ce(
                        aux_logits,
                        labels
                    )

                    anc, pos, neg = mine_triplets(
                        proj_features,
                        labels,
                        hard_neg_map
                    )

                    if anc is not None:

                        loss_triplet = criterion_triplet(
                            anc,
                            pos,
                            neg
                        )

                    else:

                        loss_triplet = torch.tensor(
                            0.0,
                            device=device
                        )

                    total_loss, log_dict = adaptive_loss(
                        loss_ce,
                        loss_aux,
                        loss_triplet,
                        model.log_sigma_ce,
                        model.log_sigma_aux,
                        triplet_weight=0.1
                    )

                    total_loss = (
                        total_loss
                        - GATE_ENT_COEF * gate_entropy
                    )

                    running_tri += loss_triplet.item()

                    deep_count += 1

                    with torch.no_grad():
                        running_g0 += gate_entropy.item()

                # ──────────────────────────────────────────
                # WIDE STEP
                # ──────────────────────────────────────────

                else:

                    r = np.random.rand()

                    if r < cut_p:

                        images, la, lb, lam = apply_cutmix(
                            images,
                            labels,
                            alpha=mix_alpha
                        )

                    else:

                        images, la, lb, lam = apply_mixup(
                            images,
                            labels,
                            alpha=1.0
                        )

                    logits, aux_logits, _, gate_entropy = model(images)

                    loss_ce = (
                        lam * criterion_ce(logits, la)
                        + (1 - lam) * criterion_ce(logits, lb)
                    )

                    loss_aux = (
                        lam * criterion_ce(aux_logits, la)
                        + (1 - lam) * criterion_ce(aux_logits, lb)
                    )

                    loss_triplet = torch.tensor(
                        0.0,
                        device=device
                    )

                    total_loss, log_dict = adaptive_loss(
                        loss_ce,
                        loss_aux,
                        loss_triplet,
                        model.log_sigma_ce,
                        model.log_sigma_aux,
                        triplet_weight=0.0
                    )

                    total_loss = (
                        total_loss
                        - GATE_ENT_COEF * gate_entropy
                    )

                total_loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0
                )

                optimizer.step()

                deep_turn = not deep_turn

                running_loss += total_loss.item()

                train_loop.set_postfix(
                    next="D" if deep_turn else "W",
                    ce=f"{log_dict['ce']:.3f}",
                    aux=f"{log_dict['aux']:.3f}",
                    tri=f"{log_dict['tri']:.3f}",
                    gEnt=f"{gate_entropy.item():.3f}",
                )

            # ──────────────────────────────────────────────
            # VALIDATION
            # ──────────────────────────────────────────────

            model.eval()

            val_correct = 0
            val_total = 0

            with torch.no_grad():

                for images, labels in val_loader:

                    images = images.to(device)

                    labels = labels.to(device)

                    logits, _, _, _ = model(images)

                    _, predicted = logits.max(1)

                    val_total += labels.size(0)

                    val_correct += predicted.eq(labels).sum().item()

            val_acc = val_correct / val_total

            avg_loss = running_loss / len(train_loader)

            avg_tri = running_tri / max(deep_count, 1)

            avg_gent = running_g0 / max(deep_count, 1)

            elapsed = time.time() - start_time

            scheduler.step()

            print(
                f"Epoch {epoch+1:3d} | "
                f"Loss: {avg_loss:.4f} | "
                f"Val: {val_acc:.4f} | "
                f"Best: {best_acc:.4f} | "
                f"AvgTri: {avg_tri:.4f} | "
                f"GateEnt: {avg_gent:.3f} | "
                f"{elapsed:.0f}s"
            )

            with open(log_file, "a") as f:

                f.write(
                    f"Epoch {epoch+1}: "
                    f"Loss {avg_loss:.4f} | "
                    f"Val {val_acc:.4f} | "
                    f"Tri {avg_tri:.4f} | "
                    f"GateEnt {avg_gent:.3f}\n"
                )

            # latest checkpoint

            torch.save(
                model.state_dict(),
                os.path.join(
                    CONFIG["save_dir"],
                    f"latest_fold_{fold+1}_{run_name}.pth"
                )
            )

            # best checkpoint

            if val_acc > (best_acc + min_delta):

                best_acc = val_acc

                patience_counter = 0

                save_path = os.path.join(
                    CONFIG["save_dir"],
                    f"fold_{fold+1}_jute1_{run_name}.pth"
                )

                torch.save(
                    model.state_dict(),
                    save_path
                )

                print(
                    f"--> [NEW RECORD] "
                    f"{val_acc:.4f} -> {save_path}"
                )

            else:

                patience_counter += 1

                print(
                    f"--> No improvement for "
                    f"{patience_counter}/{patience} epochs"
                )

            # early stopping

            if patience_counter >= patience:

                print("\n--> EARLY STOPPING TRIGGERED")

                print(
                    f"Best Validation Accuracy: "
                    f"{best_acc:.4f}"
                )

                break

        # ──────────────────────────────────────────────────────
        # FOLD COMPLETE
        # ──────────────────────────────────────────────────────

        fold_results.append(best_acc)

        print(f"\nFOLD {fold+1} BEST ACC: {best_acc:.4f}")

    # ──────────────────────────────────────────────────────────
    # FINAL RESULTS
    # ──────────────────────────────────────────────────────────

    print("\n" + "=" * 60)
    print("K-FOLD CROSS VALIDATION RESULTS")
    print("=" * 60)

    for i, acc in enumerate(fold_results):

        print(f"Fold {i+1}: {acc:.4f}")

    print(f"\nAverage Accuracy: {np.mean(fold_results):.4f}")

    print(f"Std Deviation   : {np.std(fold_results):.4f}")


if __name__ == "__main__":
    train_final_sota()