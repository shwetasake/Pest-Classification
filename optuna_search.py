"""
optuna_search.py — Hyperparameter search for HiTFuseNet
Uses your exact arch_v3, dataset_swin1, optim_swin1 files unchanged.
Run: python optuna_search.py
After: check best_params.json and use those values in main_v3.py CONFIG
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import os
import json
from collections import Counter
from tqdm import tqdm

import optuna
from optuna.samplers import TPESampler
from optuna.pruners  import MedianPruner

# ── your existing files ───────────────────────────────────────
from arch_swin2    import get_model
from dataset_swin1 import get_loaders, apply_mixup, apply_cutmix, load_hard_negative_map
from optim_swin1   import get_llrd_optimizer

# ── fixed config (not searched) ──────────────────────────────
BASE_CONFIG = {
    "backbone":         "swin_b",
    "data_path":        r"/home/mca/SB_Research_Paper/Project/IP102_Dataset/classification",
    "hard_neg_map_path": "/home/mca/SB_Research_Paper/Project/src/swin-b/eval_results/hard_negative_map_swin_b.json",
    "batch_size":       32,
    "search_epochs":    15,    # short run per trial — enough to rank trials
    "n_trials":         30,    # total Optuna trials
    "save_dir":         "./optuna_results",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(BASE_CONFIG["save_dir"], exist_ok=True)


# ── triplet mining (copied from main_v3.py unchanged) ────────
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
        nd          = dist[i].clone()
        nd[~active] = 1e9
        neg_idx     = nd.argmin().item()
        anchors.append(features[i])
        positives.append(features[pos_idx])
        negatives.append(features[neg_idx])

    if len(anchors) == 0:
        return None, None, None
    return torch.stack(anchors), torch.stack(positives), torch.stack(negatives)


# ── data loaded once, reused across all trials ───────────────
# Loading inside objective() would reload from disk every trial
# which wastes ~30s per trial on IP102
print("Loading data once for all trials...")
train_loader, val_loader, num_classes = get_loaders(
    BASE_CONFIG["data_path"],
    batch_size=BASE_CONFIG["batch_size"],
    filter_small_classes=True
)
print(f"--> {num_classes} classes | Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)}")

counts        = Counter(train_loader.dataset.targets)
weights       = [1.0 / counts.get(i, 1) for i in range(num_classes)]
class_weights = torch.FloatTensor(weights).to(device)
class_weights = class_weights / class_weights.sum() * num_classes

hard_neg_map = None
hnm = BASE_CONFIG["hard_neg_map_path"]
if hnm and os.path.exists(hnm):
    hard_neg_map = load_hard_negative_map(hnm)
    print(f"--> Hard neg map loaded: {hnm}")


# ── objective function ────────────────────────────────────────
def objective(trial):
    # ── sample hyperparameters ────────────────────────────────
    base_lr        = trial.suggest_categorical("base_lr",        [5e-5, 1e-4, 2e-4])
    gate_ent_coef  = trial.suggest_categorical("gate_ent_coef",  [0.005, 0.01, 0.05])
    triplet_margin = trial.suggest_categorical("triplet_margin", [0.1, 0.2, 0.5])
    dropout_p      = trial.suggest_categorical("dropout",        [0.2, 0.3, 0.4])
    weight_decay   = trial.suggest_categorical("weight_decay",   [1e-3, 5e-3, 1e-2])
    label_smooth   = trial.suggest_categorical("label_smooth",   [0.05, 0.1, 0.15])

    print(f"\nTrial {trial.number}: lr={base_lr}, gent={gate_ent_coef}, "
          f"margin={triplet_margin}, drop={dropout_p}, "
          f"wd={weight_decay}, ls={label_smooth}")

    # ── build model ───────────────────────────────────────────
    model = get_model(num_classes=num_classes,
                      backbone=BASE_CONFIG["backbone"]).to(device)

    # override dropout with sampled value
    # _make_head sets model.dropout = nn.Dropout(0.3)
    # we override it here directly
    model.dropout = nn.Dropout(dropout_p)

    # ── losses ────────────────────────────────────────────────
    criterion_ce      = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=label_smooth
    )
    criterion_triplet = nn.TripletMarginLoss(margin=triplet_margin, p=2)

    # ── optimizer — use your existing get_llrd_optimizer ─────
    # pass weight_decay as kwarg; your optim_swin1 hardcodes 5e-3
    # so we patch the optimizer after creation
    optimizer = get_llrd_optimizer(
        model, base_lr=base_lr,
        decay_rate=0.85, backbone=BASE_CONFIG["backbone"]
    )
    # patch weight_decay for all groups
    for pg in optimizer.param_groups:
        if pg.get('name') != 'log_sigma':   # log_sigma keeps 0.0
            pg['weight_decay'] = weight_decay

    # ── scheduler: short warmup + cosine ─────────────────────
    epochs = BASE_CONFIG["search_epochs"]
    warmup = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.05, end_factor=1.0, total_iters=3
    )
    cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - 3, eta_min=1e-7
    )
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[3]
    )

    # keep sigmas frozen for short search (no time to unfreeze meaningfully)
    model.log_sigma_ce.requires_grad_(False)
    model.log_sigma_aux.requires_grad_(False)

    best_val_acc = 0.0
    deep_turn    = True

    for epoch in range(epochs):
        # augmentation schedule (compressed for 15 epochs)
        cut_p     = 0.3 if epoch < 7 else 0.1
        mix_alpha = 0.2 if epoch < 7 else 0.1

        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            if deep_turn:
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

                # simplified fixed-weight loss for search
                # (no adaptive sigma — too short to stabilize)
                total_loss = (loss_ce
                              + 0.5 * loss_aux
                              + 0.1 * loss_triplet
                              - gate_ent_coef * gate_entropy)

            else:
                r = np.random.rand()
                if r < cut_p:
                    images, la, lb, lam = apply_cutmix(
                        images, labels, alpha=mix_alpha
                    )
                else:
                    images, la, lb, lam = apply_mixup(
                        images, labels, alpha=1.0
                    )

                logits, aux_logits, _, gate_entropy = model(images)

                loss_ce  = (lam * criterion_ce(logits,     la)
                            + (1 - lam) * criterion_ce(logits,     lb))
                loss_aux = (lam * criterion_ce(aux_logits, la)
                            + (1 - lam) * criterion_ce(aux_logits, lb))

                total_loss = (loss_ce
                              + 0.5 * loss_aux
                              - gate_ent_coef * gate_entropy)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            deep_turn = not deep_turn

        # ── validation ────────────────────────────────────────
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits, _, _, _ = model(images)
                correct += logits.argmax(1).eq(labels).sum().item()
                total   += labels.size(0)

        val_acc  = correct / total
        best_val_acc = max(best_val_acc, val_acc)

        print(f"  Trial {trial.number} | Epoch {epoch+1}/{epochs} "
              f"| Val: {val_acc:.4f} | Best: {best_val_acc:.4f}")

        # report to Optuna for pruning
        trial.report(val_acc, epoch)
        if trial.should_prune():
            print(f"  --> Pruned at epoch {epoch+1}")
            raise optuna.exceptions.TrialPruned()

        scheduler.step()

    # free GPU memory before next trial
    del model
    torch.cuda.empty_cache()

    return best_val_acc


# ── run study ─────────────────────────────────────────────────
if __name__ == "__main__":
    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(
            n_startup_trials=5,  # run 5 full trials before pruning
            n_warmup_steps=5,    # don't prune before epoch 5
            interval_steps=1,
        ),
        storage=f"sqlite:///{BASE_CONFIG['save_dir']}/hitfusenet_search.db",
        study_name="hitfusenet_v3",
        load_if_exists=True,     # resume safely if interrupted
    )

    study.optimize(
        objective,
        n_trials=BASE_CONFIG["n_trials"],
        timeout=None,
        gc_after_trial=True,     # garbage collect after each trial
    )

    # ── results ───────────────────────────────────────────────
    print("\n" + "="*55)
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best val accuracy: {study.best_trial.value:.4f}")
    print(f"Best params:")
    for k, v in study.best_trial.params.items():
        print(f"  {k}: {v}")

    # save best params to JSON for easy copy-paste into main_v3.py
    best_params_path = os.path.join(
        BASE_CONFIG["save_dir"], "best_params.json"
    )
    with open(best_params_path, "w") as f:
        json.dump({
            "best_val_accuracy": study.best_trial.value,
            "params": study.best_trial.params,
            "trial_number": study.best_trial.number,
        }, f, indent=2)
    print(f"\nBest params saved to: {best_params_path}")

    # print top 5 trials
    print("\nTop 5 trials:")
    sorted_trials = sorted(
        [t for t in study.trials
         if t.state == optuna.trial.TrialState.COMPLETE],
        key=lambda t: t.value,
        reverse=True
    )[:5]
    for t in sorted_trials:
        print(f"  Trial {t.number:>3} | Val: {t.value:.4f} | {t.params}")

    print("\n" + "="*55)
    print("Next step: copy best params into main_v3.py CONFIG and run")
    print("full 80-epoch training.")