import os
import random
import shutil
from pathlib import Path

# -------------------------------------------------
# CONFIG
# -------------------------------------------------

SOURCE_DIR = r"/home/mca/SB_Research_Paper/Project/jute_pest_identification/Jute"

OUTPUT_DIR = r"/home/mca/SB_Research_Paper/Project/jute_pest_identification/Jute_split"

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

SEED = 42

random.seed(SEED)

# -------------------------------------------------
# CREATE OUTPUT STRUCTURE
# -------------------------------------------------

splits = ["train", "val", "test"]

for split in splits:
    os.makedirs(os.path.join(OUTPUT_DIR, split), exist_ok=True)

# -------------------------------------------------
# PROCESS EACH CLASS
# -------------------------------------------------

classes = sorted(os.listdir(SOURCE_DIR))

for cls in classes:

    cls_path = os.path.join(SOURCE_DIR, cls)

    if not os.path.isdir(cls_path):
        continue

    images = [
        f for f in os.listdir(cls_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ]

    random.shuffle(images)

    n = len(images)

    train_end = int(n * TRAIN_RATIO)
    val_end   = train_end + int(n * VAL_RATIO)

    train_imgs = images[:train_end]
    val_imgs   = images[train_end:val_end]
    test_imgs  = images[val_end:]

    split_map = {
        "train": train_imgs,
        "val": val_imgs,
        "test": test_imgs
    }

    print(f"{cls}: train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)}")

    for split_name, split_imgs in split_map.items():

        dst_cls_dir = os.path.join(OUTPUT_DIR, split_name, cls)
        os.makedirs(dst_cls_dir, exist_ok=True)

        for img_name in split_imgs:

            src = os.path.join(cls_path, img_name)
            dst = os.path.join(dst_cls_dir, img_name)

            shutil.copy2(src, dst)

print("\nDataset splitting complete.")