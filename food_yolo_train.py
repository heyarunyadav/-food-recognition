"""
============================================================
FOOD-101 → YOLOv8 COMPLETE PIPELINE

This script performs the following steps:

1. Downloads the Food-101 dataset (if not already available)
2. Converts the dataset from classification format to YOLO format
3. Trains a YOLOv8 model
4. Saves the best model for webcam usage

Installation:
pip install ultralytics pillow tqdm pyyaml

Run:
python food_yolo_train.py
============================================================
"""

import os
import sys
import shutil
import tarfile
import urllib.request
import random
import yaml
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# ============================================================
# CONFIGURATION
# ============================================================
SUBSET_CLASSES = [
    "samosa", "gulab_jamun", "biryani", "butter_chicken",
    "chicken_curry", "dosa", "idli", "naan",
    "pizza", "hamburger", "french_fries", "hot_dog",
    "fried_rice", "sushi", "ramen", "ice_cream",
    "chocolate_cake", "waffles", "pancakes", "donuts",
    "tacos", "spring_rolls", "caesar_salad",
    "grilled_salmon", "steak",
]

DATASET_URL  = "http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"
FOOD101_DIR  = "food-101"
YOLO_DIR     = "food_yolo_dataset"
MODEL_OUTPUT = "food_yolo_model"

# YOLOv8 training settings
EPOCHS     = 50
IMG_SIZE   = 640      # YOLO standard
BATCH_SIZE = 16
MODEL_BASE = "yolov8n-cls.pt"   # nano = fast, accurate enough
                                  # yolov8s-cls.pt = small (better acc, slower)
                                  # yolov8m-cls.pt = medium (best acc, needs GPU)

VAL_SPLIT  = 0.2     # 20% validation


# ============================================================
# STEP 1: FOOD-101 DOWNLOAD
# ============================================================
def download_food101():
    archive = "food-101.tar.gz"

    if Path(FOOD101_DIR).exists() and (Path(FOOD101_DIR) / "images").exists():
        print("Food-101 dataset pehle se hai!")
        return

    if not Path(archive).exists():
        print("Food-101 download ho raha hai (~5 GB)...")
        print("Internet speed pe depend karta hai — wait karo.\n")

        def progress(count, block, total):
            done = min(int(50 * count * block / total), 50)
            mb   = min(count * block, total) / 1024 / 1024
            tmb  = total / 1024 / 1024
            sys.stdout.write(f"\r  [{('█'*done):<50}] {mb:.0f}/{tmb:.0f} MB")
            sys.stdout.flush()

        urllib.request.urlretrieve(DATASET_URL, archive, reporthook=progress)
        print("\nDownload complete!")

    print("Extract ho raha hai...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(".")
    print(f"Dataset ready: {FOOD101_DIR}/\n")


# ============================================================
# STEP 2: FOOD-101 → YOLO CLASSIFICATION FORMAT
# ============================================================
def convert_to_yolo_format():
    """
    YOLO classification format:
    food_yolo_dataset/
      train/
        samosa/   (images)
        pizza/
        ...
      val/
        samosa/
        ...

    Note: YOLO classification mein bounding box nahi hota —
    model puri image classify karta hai (same as EfficientNet
    but YOLO ka backbone use hota hai jo faster hai).
    
    Real bounding box ke liye Roboflow dataset chahiye hota.
    """
    images_dir = Path(FOOD101_DIR) / "images"
    meta_dir   = Path(FOOD101_DIR) / "meta"

    if not images_dir.exists():
        print("ERROR: Food-101 images nahi mili. Pehle download karo.")
        sys.exit(1)

    # Verify classes Food-101 
    classes_file = meta_dir / "classes.txt"
    available    = set(classes_file.read_text().strip().splitlines())
    valid_classes = []
    missing = []

    for cls in SUBSET_CLASSES:
        if cls in available:
            valid_classes.append(cls)
        else:
            missing.append(cls)

    if missing:
        print(f"Warning: Ye classes Food-101 mein nahi hain (skip): {missing}")

    print(f"\n{len(valid_classes)} classes convert ho rahi hain...")
    print(f"Classes: {', '.join(valid_classes)}\n")

    # Official train/test split 
    train_txt = meta_dir / "train.txt"
    test_txt  = meta_dir / "test.txt"

    def parse_split(txt_file, cls_list):
        mapping = {}   # class -> [image_paths]
        for line in txt_file.read_text().strip().splitlines():
            cat = line.split("/")[0]
            if cat in cls_list:
                img_path = images_dir / f"{line}.jpg"
                if img_path.exists():
                    mapping.setdefault(cat, []).append(img_path)
        return mapping

    train_map = parse_split(train_txt, set(valid_classes))
    val_map   = parse_split(test_txt,  set(valid_classes))

    # Clear old dataset
    yolo_path = Path(YOLO_DIR)
    if yolo_path.exists():
        shutil.rmtree(yolo_path)

    total_train = total_val = 0

    for cls in tqdm(valid_classes, desc="Classes copy ho rahi hain"):
        for split, mapping in [("train", train_map), ("val", val_map)]:
            out_dir = yolo_path / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            imgs = mapping.get(cls, [])
            for src in imgs:
                shutil.copy2(src, out_dir / src.name)
            if split == "train":
                total_train += len(imgs)
            else:
                total_val += len(imgs)

    print(f"\nDataset ready!")
    print(f"  Train : {total_train} images")
    print(f"  Val   : {total_val} images")
    print(f"  Dir   : {YOLO_DIR}/\n")

    return valid_classes


# ============================================================
# STEP 3: YAML CONFIG FILE 
# ============================================================
def create_yaml(class_names):
    config = {
        "path"   : str(Path(YOLO_DIR).resolve()),
        "train"  : "train",
        "val"    : "val",
        "nc"     : len(class_names),
        "names"  : class_names,
    }
    yaml_path = Path(YOLO_DIR) / "food.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    print(f"Config saved: {yaml_path}")
    return str(yaml_path)


# ============================================================
# STEP 4: YOLOV8 TRAINING
# ============================================================
def train_yolov8(yaml_path, class_names):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics install nahi hai!")
        print("Run karo: pip install ultralytics")
        sys.exit(1)

    print(f"\n{'='*55}")
    print(f"  YOLOv8 Training Start")
    print(f"  Model   : {MODEL_BASE}")
    print(f"  Classes : {len(class_names)}")
    print(f"  Epochs  : {EPOCHS}")
    print(f"  Img size: {IMG_SIZE}")
    print(f"{'='*55}\n")

    model = YOLO(MODEL_BASE)

    results = model.train(
        data    = str(Path(YOLO_DIR).resolve()),
        epochs  = EPOCHS,
        imgsz   = IMG_SIZE,
        batch   = BATCH_SIZE,
        name    = MODEL_OUTPUT,
        patience= 15,           # Early stopping
        save    = True,
        plots   = True,         # Training graphs 
        verbose = True,
        # Augmentation
        hsv_h   = 0.015,
        hsv_s   = 0.7,
        hsv_v   = 0.4,
        degrees = 15,
        translate=0.1,
        scale   = 0.3,
        flipud  = 0.0,
        fliplr  = 0.5,
        mosaic  = 0.5,
    )

    # Best model path
    best_model = Path("runs/classify") / MODEL_OUTPUT / "weights/best.pt"
    if best_model.exists():
        shutil.copy2(best_model, "food_best.pt")
        print(f"\nBest model saved: food_best.pt")
    else:
        # Last model
        last_model = Path("runs/classify") / MODEL_OUTPUT / "weights/last.pt"
        if last_model.exists():
            shutil.copy2(last_model, "food_best.pt")

    return results


# ============================================================
# STEP 5: QUICK TEST
# ============================================================
def test_model(class_names):
    from ultralytics import YOLO
    import numpy as np

    model_path = "food_best.pt"
    if not Path(model_path).exists():
        print("Model nahi mila, test skip kar raha hoon.")
        return

    print("\nModel test ho raha hai...")
    model = YOLO(model_path)

    # Val set se ek random image test karo
    val_dir = Path(YOLO_DIR) / "val"
    test_imgs = list(val_dir.rglob("*.jpg"))[:10]

    if not test_imgs:
        print("Test images nahi mili.")
        return

    correct = 0
    for img_path in test_imgs:
        true_cls = img_path.parent.name
        results  = model(str(img_path), verbose=False)
        pred_idx = results[0].probs.top1
        pred_cls = class_names[pred_idx]
        ok = "OK" if pred_cls == true_cls else "X "
        print(f"  [{ok}] True: {true_cls:<20} Pred: {pred_cls}")
        if pred_cls == true_cls:
            correct += 1

    print(f"\nTest accuracy: {correct}/{len(test_imgs)} = {correct/len(test_imgs)*100:.0f}%")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 55)
    print("   FOOD YOLO TRAINING PIPELINE")
    print("=" * 55)

    # 1. Download
    download_food101()

    # 2. Convert
    class_names = convert_to_yolo_format()

    # 3. YAML
    yaml_path = create_yaml(class_names)

    # 4. Train
    results = train_yolov8(yaml_path, class_names)

    # 5. Test
    test_model(class_names)

    print("\n" + "=" * 55)
    print("  Training complete!")
    print(f"  Model file : food_best.pt")
    print(f"  Graphs     : runs/classify/{MODEL_OUTPUT}/")
    print(f"\n  Now run : python webcam_yolo.py")
    print("=" * 55)
