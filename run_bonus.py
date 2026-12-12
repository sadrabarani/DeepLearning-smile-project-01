"""Bonus section: manifest, alignment, MobileNet, ResNet18, DenseNet121, and EfficientNet-B0.

Weights come from ImageNet in torchvision, not from earlier training on GENKI.
YuNet is used only for eye landmarks.
"""
import json
import os

import prepare_data
from train import train_mobilenet, train_cnn, train_finetune
from evaluate import compare


def ready(name, seed):
    return os.path.exists(os.path.join("models", "runs", f"{name}_s{seed}", "meta.json"))


def train_one(arch, crop, seed, size):
    name = f"cnn_{crop}" if arch == "cnn" else arch
    if ready(name, seed):
        print(f"skipped, already exists: {name} seed {seed}")
        return
    if arch == "cnn":
        train_cnn.main(crop=crop, seed=seed, size=size)
    elif arch == "mobilenet":
        train_mobilenet.main(crop=crop, seed=seed, size=size)
    else:
        train_finetune.main(arch=arch, crop=crop, seed=seed, size=size)


def main(extra_seeds=True):
    prepare_data.main(force=False)
    train_one("cnn", "square", 42, 96)
    train_one("cnn", "aligned", 42, 96)
    square = json.load(open("models/runs/cnn_square_s42/meta.json", encoding="utf-8"))
    aligned = json.load(open("models/runs/cnn_aligned_s42/meta.json", encoding="utf-8"))
    crop = "aligned" if aligned["val_acc"] >= square["val_acc"] else "square"
    print(f"transfer-model crop from validation: {crop} "
          f"(square {square['val_acc']:.3f}, aligned {aligned['val_acc']:.3f})")
    for arch in ("mobilenet", "resnet18", "densenet121", "efficientnet_b0"):
        train_one(arch, crop, 42, 224)
    selected = compare()
    if extra_seeds:
        for seed in (17, 73):
            train_one(selected["arch"], selected["crop"], seed, selected["img_size"])
        compare()


if __name__ == "__main__":
    main()
