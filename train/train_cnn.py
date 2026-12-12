import argparse
import json
import os

import torch

from common import DEVICE, SimpleCNN, fit, load_crop, make_loaders, run_path, set_seed


def main(crop="square", seed=42, size=96, epochs=40):
    set_seed(seed)
    name = f"cnn_{crop}"
    out = run_path(name, seed)
    splits = load_crop(crop)
    tr, va = make_loaders(splits, size, batch=64, seed=seed)
    model = SimpleCNN().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    print(f"{name} seed={seed} size={size} train={len(splits['train']['y'])} "
          f"val={len(splits['val']['y'])}")
    hist = fit(model, tr, va, opt, epochs=epochs, ckpt=os.path.join(out, "best.pt"), patience=7)
    with open(os.path.join(out, "hist.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f)
    meta = {
        "name": name, "arch": "cnn", "crop": crop, "img_size": size, "seed": seed,
        "best_epoch": hist["best_epoch"], "val_loss": hist["best_val_loss"],
        "val_acc": hist["val_acc"][hist["best_epoch"] - 1],
        "val_f1": hist["val_f1"][hist["best_epoch"] - 1],
    }
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"saved: {out}")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop", choices=["square", "aligned"], default="square")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    main(args.crop, args.seed, args.size, args.epochs)
