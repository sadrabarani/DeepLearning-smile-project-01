import argparse
import json
import os

import torch

from common import DEVICE, build_mobilenet, fit, load_crop, make_loaders, run_path, set_seed


def main(crop="aligned", seed=42, size=224, epochs=18):
    set_seed(seed)
    out = run_path("mobilenet", seed)
    splits = load_crop(crop)
    tr, va = make_loaders(splits, size, batch=32, seed=seed)
    model = build_mobilenet(pretrained=True).to(DEVICE)
    print(f"mobilenet crop={crop} seed={seed} size={size} train={len(splits['train']['y'])}")

    for p in model.features.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.classifier.parameters(), lr=3e-4, weight_decay=1e-4)
    h1 = fit(model, tr, va, opt, epochs=4, ckpt=os.path.join(out, "stage1.pt"), patience=3)

    for p in model.features.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": 3e-5},
        {"params": model.classifier.parameters(), "lr": 3e-4},
    ], weight_decay=1e-4)
    h2 = fit(model, tr, va, opt, epochs=epochs, ckpt=os.path.join(out, "best.pt"),
             patience=6, cosine=True, warmup=2)
    hist = {k: h1[k] + h2[k] for k in (
        "train_loss", "train_acc", "train_f1", "val_loss", "val_acc", "val_f1")}
    # best.pt is from stage 2. If stage 1 had a lower loss, keep that checkpoint.
    if h1["best_val_loss"] <= h2["best_val_loss"]:
        model.load_state_dict(torch.load(os.path.join(out, "stage1.pt"), map_location=DEVICE, weights_only=True))
        torch.save(model.state_dict(), os.path.join(out, "best.pt"))
        best_epoch = h1["best_epoch"]
        best_loss = h1["best_val_loss"]
    else:
        best_epoch = len(h1["val_loss"]) + h2["best_epoch"]
        best_loss = h2["best_val_loss"]
    hist["best_epoch"] = best_epoch
    hist["best_val_loss"] = best_loss
    with open(os.path.join(out, "hist.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f)
    meta = {
        "name": "mobilenet", "arch": "mobilenet", "crop": crop, "img_size": size, "seed": seed,
        "best_epoch": best_epoch, "val_loss": best_loss,
        "val_acc": hist["val_acc"][best_epoch - 1],
        "val_f1": hist["val_f1"][best_epoch - 1],
    }
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"saved: {out}")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--crop", choices=["square", "aligned"], default="aligned")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()
    main(args.crop, args.seed, args.size, args.epochs)
