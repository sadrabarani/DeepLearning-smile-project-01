import argparse
import json
import os

import torch

from common import (
    DEVICE, build_densenet, build_efficientnet, build_resnet, fit, load_crop, make_loaders,
    run_path, set_seed,
)


def freeze_to_head(model, head_prefix):
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(head_prefix)


def unfreeze_prefixes(model, prefixes):
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(prefixes)


def params_with(model, prefix):
    return [p for n, p in model.named_parameters() if n.startswith(prefix) and p.requires_grad]


def main(arch="resnet18", crop="aligned", seed=42, size=224, epochs=16):
    set_seed(seed)
    if arch == "resnet18":
        model = build_resnet(pretrained=True)
        head, backbone = "fc", "layer4"
        batch = 32
    elif arch == "densenet121":
        model = build_densenet(pretrained=True)
        head, backbone = "classifier", ("features.denseblock4", "features.norm5")
        batch = 16
    elif arch == "efficientnet_b0":
        model = build_efficientnet(pretrained=True)
        head, backbone = "classifier", ("features.7", "features.8")
        batch = 16
    else:
        raise ValueError(arch)
    out = run_path(arch, seed)
    splits = load_crop(crop)
    tr, va = make_loaders(splits, size, batch, seed)
    model = model.to(DEVICE)
    print(f"{arch} crop={crop} seed={seed} size={size} train={len(splits['train']['y'])}")

    freeze_to_head(model, head)
    opt = torch.optim.AdamW(params_with(model, head), lr=1e-3, weight_decay=1e-4)
    h1 = fit(model, tr, va, opt, epochs=3, ckpt=os.path.join(out, "stage1.pt"), patience=2)

    if arch == "resnet18":
        unfreeze_prefixes(model, (head, backbone))
        groups = [
            {"params": params_with(model, backbone), "lr": 1e-4},
            {"params": params_with(model, head), "lr": 3e-4},
        ]
    else:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith((head,) + backbone)
        groups = [
            {"params": [p for n, p in model.named_parameters()
                        if p.requires_grad and not n.startswith(head)], "lr": 1e-4},
            {"params": params_with(model, head), "lr": 3e-4},
        ]
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    h2 = fit(model, tr, va, opt, epochs=epochs, ckpt=os.path.join(out, "best.pt"),
             patience=5, cosine=True, warmup=2)
    hist = {k: h1[k] + h2[k] for k in (
        "train_loss", "train_acc", "train_f1", "val_loss", "val_acc", "val_f1")}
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
        "name": arch, "arch": arch, "crop": crop, "img_size": size, "seed": seed,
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
    parser.add_argument("--arch", choices=["resnet18", "densenet121", "efficientnet_b0"],
                        default="resnet18")
    parser.add_argument("--crop", choices=["square", "aligned"], default="aligned")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=16)
    args = parser.parse_args()
    main(args.arch, args.crop, args.seed, args.size, args.epochs)
