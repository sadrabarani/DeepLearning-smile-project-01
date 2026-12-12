import json
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from common import (
    DEVICE, SimpleCNN, SmileDataset, best_threshold, binary_f1, build_densenet,
    build_efficientnet, build_mobilenet, build_resnet, metrics_at, prepare_tensor,
)

BUILDERS = {
    "cnn": lambda: SimpleCNN(),
    "mobilenet": lambda: build_mobilenet(pretrained=False),
    "resnet18": lambda: build_resnet(False),
    "densenet121": lambda: build_densenet(False),
    "efficientnet_b0": lambda: build_efficientnet(False),
}


def angle_bin(rad):
    deg = abs(math.degrees(float(rad)))
    if deg < 15:
        return "0-15"
    if deg < 30:
        return "15-30"
    return "30+"


@torch.no_grad()
def predict(model, images, labels, size):
    if len(labels) == 0:
        return np.zeros(0, np.float32)
    loader = DataLoader(SmileDataset(images, labels, size=size), batch_size=64)
    out = []
    model.eval()
    for x, _ in loader:
        logit = model(x.to(DEVICE)).squeeze(1)
        out.append(torch.sigmoid(logit).cpu())
    return torch.cat(out).numpy()


def load_run(run_dir):
    with open(os.path.join(run_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    model = BUILDERS[meta["arch"]]()
    state = torch.load(os.path.join(run_dir, "best.pt"), map_location=DEVICE, weights_only=True)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return meta, model


def score_run(run_dir):
    from common import load_crop
    meta, model = load_run(run_dir)
    data = load_crop(meta["crop"])
    result = {"run": run_dir.replace("\\", "/"), **meta}
    cached = {}
    for split in ("val", "test"):
        part = data[split]
        probs = predict(model, part["X"], part["y"], meta["img_size"])
        cached[split] = (part, probs)
    val_part, val_p = cached["val"]
    chosen, sweep = best_threshold(val_part["y"], val_p)
    te_part, te_p = cached["test"]
    at_locked = metrics_at(te_part["y"], te_p, chosen["threshold"])
    at_half = metrics_at(te_part["y"], te_p, 0.5)
    pred = (te_p >= chosen["threshold"]).astype(int)
    pred_half = (te_p >= 0.5).astype(int)
    correct = int(np.sum(pred == te_part["y"]))
    missed = te_part["n_all"] - len(te_part["y"])
    result.update({
        "val_choice": chosen,
        "val_sweep": sweep,
        "test_locked": at_locked,
        "test_at_0.5": at_half,
        "test_f1_smile": binary_f1(te_part["y"], pred),
        "confusion": confusion_matrix(te_part["y"], pred, labels=[0, 1]).tolist(),
        "detected": int(len(te_part["y"])),
        "test_images": int(te_part["n_all"]),
        "end_to_end": correct / te_part["n_all"] if te_part["n_all"] else 0.0,
        "missed": int(missed),
        "files": te_part["file"],
        "correct_files": [te_part["file"][i] for i in range(len(pred)) if pred[i] == te_part["y"][i]],
        "correct_files_05": [te_part["file"][i] for i in range(len(pred_half)) if pred_half[i] == te_part["y"][i]],
        "yaw_bins": bin_accuracy(te_part["yaw"], te_part["y"], pred),
        "pitch_bins": bin_accuracy(te_part["pitch"], te_part["y"], pred),
    })
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def bin_accuracy(angles, y_true, pred):
    buckets = defaultdict(lambda: [0, 0])
    for angle, y, p in zip(angles, y_true, pred):
        name = angle_bin(angle)
        buckets[name][1] += 1
        buckets[name][0] += int(y == p)
    return {k: {"accuracy": v[0] / v[1], "n": v[1]} for k, v in sorted(buckets.items())}


def save_plots(rows, selected):
    os.makedirs("output", exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [r["name"] + f" s{r['seed']}" for r in rows]
    vals = [r["test_locked"]["accuracy"] for r in rows]
    ax.bar(labels, vals, color="#3b6ea5")
    ax.set_ylim(0, 1)
    ax.set_ylabel("test accuracy")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig("output/comparison_accuracy.png", dpi=150)
    plt.close(fig)

    cm = np.array(selected["confusion"])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    ax.set_xticks([0, 1], ["no smile", "smile"])
    ax.set_yticks([0, 1], ["no smile", "smile"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(f"output/{selected['name']}_confusion.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    bins = selected["yaw_bins"]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(list(bins.keys()), [v["accuracy"] for v in bins.values()], color="#2f7d4a")
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy")
    ax.set_xlabel("|yaw| degrees")
    fig.tight_layout()
    fig.savefig("output/yaw_accuracy.png", dpi=150)
    plt.close(fig)

    hist_path = os.path.join(selected["run"], "hist.json")
    if os.path.exists(hist_path):
        with open(hist_path, encoding="utf-8") as f:
            h = json.load(f)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        a1.plot(h["train_loss"], label="train")
        a1.plot(h["val_loss"], label="val")
        a1.set_title("Loss")
        a1.legend()
        a2.plot(h["train_acc"], label="train")
        a2.plot(h["val_acc"], label="val")
        a2.set_title("Accuracy")
        a2.legend()
        fig.tight_layout()
        fig.savefig(f"output/{selected['name']}_curves.png", dpi=150)
        plt.close(fig)


def public_row(row):
    skip = {"files", "correct_files", "correct_files_05"}
    return {k: v for k, v in row.items() if k not in skip}


def alignment_delta(rows):
    by_name = {r["name"]: r for r in rows if r["seed"] == 42}
    if "cnn_square" not in by_name or "cnn_aligned" not in by_name:
        return None
    left, right = by_name["cnn_square"], by_name["cnn_aligned"]
    both = set(left["files"]) & set(right["files"])
    def acc(row, key):
        ok = set(row[key])
        return sum(f in ok for f in both) / len(both) if both else 0.0
    return {
        "n_intersection": len(both),
        "square_acc_0.5": acc(left, "correct_files_05"),
        "aligned_acc_0.5": acc(right, "correct_files_05"),
        "square_acc_at_locked": acc(left, "correct_files"),
        "aligned_acc_at_locked": acc(right, "correct_files"),
    }


def compare():
    root = os.path.join("models", "runs")
    if not os.path.isdir(root):
        raise SystemExit("No model in models/runs. Run training first.")
    run_dirs = sorted(
        os.path.join(root, name) for name in os.listdir(root)
        if os.path.exists(os.path.join(root, name, "meta.json")))
    rows = [score_run(path) for path in run_dirs]
    seed42 = [r for r in rows if r["seed"] == 42]
    selected = max(seed42, key=lambda r: (r["val_choice"]["accuracy"], r["val_choice"]["f1"]))
    with open("models/selected.json", "w", encoding="utf-8") as f:
        json.dump({
            "run": selected["run"],
            "arch": selected["arch"],
            "name": selected["name"],
            "crop": selected["crop"],
            "img_size": selected["img_size"],
            "threshold": selected["val_choice"]["threshold"],
            "seed": selected["seed"],
        }, f, indent=2)
    groups = defaultdict(list)
    for row in rows:
        groups[row["name"]].append(row["test_locked"]["accuracy"])
    summary = []
    for name, accs in sorted(groups.items()):
        summary.append({
            "name": name,
            "n_seeds": len(accs),
            "test_acc_mean": float(np.mean(accs)),
            "test_acc_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        })
    payload = {
        "selected": selected["run"],
        "alignment": alignment_delta(rows),
        "seeds": summary,
        "runs": [public_row(r) for r in rows],
        "legacy_split_note": "output/baseline_legacy.json uses the old processed.npz split and does not match this table.",
    }
    os.makedirs("output", exist_ok=True)
    with open("output/comparison.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    save_plots(seed42, selected)
    print_report(payload, selected)
    return selected


def print_report(payload, selected):
    print("\nModels (threshold locked on validation)")
    for row in payload["runs"]:
        if row["seed"] != 42:
            continue
        locked = row["test_locked"]
        print(f"{row['name']:16} crop={row['crop']:8} val={row['val_choice']['accuracy']:.3f} "
              f"test={locked['accuracy']:.3f} f1={row['test_f1_smile']:.3f} "
              f"e2e={row['end_to_end']:.3f} thr={locked['threshold']:.2f}")
    delta = payload["alignment"]
    if delta:
        print(f"\nAlignment on {delta['n_intersection']} shared test images, threshold 0.5: "
              f"square {delta['square_acc_0.5']:.3f} | "
              f"aligned {delta['aligned_acc_0.5']:.3f}")
    print("\nSeed repeats")
    for item in payload["seeds"]:
        print(f"{item['name']:16} n={item['n_seeds']} "
              f"mean={item['test_acc_mean']:.3f} std={item['test_acc_std']:.3f}")
    print(f"\nModel selected by validation: {selected['name']} "
          f"threshold {selected['val_choice']['threshold']:.2f}")
    print("Head pose |yaw|:", selected["yaw_bins"])


def legacy(name):
    """Evaluate the old weights on data/processed.npz."""
    import sys
    from sklearn.metrics import classification_report
    if name == "cnn":
        model, ckpt, hist_path = SimpleCNN(), "models/cnn_best.pt", "models/cnn_hist.json"
    else:
        model, ckpt, hist_path = build_mobilenet(pretrained=False), "models/mobilenet_best.pt", "models/mobilenet_hist.json"
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    model.to(DEVICE).eval()
    d = np.load("data/processed.npz")
    probs = predict(model, d["X_te"], d["y_te"], 96)
    y_true = d["y_te"].astype(int)
    y_pred = (probs >= 0.5).astype(int)
    print(classification_report(y_true, y_pred, target_names=["no smile", "smile"], digits=4))
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "legacy":
        legacy(sys.argv[2] if len(sys.argv) > 2 else "cnn")
    elif len(sys.argv) > 1 and sys.argv[1] in ("cnn", "mobilenet"):
        legacy(sys.argv[1])
    else:
        compare()
