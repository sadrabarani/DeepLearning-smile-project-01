import csv
import os

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from common import (
    CROP_SIZE, MANIFEST, align_eyes, crop_square, detect_face, detect_yunet,
    load_face_detector, load_yunet,
)

DATA = "data/GENKI-4K"


def read_labels():
    rows = []
    with open(os.path.join(DATA, "labels.txt"), encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if not line.strip():
                continue
            smile, yaw, pitch, roll = line.split()[:4]
            rows.append({
                "file": f"file{i:04d}.jpg",
                "smile": int(float(smile)),
                "yaw": float(yaw),
                "pitch": float(pitch),
                "roll": float(roll),
            })
    if len(rows) != 4000:
        raise RuntimeError(f"expected 4000 labels, got {len(rows)}")
    return rows


def assign_splits(rows, seed=42):
    """Split on original image ids, before cropping, so the two crop types stay comparable."""
    y = np.array([r["smile"] for r in rows])
    idx = np.arange(len(rows))
    tr, tmp = train_test_split(idx, test_size=0.3, stratify=y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.5, stratify=y[tmp], random_state=seed)
    split_of = {}
    for i in tr:
        split_of[int(i)] = "train"
    for i in va:
        split_of[int(i)] = "val"
    for i in te:
        split_of[int(i)] = "test"
    for i, row in enumerate(rows):
        row["split"] = split_of[i]
    return rows


def save_preview(pairs):
    tiles = []
    for square, aligned in pairs[:4]:
        tiles.append(np.hstack([square, aligned]))
    if not tiles:
        return
    os.makedirs("output", exist_ok=True)
    cv2.imwrite("output/alignment_preview.jpg", np.vstack(tiles))


def main(force=False):
    if os.path.exists(MANIFEST) and not force:
        print(f"{MANIFEST} already exists. Rebuild with: python prepare_data.py --force")
        return
    rows = assign_splits(read_labels())
    ssd = load_face_detector()
    yunet = load_yunet()
    os.makedirs("data/square", exist_ok=True)
    os.makedirs("data/aligned", exist_ok=True)
    square_fail, align_fail, preview = [], [], []
    for n, row in enumerate(rows, start=1):
        img = cv2.imread(os.path.join(DATA, "files", row["file"]))
        square = aligned = None
        if img is not None:
            box = detect_face(ssd, img)
            if box is not None:
                square = crop_square(img, box, size=CROP_SIZE)
            face = detect_yunet(yunet, img)
            if face is not None:
                aligned = align_eyes(img, face, size=CROP_SIZE)
        row["square_ok"] = "1" if square is not None else "0"
        row["aligned_ok"] = "1" if aligned is not None else "0"
        if square is None:
            square_fail.append(row["file"])
        else:
            cv2.imwrite(os.path.join("data/square", row["file"]), square)
        if aligned is None:
            align_fail.append(row["file"])
        else:
            cv2.imwrite(os.path.join("data/aligned", row["file"]), aligned)
        if square is not None and aligned is not None and len(preview) < 4:
            preview.append((square, aligned))
        if n % 400 == 0:
            print(f"{n}/4000")
    fields = ["file", "smile", "yaw", "pitch", "roll", "split", "square_ok", "aligned_ok"]
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with open("data/failed.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(square_fail))
    save_preview(preview)
    for name, key in (("square", "square_ok"), ("aligned", "aligned_ok")):
        ok = sum(r[key] == "1" for r in rows)
        print(f"{name}: {ok}/4000")
    print(f"missing square crop: {len(square_fail)} | missing alignment: {len(align_fail)}")
    for split in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == split]
        print(f"{split}={len(part)}")


if __name__ == "__main__":
    import sys
    main(force="--force" in sys.argv)
