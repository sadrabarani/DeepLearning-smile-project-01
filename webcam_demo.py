import json
import os
import sys
import time

import cv2
import torch

from common import (
    DEVICE, align_eyes, crop_square, detect_face, detect_yunet, load_face_detector,
    load_yunet, prepare_tensor,
)
from evaluate import BUILDERS


src = sys.argv[1] if len(sys.argv) > 1 else "0"
src = int(src) if str(src).isdigit() else src
out_path = sys.argv[2] if len(sys.argv) > 2 else "output/annotated.mp4"
DETECT_EVERY = 3

with open("models/selected.json", encoding="utf-8") as f:
    selected = json.load(f)
model = BUILDERS[selected["arch"]]()
run_dir = selected["run"]
model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=DEVICE, weights_only=True))
model.to(DEVICE).eval()
threshold = float(selected["threshold"])
size = int(selected["img_size"])
use_align = selected["crop"] == "aligned"
detector = load_yunet() if use_align else load_face_detector()

cap = cv2.VideoCapture(src)
if not cap.isOpened():
    raise SystemExit(f"could not open video: {src}")
fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (W, H))

cached, frame_i, t0 = None, 0, time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if frame_i % DETECT_EVERY == 0:
        cached = detect_yunet(detector, frame) if use_align else detect_face(detector, frame)
    if cached is not None:
        if use_align:
            face = align_eyes(frame, cached, size=size)
            x, y, w, h = cached[:4]
            box = (int(x), int(y), int(x + w), int(y + h))
        else:
            face = crop_square(frame, cached, size=size)
            box = cached
        if face is not None:
            with torch.no_grad():
                p = torch.sigmoid(model(prepare_tensor(face, size).to(DEVICE))).item()
            smile = p >= threshold
            label = f"Smile {p:.2f}" if smile else f"No smile {1 - p:.2f}"
            color = (0, 200, 0) if smile else (0, 0, 255)
            x1, y1, x2, y2 = box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    frame_i += 1
    fps = frame_i / (time.time() - t0)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    writer.write(frame)
    cv2.imshow("smile detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
writer.release()
cv2.destroyAllWindows()
print(f"saved: {out_path}")
