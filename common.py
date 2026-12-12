import csv
import math
import os
import random
import re

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

IMG_SIZE = 96
CROP_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
YUNET_PATH = "models/face_detection_yunet_2023mar.onnx"
# Five landmarks and the face box come from YuNet, OpenCV Zoo, MIT license:
# https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
MANIFEST = "data/manifest.csv"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def binary_f1(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def metrics_at(y_true, probs, threshold):
    pred = (np.asarray(probs) >= threshold).astype(int)
    y_true = np.asarray(y_true).astype(int)
    acc = float(np.mean(pred == y_true)) if len(y_true) else 0.0
    return {"accuracy": acc, "f1": binary_f1(y_true, pred), "threshold": float(threshold)}


def best_threshold(y_true, probs, candidates=(0.40, 0.45, 0.50, 0.55, 0.60)):
    """The threshold is chosen on validation only. Accuracy ties are broken by F1."""
    ranked = []
    for t in candidates:
        m = metrics_at(y_true, probs, t)
        ranked.append(m)
    ranked.sort(key=lambda m: (m["accuracy"], m["f1"], -abs(m["threshold"] - 0.5)), reverse=True)
    return ranked[0], ranked


# ---------- face detection and cropping ----------
def load_face_detector():
    return cv2.dnn.readNetFromCaffe(
        "models/deploy.prototxt", "models/res10_300x300_ssd_iter_140000.caffemodel")


def detect_face(net, img_bgr, conf_thr=0.5):
    """Return the best SSD face as (x1, y1, x2, y2), or None."""
    h, w = img_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(img_bgr, 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    det = net.forward()
    best, best_conf = None, conf_thr
    for i in range(det.shape[2]):
        conf = float(det[0, 0, i, 2])
        if conf > best_conf:
            best_conf = conf
            best = (det[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
    if best is None:
        return None
    x1, y1, x2, y2 = best
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def crop_face(img_bgr, box, margin=0.2, size=IMG_SIZE):
    """Legacy crop: a rectangle with margin, then resize. For the old 96x96 weights."""
    x1, y1, x2, y2 = box
    m = int(margin * max(x2 - x1, y2 - y1))
    H, W = img_bgr.shape[:2]
    x1, y1 = max(0, x1 - m), max(0, y1 - m)
    x2, y2 = min(W, x2 + m), min(H, y2 + m)
    if x2 <= x1 or y2 <= y1:
        return None
    return cv2.resize(img_bgr[y1:y2, x1:x2], (size, size))


def crop_square(img_bgr, box, margin=0.2, size=CROP_SIZE):
    """Square crop with margin and edge padding, without rotating the eyes."""
    x1, y1, x2, y2 = [int(v) for v in box]
    side = max(1, int(max(x2 - x1, y2 - y1) * (1 + 2 * margin)))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    src_x1 = int(round(cx - side / 2))
    src_y1 = int(round(cy - side / 2))
    src_x2, src_y2 = src_x1 + side, src_y1 + side
    H, W = img_bgr.shape[:2]
    pad_l, pad_t = max(0, -src_x1), max(0, -src_y1)
    pad_r, pad_b = max(0, src_x2 - W), max(0, src_y2 - H)
    crop = img_bgr[max(0, src_y1):min(H, src_y2), max(0, src_x1):min(W, src_x2)]
    if crop.size == 0:
        return None
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    return cv2.resize(crop, (size, size))


def load_yunet(path=YUNET_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return cv2.FaceDetectorYN.create(path, "", (320, 320), 0.6, 0.3, 5000)


def detect_yunet(det, img_bgr, max_side=640):
    """Best YuNet face. The first 14 values are coordinates and the last is the score."""
    h, w = img_bgr.shape[:2]
    scale = 1.0
    view = img_bgr
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        view = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
    det.setInputSize((view.shape[1], view.shape[0]))
    _, faces = det.detect(view)
    if faces is None or len(faces) == 0:
        return None
    face = faces[int(np.argmax(faces[:, 14]))].astype(np.float32).copy()
    if scale != 1.0:
        face[:14] /= scale
    return face


def align_eyes(img_bgr, face, size=CROP_SIZE, dist_ratio=0.36, y_ratio=0.38):
    """Rotate, scale uniformly, and translate so both eyes are horizontal and fixed."""
    eyes = np.stack([face[4:6], face[6:8]]).astype(np.float32)
    order = np.argsort(eyes[:, 0])
    p1, p2 = eyes[order[0]], eyes[order[1]]
    vec = p2 - p1
    dist = float(np.linalg.norm(vec))
    if dist < 1:
        return None
    # Angle in image coordinates (y points down). getRotationMatrix2D is counterclockwise,
    # and this value makes the eye line horizontal.
    angle = math.degrees(math.atan2(float(vec[1]), float(vec[0])))
    scale = (dist_ratio * size) / dist
    center = (float(p1[0] + p2[0]) / 2, float(p1[1] + p2[1]) / 2)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    M[0, 2] += size / 2 - center[0]
    M[1, 2] += y_ratio * size - center[1]
    return cv2.warpAffine(
        img_bgr, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


# ---------- preprocessing (train, val, test, and video share one path) ----------
def to_unit_tensor(img_bgr):
    """BGR uint8 (H,W,3) -> RGB float tensor (3,H,W) in [0, 1]."""
    rgb = np.ascontiguousarray(img_bgr[..., ::-1])
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


def normalize(x):
    return (x - MEAN) / STD


def resize_tensor(x, size):
    if x.shape[-2] == size and x.shape[-1] == size:
        return x
    return T.Resize((size, size), antialias=True)(x)


def prepare_tensor(img_bgr, size):
    return normalize(resize_tensor(to_unit_tensor(img_bgr), size)).unsqueeze(0)


def preprocess(img_bgr):
    """Compatibility with the old MobileNet weights at 96x96."""
    return prepare_tensor(img_bgr, IMG_SIZE)


def train_transform(size):
    return T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomRotation(8),
        T.ColorJitter(brightness=0.3, contrast=0.3),
        T.RandomResizedCrop(size, scale=(0.85, 1.0), antialias=True),
    ])


class SmileDataset(Dataset):
    def __init__(self, X, y, augment=False, size=IMG_SIZE):
        self.X = X
        self.y = np.asarray(y, dtype=np.float32)
        self.augment = augment
        self.size = size
        self.tf = train_transform(size) if augment else None

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = to_unit_tensor(self.X[i])
        if self.tf is not None:
            x = self.tf(x)
        else:
            x = resize_tensor(x, self.size)
        return normalize(x), torch.tensor(self.y[i])


def read_manifest(path=MANIFEST):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_crop(crop, path=MANIFEST):
    rows = read_manifest(path)
    splits = {}
    for split in ("train", "val", "test"):
        imgs, ys, files, yaws, pitches, rolls = [], [], [], [], [], []
        n_all = 0
        for r in rows:
            if r["split"] != split:
                continue
            n_all += 1
            if r[f"{crop}_ok"] != "1":
                continue
            img = cv2.imread(os.path.join("data", crop, r["file"]))
            if img is None:
                continue
            imgs.append(img)
            ys.append(int(r["smile"]))
            files.append(r["file"])
            yaws.append(float(r["yaw"]))
            pitches.append(float(r["pitch"]))
            rolls.append(float(r["roll"]))
        splits[split] = {
            "X": np.stack(imgs) if imgs else np.empty((0, CROP_SIZE, CROP_SIZE, 3), np.uint8),
            "y": np.asarray(ys, np.int64),
            "file": files,
            "yaw": np.asarray(yaws, np.float32),
            "pitch": np.asarray(pitches, np.float32),
            "roll": np.asarray(rolls, np.float32),
            "n_all": n_all,
        }
    return splits


def make_loaders(splits, size, batch, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    pin = torch.cuda.is_available()
    tr = DataLoader(
        SmileDataset(splits["train"]["X"], splits["train"]["y"], augment=True, size=size),
        batch_size=batch, shuffle=True, generator=g, pin_memory=pin)
    va = DataLoader(
        SmileDataset(splits["val"]["X"], splits["val"]["y"], size=size),
        batch_size=64, pin_memory=pin)
    return tr, va


# ---------- models ----------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.5), nn.Linear(256, 1))

    def forward(self, x):
        return self.head(self.features(x))


def build_mobilenet(pretrained=True):
    weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.mobilenet_v2(weights=weights)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
    return m


def _load_state(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def build_resnet(pretrained=False):
    # ImageNet weights from torchvision: resnet18-f37072fd.pth
    m = torchvision.models.resnet18(weights=None)
    if pretrained:
        m.load_state_dict(_load_state("models/resnet18-f37072fd.pth"))
    m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, 1))
    return m


def _remap_densenet(state):
    # Older checkpoint keys have an extra dot: norm.1 -> norm1
    pattern = re.compile(
        r"^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$")
    for key in list(state.keys()):
        match = pattern.match(key)
        if match:
            state[match.group(1) + match.group(2)] = state.pop(key)
    return state


def build_densenet(pretrained=False):
    # ImageNet weights from torchvision: densenet121-a639ec97.pth
    m = torchvision.models.densenet121(weights=None)
    if pretrained:
        m.load_state_dict(_remap_densenet(_load_state("models/densenet121-a639ec97.pth")))
    in_f = m.classifier.in_features
    m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_f, 1))
    return m


EFFNET_PATH = "models/efficientnet_b0_imagenet-7f5810bc.pth"


def build_efficientnet(pretrained=False):
    # ImageNet weights for EfficientNet-B0. The file hashed 7f5810bc was taken from a
    # GitHub mirror . load_state_dict
    # accepts it with no missing keys, and it gives confident predictions on natural images.
    m = torchvision.models.efficientnet_b0(weights=None)
    if pretrained:
        m.load_state_dict(_load_state(EFFNET_PATH))
    m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.classifier[1].in_features, 1))
    return m


def enable_train(model):
    """Frozen BatchNorm layers keep their running stats during training."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def lr_factor(epoch_idx, epochs, warmup):
    if warmup <= 0:
        t = epoch_idx / max(1, epochs - 1)
        return 0.5 * (1 + math.cos(math.pi * t))
    if epoch_idx < warmup:
        return (epoch_idx + 1) / warmup
    t = (epoch_idx - warmup) / max(1, epochs - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


@torch.no_grad()
def eval_loss(model, loader, crit):
    model.eval()
    total_loss = correct = n = 0
    probs, labels = [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logit = model(x).squeeze(1)
        total_loss += crit(logit, y).item() * len(y)
        prob = torch.sigmoid(logit)
        correct += ((prob >= 0.5).float() == y).sum().item()
        n += len(y)
        probs.append(prob.cpu())
        labels.append(y.cpu())
    y_true = torch.cat(labels).numpy()
    p = torch.cat(probs).numpy()
    return total_loss / n, correct / n, binary_f1(y_true, (p >= 0.5).astype(int))


def fit(model, tr_loader, va_loader, opt, epochs, ckpt, patience=5, cosine=False, warmup=0):
    crit = nn.BCEWithLogitsLoss()
    hist = {k: [] for k in (
        "train_loss", "train_acc", "train_f1", "val_loss", "val_acc", "val_f1")}
    best, bad, best_epoch = float("inf"), 0, 0
    base_lrs = [g["lr"] for g in opt.param_groups]
    for ep in range(1, epochs + 1):
        if cosine or warmup:
            factor = lr_factor(ep - 1, epochs, warmup if cosine else 0)
            for group, base in zip(opt.param_groups, base_lrs):
                group["lr"] = base * factor
        enable_train(model)
        total_loss = correct = n = 0
        probs, labels = [], []
        for x, y in tr_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logit = model(x).squeeze(1)
            loss = crit(logit, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(y)
            prob = torch.sigmoid(logit.detach())
            correct += ((prob >= 0.5).float() == y).sum().item()
            n += len(y)
            probs.append(prob.cpu())
            labels.append(y.cpu())
        vl, va, vf = eval_loss(model, va_loader, crit)
        y_tr = torch.cat(labels).numpy()
        p_tr = torch.cat(probs).numpy()
        hist["train_loss"].append(total_loss / n)
        hist["train_acc"].append(correct / n)
        hist["train_f1"].append(binary_f1(y_tr, (p_tr >= 0.5).astype(int)))
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        hist["val_f1"].append(vf)
        print(f"ep {ep:02d} | train loss {total_loss / n:.4f} acc {correct / n:.3f} | "
              f"val loss {vl:.4f} acc {va:.3f} f1 {vf:.3f}")
        if vl < best:
            best, bad, best_epoch = vl, 0, ep
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                print("early stopping")
                break
    model.load_state_dict(_load_state(ckpt))
    hist["best_epoch"] = best_epoch
    hist["best_val_loss"] = best
    return hist


def run_path(name, seed):
    path = os.path.join("models", "runs", f"{name}_s{seed}")
    os.makedirs(path, exist_ok=True)
    return path
