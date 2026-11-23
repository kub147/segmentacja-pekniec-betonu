"""Wspolne ustawienia, dane, modele i metryki. NIE ZMIENIAC bez ustalenia z grupa."""
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)

CFG = dict(seed=42, size=320, epochs=20, batch=16, lr=2e-4, weight_decay=0.01, warmup_epochs=1, grad_clip=1.0,
           optimizer="AdamW", schedule="warmup + cosine", loss="BCE + Dice",
           augmentation="flip H/V, obrot 90, jasnosc/kontrast", threshold=0.5)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SPLITS = Path(__file__).parent / "splits"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def build_model(arch, pretrained):
    import segmentation_models_pytorch as smp
    kw = dict(encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=1)
    if arch == "unet":
        return smp.Unet("resnet34", **kw)
    if arch == "deeplab":
        return smp.DeepLabV3Plus("resnet34", **kw)
    if arch == "segformer":
        return smp.Segformer("mit_b1", **kw)
    raise ValueError(arch)


class CrackDataset(Dataset):
    def __init__(self, data, split, size, augment=False, limit=0, seed=42):
        self.data, self.size, self.augment, self.seed, self.epoch = Path(data), size, augment, seed, 0
        with open(SPLITS / f"{split}.csv", newline="") as f:
            self.rows = list(csv.DictReader(f))
        if limit:
            self.rows = random.Random(seed).sample(self.rows, min(limit, len(self.rows)))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = cv2.imread(str(self.data / r["part"] / "images" / r["file"]))[:, :, ::-1]
        mask = cv2.imread(str(self.data / r["part"] / "masks" / r["file"]), cv2.IMREAD_GRAYSCALE)
        sz = (self.size, self.size)
        img = cv2.resize(img, sz, interpolation=cv2.INTER_AREA)
        # prog PO przeskalowaniu: w notebooku .long() gubilo piksele < 255
        mask = (cv2.resize(mask, sz, interpolation=cv2.INTER_AREA) > 127).astype(np.float32)
        img = img.astype(np.float32) / 255
        if self.augment:
            # losowosc zalezy tylko od (seed, epoka, indeks), wiec jest taka sama na kazdym komputerze
            g = np.random.default_rng((self.seed, self.epoch, i))
            if g.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if g.random() < 0.5:
                img, mask = img[::-1], mask[::-1]
            k = int(g.integers(4))
            img, mask = np.rot90(img, k), np.rot90(mask, k)
            if g.random() < 0.5:
                img = np.clip((img - 0.5) * g.uniform(0.8, 1.2) + 0.5 + g.uniform(-0.15, 0.15), 0, 1).astype(np.float32)
        img = ((img - MEAN) / STD).transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(mask))[None], i


def loss_fn(logits, y):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)  # po calym batchu: puste maski nie psuja straty
    return bce + dice


def scores(tp, fp, fn):
    tp, fp, fn = float(tp), float(fp), float(fn)
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(iou=tp / max(tp + fp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1), precision=pr, recall=rc)


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5, on_step=None):
    """Metryki mikro (wszystkie piksele razem), osobno dla zrodel, oraz wyniki na pojedynczych zdjeciach."""
    model.eval()
    per, loss, n = [], 0.0, 0
    for step, (x, y, idx) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss += loss_fn(out, y).item() * len(x)
        n += len(x)
        p, t = torch.sigmoid(out) > threshold, y > 0.5
        d = (1, 2, 3)
        c = torch.stack([(p & t).sum(d), (p & ~t).sum(d), (~p & t).sum(d)], 1).cpu().numpy()
        per += [(int(i), *map(int, row)) for i, row in zip(idx, c)]
        if on_step and step % 25 == 0:
            on_step()
    rows = loader.dataset.rows
    c = np.array([r[1:] for r in per])
    res = scores(*c.sum(0))
    res["loss"] = loss / n
    src = np.array([rows[r[0]]["source"] for r in per])
    res["per_source"] = {s: scores(*c[src == s].sum(0)) for s in sorted(set(src)) if c[src == s][:, [0, 2]].sum() > 0}
    has = (c[:, 0] + c[:, 2]) > 0
    iou_img = c[:, 0] / np.maximum(c.sum(1), 1)
    res["mean_image_iou_crack_only"] = float(iou_img[has].mean()) if has.any() else None
    res["empty_images"] = int((~has).sum())
    res["empty_images_false_alarm"] = int((c[~has][:, 1] > 0).sum())
    res["per_image"] = [dict(file=rows[r[0]]["file"], tp=r[1], fp=r[2], fn=r[3]) for r in per]
    return res
