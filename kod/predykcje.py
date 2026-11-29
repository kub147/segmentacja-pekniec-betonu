"""Panele: zdjecie | maska | predykcje kazdego skonczonego modelu (z wyniki/*/best.pt).

Zdjecia wybiera stala regula, a nie czlowiek: z testu, wg IoU modelu --ref: dobre (ok. 95. percentyl),
typowe (ok. mediany), zle (ok. 5. percentyla) oraz puste zdjecia z najwiekszym falszywym alarmem.

    python predykcje.py --data "<folder z Train i Test>"
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import common as C

W = Path(__file__).parent.parent / "wyniki"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ref", default="segformer_pretrained")
    ap.add_argument("--n", type=int, default=3)
    # DeepLab z seedem 43: wyniki deeplab_* z seedem 42 sa wykluczone (patrz WYKLUCZONE w wykresy.py)
    ap.add_argument("--modele", default="unet_pretrained,unet_scratch,deeplab_pretrained_seed43,deeplab_scratch_seed43,"
                                        "segformer_pretrained,segformer_scratch")
    a = ap.parse_args()
    dev = C.get_device()
    runs = [W / n.strip() for n in a.modele.split(",") if n.strip()]
    brak = [d.name for d in runs if not (d / "best.pt").exists()]
    if brak:
        raise SystemExit(f"Brak best.pt w: {', '.join(brak)}")
    models = []
    for d in runs:
        m = C.build_model(d.name.split("_")[0], False).to(dev).eval()
        m.load_state_dict(torch.load(d / "best.pt", map_location=dev))
        models.append((d.name, m))

    per = json.loads((W / a.ref / "test_per_image.json").read_text())
    iou = lambda r: r["tp"] / max(r["tp"] + r["fp"] + r["fn"], 1)
    pos = sorted((r for r in per if r["tp"] + r["fn"] > 0), key=iou)
    at = lambda q: [pos[int(q * (len(pos) - 1)) + k * 7] for k in range(-(a.n // 2), a.n - a.n // 2)]
    empty = sorted((r for r in per if r["tp"] + r["fn"] == 0 and r["fp"] > 0), key=lambda r: -r["fp"])[:a.n]
    ds = C.CrackDataset(a.data, "test", C.CFG["size"])
    index = {r["file"]: k for k, r in enumerate(ds.rows)}
    S = C.CFG["size"]

    def cell(img, txt):
        img = cv2.copyMakeBorder(img, 24, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        return cv2.putText(img, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)

    for group, items in (("dobre", at(0.95)), ("typowe", at(0.5)), ("zle", at(0.05)), ("falszywe_alarmy", empty)):
        if not items:
            continue
        rows = []
        for r in items:
            x, y, _ = ds[index[r["file"]]]
            rgb = ((x.numpy().transpose(1, 2, 0) * C.STD + C.MEAN).clip(0, 1) * 255).astype(np.uint8)
            t = y[0].numpy() > 0.5
            cells = [cell(rgb[:, :, ::-1].copy(), r["file"][:34]), cell(np.repeat((t * 255).astype(np.uint8)[:, :, None], 3, 2), "maska")]
            for name, m in models:
                with torch.no_grad():
                    p = (torch.sigmoid(m(x[None].to(dev)))[0, 0] > C.CFG["threshold"]).cpu().numpy()
                tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
                v = tp / max(tp + fp + fn, 1)
                vis = np.zeros((S, S, 3), np.uint8)
                vis[p & t], vis[p & ~t], vis[~p & t] = (255, 255, 255), (52, 104, 235), (214, 120, 42)  # BGR
                cells.append(cell(vis, f"{name} " + (f"IoU {v:.2f}" if t.any() else f"FP {fp} px")))
            rows.append(np.hstack(cells))
        cv2.imwrite(str(W / f"predykcje_{group}.png"), np.vstack(rows))
        print(group, [(r["file"], round(iou(r), 3)) for r in items])
    print("Kolory: bialy = trafione, pomaranczowy = falszywy alarm, niebieski = przeoczone")


if __name__ == "__main__":
    main()
