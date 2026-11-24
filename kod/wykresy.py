"""Tabela i wykresy ze wszystkich skonczonych treningow (foldery <arch>_<pretrained|scratch> w wyniki/).

    python wykresy.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = Path(__file__).parent.parent / "wyniki"
ARCH = {"unet": "U-Net", "deeplab": "DeepLabV3+", "segformer": "SegFormer"}
INIT = {"pretrained": ("ImageNet", "#2a78d6"), "scratch": ("od zera", "#eb6834")}
INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#c9c8c2", "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.grid": True, "grid.color": "#e6e5e0",
                     "axes.axisbelow": True})

runs = {}
for a in ARCH:
    for i in INIT:
        d = W / f"{a}_{i}"
        if (d / "metrics.json").exists():
            with open(d / "log.csv", newline="") as f:
                log = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
            runs[a, i] = (json.loads((d / "metrics.json").read_text()), log)
if not runs:
    raise SystemExit("Brak skonczonych treningow w wyniki/")

# tabela
cols = ["architektura", "wagi", "najlepsza_epoka", "val_iou", "test_iou", "test_f1", "test_precision", "test_recall",
        "puste_zdjecia", "puste_z_falszywym_alarmem"]
with open(W / "tabela.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for (a, i), (m, _) in runs.items():
        t = m["test"]
        w.writerow([ARCH[a], INIT[i][0], m["best_epoch"], *(f"{x:.4f}" for x in (m["val_iou"], t["iou"], t["f1"], t["precision"], t["recall"])),
                    t["empty_images"], t["empty_images_false_alarm"]])
print((W / "tabela.csv").read_text())

archs = [a for a in ARCH if any(k[0] == a for k in runs)]

# krzywe uczenia: IoU na walidacji, osobny panel dla architektury
fig, axs = plt.subplots(1, len(archs), figsize=(1.5 + 5 * len(archs), 4.2), sharey=True, squeeze=False)
for ax, a in zip(axs[0], archs):
    for i, (lab, col) in INIT.items():
        if (a, i) in runs:
            log = runs[a, i][1]
            x, y = [r["epoch"] for r in log], [r["val_iou"] for r in log]
            ax.plot(x, y, color=col, lw=2, label=lab)
            ax.plot(x[-1], y[-1], "o", color=col, ms=8, mec=SURF, mew=2)
            ax.annotate(f"{y[-1]:.3f}", (x[-1], y[-1]), xytext=(9, 0), textcoords="offset points", va="center")
    ax.set_title(ARCH[a], loc="left")
    ax.set_xlabel("epoka")
    ax.set_xticks(range(0, 21, 5))
    ax.margins(x=0.12)
    ax.grid(axis="x", visible=False)
axs[0][0].set_ylabel("IoU na walidacji")
axs[0][0].legend(frameon=False, loc="lower right", title="wagi startowe")
fig.tight_layout()
fig.savefig(W / "krzywe_iou.png", dpi=160)

# test IoU wg zrodla
src = sorted({s for m, _ in runs.values() for s in m["test"]["per_source"]},
             key=lambda s: -max(m["test"]["per_source"].get(s, {"iou": 0})["iou"] for m, _ in runs.values()))
fig, axs = plt.subplots(1, len(archs), figsize=(2 + 5 * len(archs), 5), sharey=True, sharex=True, squeeze=False)
for ax, a in zip(axs[0], archs):
    inits = [i for i in INIT if (a, i) in runs]
    h = 0.8 / len(inits)
    for n, i in enumerate(inits):
        lab, col = INIT[i]
        v = [runs[a, i][0]["test"]["per_source"].get(s, {"iou": 0})["iou"] for s in src]
        y = [k + (n - (len(inits) - 1) / 2) * h for k in range(len(src))]
        ax.barh(y, v, h * 0.9, color=col, label=lab)
        for yy, vv in zip(y, v):
            ax.text(vv + 0.008, yy, f"{vv:.2f}", va="center", fontsize=9, color=MUTED)
    ax.set_title(ARCH[a], loc="left")
    ax.set_xlabel("IoU na teście")
    ax.set_xlim(0, 0.85)
    ax.grid(axis="y", visible=False)
axs[0][0].set_yticks(range(len(src)), src)
axs[0][0].invert_yaxis()
axs[0][0].legend(frameon=False, loc="lower right", title="wagi startowe")
fig.tight_layout()
fig.savefig(W / "iou_wg_zrodla.png", dpi=160)
print("Zapisane: tabela.csv, krzywe_iou.png, iou_wg_zrodla.png")
