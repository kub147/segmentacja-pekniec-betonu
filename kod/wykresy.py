"""Tabele i wykresy ze wszystkich skonczonych treningow, z obu seedow.

    python wykresy.py

Foldery w wyniki/: <arch>_<pretrained|scratch> (seed 42) oraz <arch>_<pretrained|scratch>_seed<N>.
Wyniki z WYKLUCZONE nie wchodza do tabel ani wykresow (powod w slowniku).
"""
import csv
import json
import re
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = Path(__file__).parent.parent / "wyniki"
ARCH = {"unet": "U-Net", "deeplab": "DeepLabV3+", "segformer": "SegFormer"}
INIT = {"pretrained": ("ImageNet", "#2a78d6"), "scratch": ("od zera", "#eb6834")}
SEED_STYLE = {42: "-", 43: "--"}
INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"

# tych folderow nie uzywamy w tabelach (do wyjasnienia w grupie); DeepLab z seedem 42 jest w DODATKOWE
WYKLUCZONE = {
    ("deeplab", "pretrained", 42): "test_per_image.json identyczny z segformer_pretrained",
    ("deeplab", "scratch", 42): "test_per_image.json identyczny z segformer_pretrained",
}

plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": "#c9c8c2", "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.grid": True, "grid.color": "#e6e5e0",
                     "axes.axisbelow": True})

# DeepLab z seedem 42 przeliczony od nowa (Mikolaj), w osobnym folderze, zeby nie ruszac wyniki/deeplab_*
DODATKOWE = [W.parent / "wyniki_deeplab_seed42"]

runs = {}
pat = re.compile(r"^(unet|deeplab|segformer)_(pretrained|scratch)(?:_seed(\d+))?$")
for d in sorted(W.iterdir()) + sorted(x for D in DODATKOWE if D.is_dir() for x in D.iterdir()):
    mt = pat.match(d.name)
    if not mt or not (d / "metrics.json").exists():
        continue
    a, i, s = mt.group(1), mt.group(2), int(mt.group(3) or 42)
    if (a, i, s) in WYKLUCZONE and d.parent == W:
        print(f"pomijam {d.name}: {WYKLUCZONE[a, i, s]}")
        continue
    with open(d / "log.csv", newline="") as f:
        log = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    runs[a, i, s] = (json.loads((d / "metrics.json").read_text()), log)
if not runs:
    raise SystemExit("Brak skonczonych treningow w wyniki/")

archs = [a for a in ARCH if any(k[0] == a for k in runs)]
seeds = sorted({k[2] for k in runs})
order = lambda k: (list(ARCH).index(k[0]), list(INIT).index(k[1]), k[2])

# tabela: kazdy trening osobno
cols = ["architektura", "wagi", "seed", "najlepsza_epoka", "val_iou", "test_iou", "test_f1", "test_precision", "test_recall",
        "puste_zdjecia", "puste_z_falszywym_alarmem"]
with open(W / "tabela.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for k in sorted(runs, key=order):
        m = runs[k][0]
        t = m["test"]
        w.writerow([ARCH[k[0]], INIT[k[1]][0], k[2], m["best_epoch"],
                    *(f"{x:.4f}" for x in (m["val_iou"], t["iou"], t["f1"], t["precision"], t["recall"])),
                    t["empty_images"], t["empty_images_false_alarm"]])

# tabela: srednia po seedach
MET = [("test_iou", "iou"), ("test_f1", "f1"), ("test_precision", "precision"), ("test_recall", "recall")]
with open(W / "tabela_srednie.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["architektura", "wagi", "liczba_seedow", "seedy", *(c for c, _ in MET), "test_iou_min", "test_iou_max",
                "puste_z_falszywym_alarmem_srednio"])
    for a in archs:
        for i in INIT:
            ks = [k for k in sorted(runs) if k[:2] == (a, i)]
            if not ks:
                continue
            ts = [runs[k][0]["test"] for k in ks]
            w.writerow([ARCH[a], INIT[i][0], len(ks), " ".join(str(k[2]) for k in ks),
                        *(f"{mean(t[m] for t in ts):.4f}" for _, m in MET),
                        f"{min(t['iou'] for t in ts):.4f}", f"{max(t['iou'] for t in ts):.4f}",
                        f"{mean(t['empty_images_false_alarm'] for t in ts):.1f}"])
print((W / "tabela.csv").read_text(encoding="utf-8"))
print((W / "tabela_srednie.csv").read_text(encoding="utf-8"))

# 1) porownanie: test IoU i falszywe alarmy, kazdy seed jako punkt, srednia jako kreska
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
for ax, key, xl in [(axs[0], "iou", "IoU na teście"),
                    (axs[1], "empty_images_false_alarm", "zdjęcia bez pęknięć z fałszywym alarmem (z 200)")]:
    for r, a in enumerate(archs):
        for n, i in enumerate(INIT):
            lab, col = INIT[i]
            y = r + (n - 0.5) * 0.32
            ks = [k for k in sorted(runs) if k[:2] == (a, i)]
            if not ks:
                continue
            v = [runs[k][0]["test"][key] for k in ks]
            ax.plot([min(v), max(v)], [y, y], color=col, lw=2, alpha=0.5, solid_capstyle="round")
            ax.scatter(v, [y] * len(v), s=64, color=col, edgecolor=SURF, linewidth=2, zorder=3,
                       label=lab if r == 0 else None)
            mv = mean(v)
            txt = f"{mv:.3f}" if key == "iou" else f"{mv:.0f}"
            ax.annotate(txt + ("" if len(v) > 1 else " (1 seed)"), (max(v), y), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=9.5, color=MUTED)
    ax.set_yticks(range(len(archs)), [ARCH[a] for a in archs])
    ax.invert_yaxis()
    ax.set_xlabel(xl)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.18)
axs[0].legend(frameon=False, loc="lower left", title="wagi startowe", bbox_to_anchor=(0, 1.0), ncol=2)
axs[1].set_yticklabels([])
fig.suptitle(f"Wynik na teście, punkty = pojedyncze seedy ({', '.join(map(str, seeds))}), liczba = średnia",
             x=0.01, ha="left", fontsize=11, color=MUTED)
fig.tight_layout()
fig.savefig(W / "porownanie_test.png", dpi=160)

# 2) krzywe uczenia: IoU na walidacji, osobny panel dla architektury, linia ciagla/przerywana = seed
fig, axs = plt.subplots(1, len(archs), figsize=(1.5 + 5 * len(archs), 4.4), sharey=True, squeeze=False)
for ax, a in zip(axs[0], archs):
    for i, (lab, col) in INIT.items():
        for s in seeds:
            if (a, i, s) not in runs:
                continue
            log = runs[a, i, s][1]
            x, y = [r["epoch"] for r in log], [r["val_iou"] for r in log]
            ax.plot(x, y, color=col, lw=2, ls=SEED_STYLE.get(s, ":"), label=f"{lab}, seed {s}")
    ax.set_title(ARCH[a], loc="left")
    ax.set_xlabel("epoka")
    ax.set_xticks(range(0, 21, 5))
    ax.grid(axis="x", visible=False)
axs[0][0].set_ylabel("IoU na walidacji")
axs[0][0].set_ylim(0.40, 0.60)
handles, labels = [], []
for ax in axs[0]:
    for h, l in zip(*ax.get_legend_handles_labels()):
        if l not in labels:
            handles.append(h); labels.append(l)
axs[0][-1].legend(handles, labels, frameon=False, loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(W / "krzywe_iou.png", dpi=160)

# 3) test IoU wg zrodla zdjec, srednia po seedach
def per_src(a, i, s):
    ks = [k for k in runs if k[:2] == (a, i)]
    v = [runs[k][0]["test"]["per_source"].get(s, {"iou": 0})["iou"] for k in ks]
    return mean(v) if v else None

src = sorted({s for m, _ in runs.values() for s in m["test"]["per_source"]},
             key=lambda s: -max(m["test"]["per_source"].get(s, {"iou": 0})["iou"] for m, _ in runs.values()))
fig, axs = plt.subplots(1, len(archs), figsize=(2 + 5 * len(archs), 5), sharey=True, sharex=True, squeeze=False)
for ax, a in zip(axs[0], archs):
    inits = [i for i in INIT if any(k[:2] == (a, i) for k in runs)]
    h = 0.8 / len(inits)
    for n, i in enumerate(inits):
        lab, col = INIT[i]
        v = [per_src(a, i, s) for s in src]
        y = [k + (n - (len(inits) - 1) / 2) * h for k in range(len(src))]
        ax.barh(y, v, h * 0.9, color=col, label=lab)
        for yy, vv in zip(y, v):
            ax.text(vv + 0.008, yy, f"{vv:.2f}", va="center", fontsize=9, color=MUTED)
    ax.set_title(ARCH[a], loc="left")
    ax.set_xlabel("IoU na teście (średnia z seedów)")
    ax.set_xlim(0, 0.85)
    ax.grid(axis="y", visible=False)
axs[0][0].set_yticks(range(len(src)), src)
axs[0][0].invert_yaxis()
axs[0][0].legend(frameon=False, loc="lower right", title="wagi startowe")
fig.tight_layout()
fig.savefig(W / "iou_wg_zrodla.png", dpi=160)
print("Zapisane: tabela.csv, tabela_srednie.csv, porownanie_test.png, krzywe_iou.png, iou_wg_zrodla.png")
