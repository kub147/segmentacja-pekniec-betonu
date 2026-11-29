"""Jednorazowa naprawa po awarii zapisu last.pt w unet_pretrained (Windows zablokowal plik).
1) liczy jeszcze raz walidacje dla epoki 16 z last.pt i wstawia brakujacy wiersz do log.csv
2) podmienia last.pt na last.tmp (stan po epoce 17, zgodny z best.pt), zeby trening ruszyl od epoki 18."""
import csv, sys, torch
from pathlib import Path
from torch.utils.data import DataLoader
import common as C

data = sys.argv[1]
out = Path(__file__).parent.parent / "wyniki" / "unet_pretrained"
dev = C.get_device()
s16 = torch.load(out / "last.pt", map_location=dev, weights_only=False)
s17 = torch.load(out / "last.tmp", map_location="cpu", weights_only=False)
assert s16["epoch"] == 15 and s17["epoch"] == 16, (s16["epoch"], s17["epoch"])
print("last.pt = po epoce 16, last.tmp = po epoce 17, best_ep w last.tmp:", s17["best_ep"], "best:", s17["best"])

m = C.build_model("unet", False).to(dev)
m.load_state_dict(s16["model"])
va = C.CrackDataset(data, "val", C.CFG["size"], False, 0, 42)
v = C.evaluate(m, DataLoader(va, 16, num_workers=0), dev, C.CFG["threshold"])
print("epoka 16 val IoU %.4f F1 %.4f (w train.log bylo 0.5670 / 0.7237)" % (v["iou"], v["f1"]))
assert abs(v["iou"] - 0.5670) < 0.0006, "walidacja nie zgadza sie z logiem, nic nie zmieniam"

rows = list(csv.DictReader(open(out / "log.csv")))
assert [r["epoch"] for r in rows][-2:] == ["15", "17"]
r16 = dict(epoch=16, lr=2.1085949060360654e-05, train_loss=0.34508580675415024, val_loss=v["loss"], val_iou=v["iou"],
           val_f1=v["f1"], val_precision=v["precision"], val_recall=v["recall"], train_s=57.0, pause_s=0.0)
rows.insert(15, r16)
with open(out / "log.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(r16)); w.writeheader(); w.writerows(rows)
r17 = rows[16]
with open(out / "train.log", "a") as f:
    f.write("--:--:-- epoka 17/20 strata %.3f/%.3f val IoU %.4f F1 %.4f | (dopisane z log.csv: awaria zapisu last.pt, "
            "Windows zablokowal plik; epoka 16 w log.csv odtworzona z last.pt, train_s ~57)\n"
            % (float(r17["train_loss"]), float(r17["val_loss"]), float(r17["val_iou"]), float(r17["val_f1"])))
(out / "last.tmp").replace(out / "last.pt")
print("OK - log.csv naprawiony, last.pt = po epoce 17. Mozna wznawiac trening.")
