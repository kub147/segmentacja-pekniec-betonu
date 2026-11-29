"""Trening jednego modelu.

    python train.py --data "<folder z Train i Test>" --arch segformer --init pretrained
    python train.py --data "..." --arch unet --init scratch
    python train.py --data "..." --arch unet --init pretrained --limit 100 --epochs 1   # proba

Przerwany trening: to samo polecenie wznawia go od ostatniej epoki.
"""
import argparse
import csv
import json
import math
import platform
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import common as C
from guard import NAMES, Guard, battery, thermal_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", required=True, choices=["unet", "deeplab", "segformer"])
    ap.add_argument("--init", required=True, choices=["pretrained", "scratch"])
    ap.add_argument("--epochs", type=int, default=C.CFG["epochs"])
    ap.add_argument("--batch", type=int, default=C.CFG["batch"])
    ap.add_argument("--seed", type=int, default=C.CFG["seed"])
    ap.add_argument("--limit", type=int, default=0, help="proba na N zdjeciach")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cooldown", type=float, default=0, help="sekundy przerwy po kazdej epoce")
    ap.add_argument("--out", default=str(Path(__file__).parent.parent / "wyniki"))
    a = ap.parse_args()

    cfg = {**C.CFG, "epochs": a.epochs, "batch": a.batch, "seed": a.seed, "arch": a.arch, "init": a.init, "limit": a.limit}
    name = f"{a.arch}_{a.init}" + (f"_seed{a.seed}" if a.seed != 42 else "") + (f"_proba{a.limit}" if a.limit else "")
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"{datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        with open(out / "train.log", "a") as f:
            f.write(line + "\n")

    if (out / "metrics.json").exists():
        log(f"{name}: juz skonczone, pomijam")
        return

    device = C.get_device()
    C.set_seed(a.seed)
    mk = lambda split, aug: C.CrackDataset(a.data, split, cfg["size"], aug, a.limit, a.seed)
    tr, va, te = mk("train", True), mk("val", False), mk("test", False)
    # bez persistent_workers: workery musza zobaczyc nowy numer epoki (augmentacja)
    dl = lambda d, **k: DataLoader(d, a.batch, num_workers=a.workers, pin_memory=device.type == "cuda", **k)
    gen = torch.Generator()
    tl, vl, tel = dl(tr, shuffle=True, drop_last=True, generator=gen), dl(va), dl(te)

    ck = out / "last.pt"
    resume = ck.exists()
    model = C.build_model(a.arch, a.init == "pretrained" and not resume).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps, warm = len(tl) * a.epochs, len(tl) * cfg["warmup_epochs"]
    if warm >= steps:
        warm = 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))
    start, best, best_ep = 0, -1.0, -1
    if resume:
        s = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        start, best, best_ep = s["epoch"] + 1, s["best"], s["best_ep"]
        log(f"wznawiam od epoki {start + 1}")

    n_par = sum(p.numel() for p in model.parameters())
    log(f"=== {name} | {device} | {n_par / 1e6:.1f}M parametrow | train {len(tr)} val {len(va)} test {len(te)}")
    (out / "config.json").write_text(json.dumps({**cfg, "params": n_par, "device": str(device), "host": platform.platform(),
                                                 "torch": torch.__version__}, indent=2, ensure_ascii=False))
    guard = Guard(log)
    for ep in range(start, a.epochs):
        tr.epoch = ep
        gen.manual_seed(a.seed * 1000 + ep)
        model.train()
        t0, pause, tot = time.time(), 0.0, 0.0
        for i, (x, y, _) in enumerate(tl):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = C.loss_fn(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            sched.step()
            tot += loss.item()
            if not math.isfinite(tot):
                raise RuntimeError(f"strata nie jest liczba: epoka {ep + 1}, krok {i}")
            if i % 25 == 0:
                d = guard.check()
                pause += d if d > 5 else 0
        C.sync(device)
        t_tr = time.time() - t0 - pause
        v = C.evaluate(model, vl, device, cfg["threshold"], guard.check)
        row = dict(epoch=ep + 1, lr=opt.param_groups[0]["lr"], train_loss=tot / len(tl), val_loss=v["loss"], val_iou=v["iou"],
                   val_f1=v["f1"], val_precision=v["precision"], val_recall=v["recall"], train_s=t_tr, pause_s=pause)
        new = not (out / "log.csv").exists() or ep == 0
        with open(out / "log.csv", "w" if new else "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        if v["iou"] > best:
            best, best_ep = v["iou"], ep + 1
            torch.save(model.state_dict(), out / "best.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, best=best,
                        best_ep=best_ep), out / "last.tmp")
        for _try in range(60):  # Windows: antywirus potrafi chwilowo zablokowac plik
            try:
                (out / "last.tmp").replace(ck)
                break
            except PermissionError:
                if _try == 59:
                    raise
                time.sleep(5)
        ac, pct = battery()
        log(f"epoka {ep + 1}/{a.epochs} strata {row['train_loss']:.3f}/{v['loss']:.3f} val IoU {v['iou']:.4f} F1 {v['f1']:.4f} "
            f"| {t_tr:.0f}s + przerwy {pause:.0f}s | temp {NAMES[thermal_state()]} | bateria {pct}%{' AC' if ac else ''}")
        if a.cooldown and ep + 1 < a.epochs:
            time.sleep(a.cooldown)

    # test tylko raz, na najlepszym modelu wg walidacji
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    t = C.evaluate(model, tel, device, cfg["threshold"], guard.check)
    per = t.pop("per_image")
    (out / "test_per_image.json").write_text(json.dumps(per))
    (out / "metrics.json").write_text(json.dumps({"best_epoch": best_ep, "val_iou": best, "test": t,
                                                  "thermal_worst": NAMES[guard.worst]}, indent=2))
    log(f"=== KONIEC {name}: test IoU {t['iou']:.4f} F1 {t['f1']:.4f} P {t['precision']:.4f} R {t['recall']:.4f} (epoka {best_ep})")


if __name__ == "__main__":
    main()
