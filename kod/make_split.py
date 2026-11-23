"""Podzial danych 70/15/15 po ZDJECIACH ZRODLOWYCH (seed 42).

Oryginalny podzial Train/Test zbioru ma wyciek: wycinki tego samego zdjecia sa w obu czesciach.
Tutaj Train i Test sa laczone, a wszystkie wycinki jednego zdjecia trafiaja do jednego podzbioru.
Podzial jest robiony osobno w kazdym zrodle, zeby zachowac proporcje zrodel.

    python make_split.py --data "<folder z Train i Test>"
"""
import argparse
import collections
import csv
import hashlib
import random
import re
from pathlib import Path

PATTERNS = {
    "CRACK500": r"(CRACK500_(?:IMG_\d+|\d+_\d+))_",
    "Volker": r"(Volker_[A-Za-z]+\d+)_",
    "Rissbilder": r"(Rissbilder_for_Florian_[A-Za-z0-9]+)_",
    "Eugen": r"(Eugen_Muller_\d+)",
    "GAPS384": r"(GAPS384_[a-z]+_\d+)_",
    "noncrack": r"(noncrack_noncrack_[a-z_]+_\d+)_\d+\.jpg",
}
# zrodla, w ktorych jeden plik = jedno zdjecie (z nazw nie wynika nic innego)
SINGLE = ("CFD", "DeepCrack", "cracktree200")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def source(name):
    for s in list(PATTERNS) + list(SINGLE):
        if name.startswith(s):
            return s
    raise ValueError(f"Nieznane zrodlo: {name}")


def group(name):
    s = source(name)
    if s in SINGLE:
        return name
    m = re.match(PATTERNS[s], name)
    if not m:
        raise ValueError(f"Nie umiem odczytac zdjecia zrodlowego: {name}")
    return m.group(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(Path(__file__).parent / "splits"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    data = Path(a.data)

    rows, seen, dup, clash, parent = [], {}, 0, 0, {}

    def root(g):
        while parent.get(g, g) != g:
            g = parent[g]
        return g

    for part in ("Train", "Test"):
        for p in sorted((data / part / "images").glob("*.jpg")):
            if not (data / part / "masks" / p.name).exists():
                raise FileNotFoundError(f"Brak maski: {p.name}")
            h = hashlib.md5(p.read_bytes()).hexdigest()
            if h in seen:  # identyczny plik: zostaje jeden egzemplarz
                dup += 1
                if seen[h] != group(p.name):  # ten sam plik pod dwiema nazwami: scal obie grupy
                    clash += 1
                    parent[root(group(p.name))] = root(seen[h])
                continue
            seen[h] = group(p.name)
            rows.append({"part": part, "file": p.name, "source": source(p.name), "group": group(p.name)})

    for r in rows:
        r["group"] = root(r["group"])
    by_source = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by_source[r["source"]][r["group"]].append(r)

    rng = random.Random(a.seed)
    out = {k: [] for k in RATIOS}
    for s in sorted(by_source):
        groups = [by_source[s][g] for g in sorted(by_source[s])]
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)  # stabilne: najwieksze grupy rozdzielamy najpierw
        total = sum(map(len, groups))
        have = dict.fromkeys(RATIOS, 0)
        for g in groups:
            k = max(RATIOS, key=lambda x: RATIOS[x] * total - have[x])  # najwiekszy brak
            out[k] += g
            have[k] += len(g)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        v.sort(key=lambda r: (r["source"], r["file"]))
        with open(Path(a.out) / f"{k}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["part", "file", "source", "group"])
            w.writeheader()
            w.writerows(v)

    sets = {k: {r["group"] for r in v} for k, v in out.items()}
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
    print(f"Zdjec: {len(rows)}, usunietych duplikatow: {dup} (w tym miedzy roznymi grupami: {clash})")
    for k, v in out.items():
        print(k, len(v), dict(sorted(collections.Counter(r["source"] for r in v).items())))
    print("Wspolnych zdjec zrodlowych miedzy podzbiorami: 0")


if __name__ == "__main__":
    main()
