#!/bin/bash
# Oba treningi SegFormera po kolei; przerwany trening wznawia sie sam (do 5 prob na konfiguracje).
cd "$(dirname "$0")" || exit 1
PY="../../Projekt grupowy 3/.venv/bin/python"
D="../Conglomerate Concrete Crack Detection/Conglomerate Concrete Crack Detection"
rc=0
for init in pretrained scratch; do
  ok=0
  for proba in 1 2 3 4 5; do
    "$PY" -u train.py --data "$D" --arch segformer --init "$init" --cooldown 20 && { ok=1; break; }
    echo "$(date +%T) blad ($init, proba $proba), ponawiam za 60 s"; sleep 60
  done
  [ $ok = 1 ] || { echo "$(date +%T) NIE UDALO SIE: $init"; rc=1; }
done
echo "$(date +%T) KONIEC CALOSCI rc=$rc"
exit $rc
