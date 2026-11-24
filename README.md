# Segmentacja pęknięć betonu: porównanie 3 architektur

Projekt grupowy 4. Trzy architektury (U-Net, DeepLabV3+, SegFormer), każda w dwóch konfiguracjach, czyli 6 treningów.

- **Zbiór:** [Concrete Crack Conglomerate Dataset](https://data.lib.vt.edu/articles/dataset/Concrete_Crack_Conglomerate_Dataset/16625056) (licencja do sprawdzenia na stronie). Po usunięciu duplikatów 10 915 zdjęć.
- **Zadanie:** segmentacja semantyczna, 2 klasy (pęknięcie / tło).
- **Konfiguracja 1:** wagi startowe z ImageNet. **Konfiguracja 2:** trening od zera, reszta bez zmian.
- Plan i hipoteza: [kod/PLAN.md](kod/PLAN.md). Ustawienia wspólne: `CFG` w [kod/common.py](kod/common.py) (320 px, 20 epok, batch 16, seed 42).

## Status

| Model | Kto | Konfiguracja 1 (ImageNet) | Konfiguracja 2 (od zera) |
|---|---|---|---|
| SegFormer (MiT-B1) | Kuba | gotowe | gotowe |
| DeepLabV3+ (ResNet34) | Kolega 1 | do zrobienia | do zrobienia |
| U-Net (ResNet34) | Kolega 2 | do zrobienia | do zrobienia |

## Co wyszło (SegFormer)

| Wagi startowe | IoU val | IoU test | F1 test | Precision | Recall | Fałszywe alarmy na 200 pustych zdjęciach |
|---|---|---|---|---|---|---|
| ImageNet | 0,580 | **0,568** | 0,724 | 0,696 | 0,755 | 15 |
| od zera | 0,556 | **0,526** | 0,689 | 0,664 | 0,716 | 74 |

![IoU na walidacji](wyniki/krzywe_iou.png)

- Wagi z ImageNet dają o 0,042 wyższe IoU na teście (95% przedział 0,020 do 0,066, bootstrap po zdjęciach źródłowych). To jeden seed.
- Największa różnica jest na zdjęciach bez pęknięć: od zera model 5 razy częściej zgłasza fałszywy alarm.
- Wynik mocno zależy od źródła: DeepCrack 0,73, CRACK500 0,66, Rissbilder 0,30, cracktree200 0,05.
- **Co nie działa:** cienkie pęknięcia oraz fugi, cienie i roślinność brane za pęknięcia.
- Więcej: [wyniki/OPIS_SEGFORMER.md](wyniki/OPIS_SEGFORMER.md), rysunki w [wyniki/](wyniki).

## Kto co robi dalej

**Kuba**
- [x] wspólny kod, podział danych, repo
- [x] SegFormer x 2, wykresy i opis
- [ ] przesłać kolegom pliki `best.pt` (nie ma ich w gicie)

Od piątku Kuba nie ma już czasu, prezentację robią pozostałe dwie osoby.

**Kolega 1**
- [ ] próba na 100 zdjęciach, potem DeepLabV3+ x 2
- [ ] tabela i wykresy ze wszystkich 6 treningów (`python wykresy.py`)
- [ ] slajdy 1-3: problem i dane (źródło, licencja), plan eksperymentu, porównanie wyników

**Kolega 2**
- [ ] próba na 100 zdjęciach, potem U-Net x 2
- [ ] przykładowe predykcje i przypadki błędów (`python predykcje.py`)
- [ ] slajdy 4-5: predykcje, wnioski, złożenie całości
- [ ] dodatkowo, jeśli starczy czasu: drugi seed (`--seed 43`)

**Razem, przed treningami kolegów**
- [ ] zatwierdzić hipotezę i ustawienia z `kod/PLAN.md`. SegFormer trenował się przed tą zgodą, więc zmiana ustawień oznacza powtórzenie go.

## Jak uruchomić

Z folderu `kod`:

```bash
pip install -r requirements.txt
python train.py --data "<folder z Train i Test>" --arch deeplab --init pretrained --limit 100 --epochs 1
python train.py --data "<folder z Train i Test>" --arch deeplab --init pretrained
python train.py --data "<folder z Train i Test>" --arch deeplab --init scratch
```

- `--arch`: `unet`, `deeplab`, `segformer`. Na karcie NVIDIA najpierw PyTorch z CUDA z pytorch.org.
- Przerwany trening wznawia to samo polecenie.
- **Nie uruchamiać `make_split.py`**, podział jest w `kod/splits`.
- **Nie używać oryginalnego podziału Train/Test:** ok. 90% zdjęć testowych to wycinki zdjęć z Train. Własny podział tego unika (grupy odtworzone z nazw plików).
- U-Net i DeepLabV3+ nie były jeszcze uruchamiane tym kodem, stąd próba na 100 zdjęciach.
- Czasów z różnych komputerów nie porównujemy.
