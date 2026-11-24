# SegFormer (MiT-B1): wyniki, osoba A

Dwa treningi, ta sama konfiguracja, różnią się tylko wagami startowymi. Jeden seed (42), 320 px, 20 epok, batch 16, podział po zdjęciach źródłowych (`kod/splits`).
Test liczony raz, na najlepszej epoce według IoU na walidacji.

| Wagi startowe | Najlepsza epoka | IoU val | IoU test | F1 test | Precision | Recall | Puste zdjęcia z fałszywym alarmem |
|---|---|---|---|---|---|---|---|
| ImageNet | 19 | 0,580 | **0,568** | 0,724 | 0,696 | 0,755 | 15 z 200 |
| od zera | 20 | 0,556 | **0,526** | 0,689 | 0,664 | 0,716 | 74 z 200 |

Różnica IoU na teście: 0,042. Bootstrap po 337 zdjęciach źródłowych testu: 95% przedział od 0,020 do 0,066.
To mówi, że różnica nie wynika z doboru zdjęć testowych. Nie mówi, jak zachowa się inny seed.

## Co widać
- Wagi z ImageNet są lepsze (hipoteza 1 potwierdzona dla SegFormera). Na walidacji wygrywają w każdej epoce.
- Największa różnica jest na zdjęciach bez pęknięć: od zera model zgłasza fałszywy alarm 5 razy częściej (74 wobec 15).
- Hipotezy 2 (SegFormer traci najwięcej) i 3 (U-Net najlepszy na cienkich pęknięciach) nie da się ocenić bez wyników kolegów.
- Wynik bardzo zależy od źródła: DeepCrack 0,73, CRACK500 0,66, Rissbilder 0,30, cracktree200 0,05.
- Wyjątek: na cracktree200 trening od zera jest lepszy (0,12 wobec 0,05). To tylko 31 zdjęć, więc nie wyciągamy z tego wniosku.

## Co nie działa
- Cienkie pęknięcia: model przesuwa linię o kilka pikseli. Na oko część masek Rissbilder też nie pokrywa się dokładnie z pęknięciem, ale tego nie zmierzyliśmy. Przy cienkich liniach taka różnica mocno obniża IoU.
- Fałszywe alarmy: fugi między płytami, cienie i roślinność przypominające pęknięcia (`predykcje_falszywe_alarmy.png`).
- Krzywa od zera na koniec jeszcze lekko rośnie (najlepsza jest ostatnia, 20. epoka), więc przy większej liczbie epok różnica mogłaby się zmienić.

## Pliki
- `tabela.csv`, `krzywe_iou.png`, `iou_wg_zrodla.png`: robi je `kod/wykresy.py` ze wszystkich skończonych treningów w `wyniki/`, więc po dołożeniu U-Neta i DeepLabV3+ wystarczy uruchomić ponownie.
- `predykcje_*.png` (dobre, typowe, złe, fałszywe alarmy): `kod/predykcje.py`. Zdjęcia wybiera stała reguła według IoU, nie człowiek. Białe = trafione, pomarańczowe = fałszywy alarm, niebieskie = przeoczone.
- `segformer_*/`: `log.csv` (epoki), `metrics.json` (także wyniki według źródeł), `best.pt` (wagi, nie idą do gita).

## Czas
Suma czasu treningu epok: 2,9 h (ImageNet) i 2,8 h (od zera), bez walidacji, przerwy na chłodzenie 0. Całość ok. 6 h 30 min na MacBooku Air M4. Czasów z innych komputerów nie porównujemy.
