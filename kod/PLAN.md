# Plan eksperymentu (zapisany przed treningami, 23.11.2026)

Zadanie: segmentacja semantyczna pęknięć betonu (2 klasy: pęknięcie / tło).
Zbiór: Concrete Crack Conglomerate Dataset, https://data.lib.vt.edu/articles/dataset/Concrete_Crack_Conglomerate_Dataset/16625056 (licencję sprawdzić na stronie).

## Konfiguracja 1 (wspólna, wagi z ImageNet)
Modele: U-Net (ResNet34), DeepLabV3+ (ResNet34), SegFormer (MiT-B1).
Warunki: patrz `common.py`, CFG (320 px, 20 epok, batch 16, seed 42, AdamW 2e-4, BCE + Dice).
Podział: `splits/`, 70/15/15 po zdjęciach źródłowych (w oryginalnym Train/Test wycinki tych samych zdjęć są po obu stronach).
Hiperparametry są wspólne. To kompromis: nie są strojone osobno pod żadną architekturę, co opisujemy w prezentacji.
Najlepsza epoka wybierana jest po IoU na val, test liczony raz.

## Konfiguracja 2 (jedna zmiana)
Te same warunki, ale wagi startowe losowe zamiast ImageNet.

## Hipoteza (szkic osoby A, do zatwierdzenia przez grupę)
1. Wagi z ImageNet dadzą wyższe IoU w każdej z trzech architektur.
2. Największa strata bez pretreningu będzie w SegFormerze, bo transformer ma słabsze wbudowane założenia o obrazie i potrzebuje więcej danych.
3. U-Net najlepiej zachowa cienkie pęknięcia dzięki połączeniom skrótowym o pełnej rozdzielczości.

## Ograniczenia, o których mówimy
Jeden seed na trening, różny sprzęt (czasów nie porównujemy), maski JPG z rozmytymi krawędziami, grupowanie zdjęć odtworzone z nazw plików.
