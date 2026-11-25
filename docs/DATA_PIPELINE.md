# Bilddatenpipeline

Der PyTorch-DataLoader lädt PNGs anhand der [fixierten Split-IDs](DATASET_SPLIT.md). Pro Fall liefert er Bildtensor, Knochenalter in Monaten und Bild-ID. Nur der Trainingsloader mischt die Reihenfolge. Die Standardkonfiguration verwendet Seed `42`.

## Bildvorverarbeitung

Beide Pfade skalieren die längere Bildseite bilinear auf 224 Pixel. Schwarze Ränder ergänzen die kürzere Seite symmetrisch, bis der Tensor quadratisch ist. So bleiben das Seitenverhältnis und der vollständige Bildausschnitt erhalten. Die gemeinsame Auflösung dient als Startwert für den Modellvergleich. [Konfiguration](../configs/image_preprocessing.toml)

| Modellpfad | Bild pro Fall (C × H × W) | Normalisierung |
| --- | --- | --- |
| Eigenes CNN | 1 × 224 × 224 | Graustufenwerte in `[0, 1]` |
| ResNet18 | 3 × 224 × 224 | Graustufen auf drei Kanäle kopieren, dann mit ImageNet-Mittelwert und -Standardabweichung pro Kanal normalisieren |

## Geprüfter CPU-Batch

Die beiden Loader haben dieselben vier Validierungs-PNGs aus Kaggle-Version 2 geladen. Die Bildtensoren hatten `float32` und die erwartete Kanalzahl. Die Alterslabels waren `float32` mit Form `(4,)` und stimmten mit der CSV überein. Die Bild-IDs waren `int64` mit Form `(4,)` und stimmten mit den Split-IDs überein.

Im [konfigurierten Datenordner](SETUP_GUIDE.md#lokalen-datenpfad-prüfen) liegen die Kaggle-CSV und der unveränderte Unterordner `boneage-training-dataset/boneage-training-dataset/`. Die folgenden Befehle prüfen je einen Validierungsbatch. In Windows PowerShell verwende dafür `.\.venv\Scripts\python.exe` als Interpreter.

```bash
.venv/bin/python -m src.data.dataset --model cnn
.venv/bin/python -m src.data.dataset --model resnet18
```

## Augmentation im Training

Eine zufällige Rotation von **−5° bis +5°** simuliert kleine Unterschiede in der Positionierung. Ein Helligkeitsfaktor zwischen **0,95 und 1,05** simuliert leichte Unterschiede in der Bilddarstellung. Beide Werte werden unabhängig und gleichverteilt gezogen. Die Rotation erweitert zuerst die Bildfläche und skaliert danach auf die Zielgrösse, damit die Hand vollständig im Bildausschnitt bleibt. Das verändert die sichtbaren Randflächen und erfordert eine zusätzliche Interpolation.

Die [Konfiguration](../configs/image_preprocessing.toml) enthält Grenzen und den Standardschalter `enabled = false`. Die folgenden Aufrufe vergleichen denselben Trainingsbatch mit Seed `42`. In Python setzt `make_loader(..., augment=True)` die Option für den Trainingssplit. Validation und Test verwenden die feste Vorverarbeitung.

```bash
.venv/bin/python -m src.data.dataset --model cnn --split train --no-augment
.venv/bin/python -m src.data.dataset --model cnn --split train --augment
.venv/bin/python -m src.data.augmentation_preview
.venv/bin/python -m unittest discover -s tests -v
```

Die Vorschau `artifacts/augmentation_preview.png` zeigt für zwei Trainingsbilder die Vorverarbeitung ohne Augmentation und die Varianten an beiden konfigurierten Grenzen. Sie bleibt aufgrund der enthaltenen Röntgenbilder lokal. Der CPU-Batchtest bestätigte gleiche IDs und Alterslabels für beide Varianten. Die automatisierten Tests prüfen reproduzierbare Augmentation mit gleichem Seed und pixelgleiche Ergebnisse in Validation und Test mit synthetischen PNGs.
