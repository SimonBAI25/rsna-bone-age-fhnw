# Abschliessende Testevaluation

## Modellwahl reproduzieren

Die Modellwahl ist seit dem 10. Dezember 2026 versioniert. Der folgende Befehl reproduziert sie aus den vier Laufprotokollen, dem Vergleichspaket und der Median-Baseline. Für die Baseline braucht es die Original-CSV im konfigurierten Datenordner. [Auswahlregel](EXPERIMENTS.md#auswahl-vor-der-testevaluation) · [Festgeschriebene Auswahl](../configs/final_selection.json)

```bash
.venv/bin/python -m src.evaluation.baseline
.venv/bin/python -m src.evaluation.selection \
  --comparison-zip artifacts/vergleichsdaten/RSNA_Vergleich_01.zip \
  --reports docs/results/cnn-reference-3k2zgnys.json \
            docs/results/resnet18-reference-6skqv5yb.json \
            docs/results/cnn-learning-rate-ey0vtolu.json \
            docs/results/cnn-batch-size-nw7s2zo4.json \
  --output artifacts/final_selection_reproduced.json
cmp configs/final_selection.json artifacts/final_selection_reproduced.json
```

Der Vergleich prüft, ob die reproduzierte Datei mit der versionierten Auswahl übereinstimmt. [Modellauswahl](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/17)

## Test ausführen

Entpacke `training/best.pt` aus `cnn-batch-size-nw7s2zo4.zip` und `resnet18-reference-6skqv5yb.zip` in getrennte Ordner. Verwende deren Pfade im Befehl. Die Evaluation läuft standardmässig auf der CPU und benötigt den vollständigen [Datenaudit](DATASET_AUDIT.md). Sie liest die Testbilder aus dem fixierten Kaggle-Archiv. Falls der Download per Byte-Range scheitert, gib das lokale Originalarchiv mit `--archive PFAD_ZUM_ZIP` an.

```bash
.venv/bin/python -m src.evaluation.holdout \
  --cnn-checkpoint runs/cnn-batch-size-nw7s2zo4/training/best.pt \
  --resnet18-checkpoint runs/resnet18-reference-6skqv5yb/training/best.pt \
  --output-dir artifacts/test_evaluation
```

Das Skript prüft die Checkpoints und PNG-Prüfsummen und verwendet für alle Modelle dieselben 1'892 Test-IDs ohne Augmentation. `metrics.json` enthält Fallzahl, MAE und RMSE in Monaten sowie die Checkpoint-Referenzen. `predictions.csv` enthält pro Bild das Label und die drei Vorhersagen für die Fehleranalyse. Sichere beide Dateien zusammen mit der versionierten Modellwahl. [Testevaluation](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/18)

## Ergebnis auf dem Testsplit

Am 10. Dezember 2026 wurden die festgeschriebenen Modellstände auf denselben 1'892 Testbildern ausgewertet. Beide Checkpoints und alle Test-PNGs stimmten mit ihren hinterlegten SHA-256-Prüfsummen überein. Die Inferenz lief auf der CPU mit PyTorch `2.15.0+cpu` und torchvision `0.29.2+cpu`. [Modellwahl](../configs/final_selection.json) · [Messprotokoll](results/test_metrics.json)

| Modell | Testbilder | MAE (Monate) | RMSE (Monate) |
| --- | ---: | ---: | ---: |
| Trainingsmedian (132 Monate) | 1'892 | 32,90 | 41,44 |
| CNN mit Batchgrösse 16 | 1'892 | **16,17** | **20,63** |
| ResNet18 mit eingefrorenem Backbone | 1'892 | 23,17 | 28,52 |

Das CNN erzielte den tiefsten MAE und RMSE auf dem Testsplit. Sein MAE lag 16,73 Monate bzw. 50,8 % unter der Median-Baseline und 6,99 Monate unter ResNet18. [Einzelvorhersagen](results/test_predictions.csv) · [Fehleranalyse](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/19)

## Funktionsprüfung

Alle 14 automatisierten Tests bestanden mit `python -m unittest discover -s tests -v`. Der Kaggle-Abruf wurde für die Testbilder in mehrere parallele Gruppen aufgeteilt. Beim realen Lauf wurden danach die 1'892 exportierten IDs und Labels gegen Split und Audit abgeglichen. MAE und RMSE wurden unabhängig aus den Einzelvorhersagen nachgerechnet und stimmten mit dem Messprotokoll überein.
