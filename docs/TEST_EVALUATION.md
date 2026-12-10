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
  --cnn-checkpoint runs/cnn-selected/training/best.pt \
  --resnet18-checkpoint runs/resnet18-reference/training/best.pt \
  --output-dir artifacts/test_evaluation
```

Das Skript prüft die Checkpoints und PNG-Prüfsummen und verwendet für alle Modelle dieselben 1'892 Test-IDs ohne Augmentation. `metrics.json` enthält Fallzahl, MAE und RMSE in Monaten sowie die Checkpoint-Referenzen. `predictions.csv` enthält pro Bild das Label und die drei Vorhersagen für die Fehleranalyse. Sichere beide Dateien zusammen mit der versionierten Modellwahl. [Testevaluation](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/18)

## Funktionsprüfung

`python -m unittest discover -s tests -v` prüft unter anderem die Auswahlregel, die Sperre vor fehlender Auswahl, die Checkpoint-Prüfung und die Ausgabe beider Modelle anhand künstlicher Bilder. Die Testauswertung mit den echten Daten folgt nach der Modellwahl.
