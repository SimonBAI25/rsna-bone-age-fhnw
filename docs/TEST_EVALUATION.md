# Abschliessende Testevaluation

## Modellwahl festschreiben

Sobald alle vier Validierungsläufe vorliegen, führe den folgenden Befehl im Repository aus. Er gleicht Laufkonfiguration, Quellrevision und Datenprüfsummen mit dem Versuchsplan und dem Vergleichspaket ab. Verwende dieselbe Projektversion auch für die zwei ausstehenden Varianten im Colab-Notebook. [Auswahlregel](EXPERIMENTS.md#auswahl-vor-der-testevaluation)

```bash
.venv/bin/python -m src.evaluation.baseline
.venv/bin/python -m src.evaluation.selection \
  --comparison-zip artifacts/vergleichsdaten/RSNA_Vergleich_01.zip \
  --reports docs/results/cnn-reference-3k2zgnys.json \
            docs/results/resnet18-reference-6skqv5yb.json \
            runs/cnn-learning-rate/experiment.json \
            runs/cnn-batch-size/experiment.json
```

Der erste Befehl erzeugt den Baseline-Bericht aus der Original-CSV. Der zweite legt `configs/final_selection.json` mit Run-IDs, Validierungswerten und Checkpoint-Prüfsummen an. Prüfe und versioniere die Datei vor der Testevaluation. Sichere die ausgewählten Ergebnis-ZIPs ausserhalb von Git. [Modellauswahl](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/17)

## Test ausführen

Entpacke `training/best.pt` aus dem ausgewählten CNN-ZIP und dem ResNet18-Referenz-ZIP in getrennte Ordner. Verwende deren Pfade im Befehl. Die Evaluation läuft standardmässig auf der CPU und benötigt den vollständigen [Datenaudit](DATASET_AUDIT.md). Sie liest die Testbilder aus dem fixierten Kaggle-Archiv. Falls der Download per Byte-Range scheitert, gib das lokale Originalarchiv mit `--archive PFAD_ZUM_ZIP` an.

```bash
.venv/bin/python -m src.evaluation.holdout \
  --cnn-checkpoint runs/cnn-selected/training/best.pt \
  --resnet18-checkpoint runs/resnet18-reference/training/best.pt \
  --output-dir artifacts/test_evaluation
```

Das Skript prüft die Checkpoints und PNG-Prüfsummen und verwendet für alle Modelle dieselben 1'892 Test-IDs ohne Augmentation. `metrics.json` enthält Fallzahl, MAE und RMSE in Monaten sowie die Checkpoint-Referenzen. `predictions.csv` enthält pro Bild das Label und die drei Vorhersagen für die Fehleranalyse. Sichere beide Dateien zusammen mit der versionierten Modellwahl. [Testevaluation](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/18)

## Funktionsprüfung

`python -m unittest discover -s tests -v` prüft unter anderem die Auswahlregel, die Sperre vor fehlender Auswahl, die Checkpoint-Prüfung und die Ausgabe beider Modelle anhand künstlicher Bilder. Die Testauswertung mit den echten Daten folgt nach der Modellwahl.
