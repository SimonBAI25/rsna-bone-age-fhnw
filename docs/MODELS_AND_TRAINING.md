# Modelle und Training

Beide Netze schätzen pro Handröntgenbild einen skalaren Alterswert in Monaten. Sie verwenden die [fixierten Splits](DATASET_SPLIT.md), die [jeweilige Bildvorverarbeitung](DATA_PIPELINE.md#bildvorverarbeitung) und dieselben [Fehlerkennzahlen](BASELINE.md#kennzahlen).

## Eigenes CNN

Jeder Block kombiniert eine 3×3-Faltung mit Batch-Normalisierung, ReLU und 2×2-Max-Pooling. Die Faltungen starten mit lokalen Merkmalen wie Kanten und können diese in tieferen Blöcken kombinieren. Die Zahl der Kanäle wächst, während das Pooling Auflösung und Rechenaufwand senkt. Das abschliessende 2×2-Mittelwert-Pooling erhält grobe Ortsinformation bei kleiner Eingabe für den Regressionskopf. Das CNN hat **97'905 trainierbare Parameter**.

| Stufe | Tensorform ab einem Batch von B Bildern |
| --- | --- |
| Eingabe | B × 1 × 224 × 224 |
| Block 1 | B × 16 × 112 × 112 |
| Block 2 | B × 32 × 56 × 56 |
| Block 3 | B × 64 × 28 × 28 |
| Block 4 | B × 128 × 14 × 14 |
| Adaptives Pooling und Flatten | B × 128 × 2 × 2 → B × 512 |
| Linearer Regressionskopf | B × 1 → B |

## Vortrainiertes ResNet18

ResNet18 liefert eine kompakte Referenz für Transfer Learning. Der Backbone verwendet die torchvision-Gewichte `IMAGENET1K_V1`. Er erhält drei Kopien des Graustufenbilds mit ImageNet-Normalisierung. Der Klassifikationskopf wird durch eine lineare Schicht von 512 Merkmalen auf einen Alterswert ersetzt. Von **11'177'025 Parametern** sind **513** trainierbar. Der Backbone bleibt auch während des Trainings im Evaluationsmodus, damit seine Batch-Normalisierungsstatistiken eingefroren bleiben.

ImageNet-Gewichte können allgemeine Kanten- und Texturmerkmale liefern. ImageNet-Farbfotos unterscheiden sich jedoch von Handröntgenbildern, und die Reifezeichen des Knochens waren kein Trainingsziel von ImageNet. Den Nutzen des Transfers beurteilen wir über den gemeinsamen Modellvergleich. [Implementierung](../src/models/bone_age.py)

## Trainingsablauf und Loss

Beide Modelle starten mit Huber-Loss und einer Schwelle von **12 Monaten**. Bei kleinen Residuen steigt der Loss quadratisch. Ab der Schwelle steigt er linear weiter, wodurch grosse Residuen die Gradienten weniger stark bestimmen als beim quadratischen Fehler. Die Jahresschwelle dient als gemeinsamer Ausgangswert. Der **Validierungs-MAE** entscheidet über den besten Checkpoint und das frühe Stoppen.

Die [Trainingskonfiguration](../configs/training.toml) setzt Seed `42`, AdamW und fünf Epochen Geduld. Gerät, Batchgrösse, Loss, Optimizer, Augmentation und Geduld sind konfigurierbar. `early_stopping_patience = 0` deaktiviert das frühe Stoppen. Im Modus `auto` verwendet der Ablauf CUDA, wenn PyTorch eine CUDA-GPU erkennt.

## Geprüfter CPU-Kurzlauf

Beide Modelle verarbeiteten je einen Trainings- und Validierungsbatch mit **vier echten RSNA-Bildern**. Nach dem erneuten Laden reproduzierten beide Checkpoints die protokollierten Validierungsmetriken. Beim ResNet18 stimmten alle Backbone-Gewichte und Puffer weiterhin mit den vortrainierten Gewichten überein. Die Tests prüfen zusätzlich die Ausgabeform, Gradienten, Gewichtung des letzten Batches und frühes Stoppen. [Modelltests](../tests/test_models.py) · [Trainingstests](../tests/test_training.py)

Mit der CSV und den PNGs im [konfigurierten Datenordner](SETUP_GUIDE.md#lokalen-datenpfad-prüfen) lassen sich die Kurzläufe ausführen. Verwende pro Lauf ein neues Ausgabeverzeichnis. Unter Windows PowerShell ist der Interpreter `.\.venv\Scripts\python.exe`. Auf einem System mit schreibgeschütztem Heimverzeichnis kann `TORCH_HOME` auf einen schreibbaren Ordner wie `.venv/torch` gesetzt werden.

```bash
.venv/bin/python -m src.training.train --model cnn --smoke --run-dir runs/smoke-cnn
.venv/bin/python -m src.training.train --model resnet18 --smoke --run-dir runs/smoke-resnet18
.venv/bin/python -m unittest discover -s tests -v
```

`config.json` speichert die verwendeten Einstellungen, Versionen und Datenprüfsummen. `epochs.csv` protokolliert je Epoche Loss, MAE, RMSE, Fallzahlen und Laufzeit. `best.pt` enthält Modellgewichte und Optimizer-Zustand der Epoche mit dem tiefsten Validierungs-MAE. `summary.json` protokolliert die Gesamtlaufzeit und die Auswahl. `load_best_model` lädt `best.pt` zur Evaluation. [Trainingscode](../src/training/train.py)
