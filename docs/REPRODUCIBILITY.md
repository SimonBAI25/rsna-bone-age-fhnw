# Reproduzierbarkeit aus einem frischen Klon

Am 10. Dezember 2026 wurde die Code-Revision `d7d1050f98df63696ed2c1ddf140210bc4587cb9` in einem neuen Git-Klon mit einer neu installierten Linux-CPU-Umgebung geprüft. Der festgehaltene Paketstand verwendet Python `3.12.14`, PyTorch `2.15.0+cpu` und torchvision `0.29.2+cpu`. `pip check` bestätigte die Abhängigkeiten, und alle 14 automatisierten Tests bestanden. [Geprüfte Code-Revision](https://github.com/SimonBAI25/rsna-bone-age-fhnw/tree/d7d1050f98df63696ed2c1ddf140210bc4587cb9) · [CPU-Abhängigkeiten](../requirements-linux-cpu.txt) · [Prüfprotokoll](results/fresh_clone_reproduction.json)

| Prüfung | Beobachtung |
| --- | --- |
| Split-Reproduktion | Bytegleiche Split-CSV mit 8'827 Trainings-, 1'892 Validierungs- und 1'892 Testfällen |
| Median-Baseline | Gleicher Trainingsmedian von 132 Monaten und gleiche Validierungswerte von 32,74 Monaten MAE und 41,25 Monaten RMSE |
| CPU-Kurzlauf | Acht geprüfte Original-PNGs aus Kaggle-Version 2. Beide Netze verarbeiteten je vier Trainings- und Validierungsbilder, und beide Checkpoints reproduzierten nach dem Laden ihre Validierungsmetriken. |
| Modellwahl | Bytegleiche Auswahl aus vier Laufprotokollen und dem geprüften Vergleichsmanifest |
| Fehleranalyse | Bytegleiche CSVs mit 72 Gruppenzeilen und sechs Fallbeispielen aus den archivierten Testvorhersagen |

## CPU-Umgebung und Kurzprüfung wiederholen

Klon das [private Repository](https://github.com/SimonBAI25/rsna-bone-age-fhnw) und öffne den Projektordner. Die folgenden Befehle sind für Linux und Python 3.12. Für Windows nutze den [Setup-Guide](SETUP_GUIDE.md#windows-python-umgebung-wiederherstellen).

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-linux-cpu.txt
.venv/bin/python -m pip check
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.venv/matplotlib"
export TORCH_HOME="$PWD/.venv/torch"
.venv/bin/python -m unittest discover -s tests -v
```

Für die folgenden Aufrufe lege das vollständige Audit-Manifest `dataset_audit_full.json` und die geprüfte `RSNA_Colab_Stichprobe.zip` unter `artifacts/` ab. Für die Baseline verwende den Pfad zur Original-CSV aus dem [Setup-Guide](SETUP_GUIDE.md#lokalen-datenpfad-prüfen). Beim ersten Kurzlauf lädt torchvision die ImageNet-Gewichte für ResNet18. Seed `42` und die acht festen Bild-IDs stehen in den versionierten Konfigurationen. [Audit-Reproduktion](DATASET_AUDIT.md#prüfung-reproduzieren) · [Kurzlauf-Manifest](../configs/splits/rsna_v2_smoke.json) · [Trainingskonfiguration](../configs/training.toml)

```bash
.venv/bin/python -m src.data.split
.venv/bin/python -m src.training.smoke --device cpu \
  --sample-zip artifacts/RSNA_Colab_Stichprobe.zip \
  --output-dir artifacts/fresh-clone-smoke
.venv/bin/python -m src.evaluation.baseline
.venv/bin/python -m src.evaluation.error_analysis
cmp docs/results/test_subgroup_metrics.csv artifacts/error_analysis/subgroup_metrics.csv
cmp docs/results/test_residual_examples.csv artifacts/error_analysis/residual_examples.csv
```

Der Kurzlauf ist ein Funktionscheck auf vier Bildern je Split. Die vollständigen GPU-Läufe und die abschliessende Testevaluation sind separat dokumentiert. [Colab-Vergleichsläufe](EXPERIMENTS.md) · [Modellwahl reproduzieren](TEST_EVALUATION.md#modellwahl-reproduzieren) · [Testevaluation](TEST_EVALUATION.md)
