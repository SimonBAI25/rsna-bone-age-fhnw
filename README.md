# RSNA Bone Age

FHNW · BSc Business Artificial Intelligence · Deep Learning · Herbstsemester 2026

Wir untersuchen, wie gut Handröntgenbilder zur Schätzung des Knochenalters in Monaten geeignet sind. Das Projekt vergleicht eine Median-Baseline, ein eigenes CNN und ein ImageNet-vortrainiertes ResNet18. Der gemeinsame Massstab ist MAE in Monaten auf einer reproduzierbaren Datenaufteilung.

## Projektablage

| Gesucht | Hier findest du es |
| --- | --- |
| Projektplanung und Bewertungsnachweise | [Projektplan](docs/PROJECT_PLAN.md) · [Kanban-Board](https://github.com/users/SimonBAI25/projects/3/views/2) · [Arbeitsregeln](AGENTS.md) |
| Projektbericht und Abgabe | [Abgabe-Notebook](notebooks/04_rsna_projektabgabe.ipynb) · [Wissenschaftlicher Bericht](docs/PROJECT_REPORT.md) · [Abgabecheckliste](docs/SUBMISSION_CHECKLIST.md) |
| Einrichtung und Reproduktion | [Setup-Guide für Windows und Colab](docs/SETUP_GUIDE.md) · [Verifizierter frischer Klon](docs/REPRODUCIBILITY.md) |
| Originalbilder und Alterslabels | [Kaggle-Datensatz, Version 2](https://www.kaggle.com/datasets/kmader/rsna-bone-age/versions/2) · [Datenprüfung](docs/DATASET_AUDIT.md) · [Datensatzanalyse](docs/DATASET_EDA.md) |
| Bild-IDs für Training, Validierung und Test | [Split-Datei](configs/splits/rsna_v2.csv) · [Aufteilung erklärt](docs/DATASET_SPLIT.md) |
| Colab-Pakete für Training und Validierung | [FHNW-Dateiablage](#fhnw-dateiablage) · [ZIP-Erstellung und Upload](docs/EXPERIMENTS.md#daten-und-durchführung-in-colab) |
| Modelle, Ergebnisse und Testauswertung | [Modelle und Training](docs/MODELS_AND_TRAINING.md) · [Ergebnisse](docs/EXPERIMENTS.md#validierungsergebnisse) · [Laufprotokolle](docs/results/) · [Testevaluation](docs/TEST_EVALUATION.md) · [Fehleranalyse](docs/ERROR_ANALYSIS.md) |

### FHNW-Dateiablage

Die Dateien für das Team liegen im FHNW-Ordner **Deep Learning → Projektunterlagen**. Öffne den Ordner über die FHNW-Freigabe mit deinem Hochschulkonto.

- **Trainings- und Validierungsbilder** findest du in `RSNA_Vergleich_01.zip` bis `RSNA_Vergleich_08.zip`. Wähle alle acht ZIPs gemeinsam im Colab-Notebook aus. Sie enthalten 8'827 Trainings- und 1'892 Validierungsbilder.
- **Colab-Notebook, Labels, Split-Datei, FHNW-Unterlagen und bisherige Laufprotokolle** findest du im Paket `RSNA_Projektunterlagen.zip`. Öffne nach dem Entpacken `START_HIER.md` für den Überblick. Das Vergleichsnotebook liegt unter `02_Colab/RSNA_Colab_Vergleich.ipynb`.
- **Ergebnis-ZIPs mit Modellgewichten** kannst du nach jedem Colab-Lauf im FHNW-Ordner unter `02_Colab/Ergebnis-ZIPs/` ablegen. Lokal kannst du sie unter `runs/` sichern. Bild-ZIPs und Gewichte bleiben ausserhalb von Git.

Die interne Fertigstellung ist am **17. Dezember 2026**. Die Moodle-Abgabe folgt am **18. Dezember 2026 um 12:00 Uhr (Europe/Zurich)**.
