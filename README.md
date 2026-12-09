# RSNA Bone Age

FHNW · BSc Business Artificial Intelligence · Deep Learning · Herbstsemester 2026

Wir untersuchen, wie gut Handröntgenbilder zur Schätzung des Knochenalters in Monaten geeignet sind. Das Projekt vergleicht eine Median-Baseline, ein eigenes CNN und ein ImageNet-vortrainiertes ResNet18. Der gemeinsame Massstab ist MAE in Monaten auf einer reproduzierbaren Datenaufteilung.

## Projektablage

| Gesucht | Hier findest du es |
| --- | --- |
| Projektplanung und Bewertungsnachweise | [Projektplan](docs/PROJECT_PLAN.md) · [Kanban-Board](https://github.com/users/SimonBAI25/projects/3/views/2) · [Arbeitsregeln](AGENTS.md) |
| Einrichtung | [Setup-Guide für Windows und Colab](docs/SETUP_GUIDE.md) |
| Originalbilder und Alterslabels | [Kaggle-Datensatz, Version 2](https://www.kaggle.com/datasets/kmader/rsna-bone-age/versions/2) · [Datenprüfung](docs/DATASET_AUDIT.md) · [Datensatzanalyse](docs/DATASET_EDA.md) |
| Bild-IDs für Training, Validierung und Test | [Split-Datei](configs/splits/rsna_v2.csv) · [Aufteilung erklärt](docs/DATASET_SPLIT.md) |
| Colab-Pakete für Training und Validierung | Lokal in `artifacts/vergleichsdaten/` · [ZIP-Erstellung und Upload](docs/EXPERIMENTS.md#daten-und-durchführung-in-colab) |
| Modelle, Ergebnisse und Testauswertung | [Modelle und Training](docs/MODELS_AND_TRAINING.md) · [Ergebnisse](docs/EXPERIMENTS.md#validierungsergebnisse) · [Laufprotokolle](docs/results/) · [Testevaluation](docs/TEST_EVALUATION.md) |

Die Colab-Pakete enthalten die Bilder und Labels für 8'827 Trainings- und 1'892 Validierungsbilder. Sichere die Colab-Ergebnis-ZIPs mit `training/best.pt` unter `runs/`. Bild-ZIPs und Gewichte bleiben ausserhalb von Git.

Die interne Fertigstellung ist am **17. Dezember 2026**. Die Moodle-Abgabe folgt am **18. Dezember 2026 um 12:00 Uhr (Europe/Zurich)**.
