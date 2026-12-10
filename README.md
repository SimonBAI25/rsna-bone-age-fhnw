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
| Colab-Pakete für Training und Validierung | [FHNW-Dateiablage und Dateiliste](#fhnw-dateiablage) · [Vergleichsnotebook](notebooks/03_colab_vergleich.ipynb) · [ZIP-Erstellung und Upload](docs/EXPERIMENTS.md#daten-und-durchführung-in-colab) |
| Modelle, Ergebnisse und Testauswertung | [Modelle und Training](docs/MODELS_AND_TRAINING.md) · [Ergebnisse](docs/EXPERIMENTS.md#validierungsergebnisse) · [Laufprotokolle](docs/results/) · [Testevaluation](docs/TEST_EVALUATION.md) · [Fehleranalyse](docs/ERROR_ANALYSIS.md) |

### Zugriff auf Daten und Projektdateien

- **Projektdateien auf GitHub.** Das [Abgabe-Notebook](notebooks/04_rsna_projektabgabe.ipynb), der [Quellcode](src/), die [Split-IDs](configs/splits/rsna_v2.csv) sowie die [Laufprotokolle und Testergebnisse](docs/results/) sind versioniert. Zum Öffnen ist Zugriff auf das private Repository erforderlich.
- **Originaldaten auf Kaggle.** Bilder und Label-CSV stammen aus [RSNA Bone Age, Version 2](https://www.kaggle.com/datasets/kmader/rsna-bone-age/versions/2). Die vorbereiteten Colab-Datenpakete `RSNA_Vergleich_01.zip` bis `RSNA_Vergleich_08.zip` können anhand des [Datenaudits](docs/DATASET_AUDIT.md#prüfung-reproduzieren) und der [Anleitung zur ZIP-Erstellung](docs/EXPERIMENTS.md#daten-und-durchführung-in-colab) nachgebaut werden.
- **Abgabe über Moodle.** Das Jupyter-Notebook kann mit seinen gespeicherten Ergebnissen direkt hochgeladen werden. Die [Abgabecheckliste](docs/SUBMISSION_CHECKLIST.md) beschreibt die Abgabe und die optionale Beilage für die erneute Ausführung.

### FHNW-Dateiablage

Der vorgesehene Teamordner ist **Deep Learning → Projektunterlagen**. Der direkte FHNW-Freigabelink steht noch aus.

Für den Colab-Vergleich benötigt ihr `RSNA_Vergleich_01.zip` bis `RSNA_Vergleich_08.zip`. Die acht Teile wurden gemeinsam mit der Projektpipeline geprüft. Sie enthalten 8’827 Trainings- und 1’892 Validierungsbilder. Wählt sie in der Upload-Zelle des [Colab-Vergleichsnotebooks](notebooks/03_colab_vergleich.ipynb) gemeinsam aus. Bilder, Daten-ZIPs und Modellgewichte werden ausserhalb von Git verwaltet. [Colab-Anleitung](docs/EXPERIMENTS.md#ergänzender-augmentationsversuch)

Die interne Fertigstellung ist am **17. Dezember 2026**. Die Moodle-Abgabe folgt am **18. Dezember 2026 um 12:00 Uhr (Europe/Zurich)**.
