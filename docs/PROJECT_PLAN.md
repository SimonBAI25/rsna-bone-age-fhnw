# Projektplan für RSNA Bone Age

FHNW · BSc Business Artificial Intelligence · Deep Learning · Herbstsemester 2026

**Interne Fertigstellung** Donnerstag, 17. Dezember 2026

**Verbindliche Moodle-Abgabe** Freitag, 18. Dezember 2026, 12:00 Uhr (Europe/Zurich)

Der Projektplan hält die vereinbarten Ziele und den angelegten Backlog fest. Das Team pflegt aktuelle Zuständigkeiten, Akzeptanzkriterien und Status in den verlinkten Issues. [Privates Kanban-Board](https://github.com/users/SimonBAI25/projects/3/views/2) · [Issues](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues) · [Moodle-Kurs](https://moodle.fhnw.ch/course/view.php?id=69210)

## Zusammenarbeit im Team

Simon Manger, Thomas Bartels und Berivan Brand haben gemeinsam am Projekt gearbeitet. Wir haben uns nach dem Deep-Learning-Unterricht vor Ort getroffen, unsere Zwischenstände besprochen und Arbeitsschritte und Ergebnisse gegenseitig geprüft. Alle drei Teammitglieder haben zur Projektarbeit beigetragen.

## Forschungsfrage und Versuchsdesign

Wie gut können ein eigenes CNN und ein vortrainiertes ResNet18 das Knochenalter aus Handröntgenbildern schätzen? Der Vergleich verwendet einen konstanten Median aus den Trainingslabels als Referenz und dieselbe gespeicherte 70/15/15-Aufteilung für alle Modelle. Die Hauptmetrik ist der mittlere absolute Fehler (MAE) in Monaten. RMSE ergänzt den Vergleich. [Feste Datenaufteilung](DATASET_SPLIT.md)

Das bestehende Modell für die Bewertung ist ImageNet-ResNet18 mit Regressionskopf. Der erste Vergleich verwendet einen eingefrorenen Backbone. Der Trainingsmedian dient als zusätzliche Referenz. Die Parameterstudie prüft auf der Validierung zwei einzeln variierte Faktoren mit gemeinsamer Referenz, beispielsweise Lernrate und Batchgrösse. Fine-Tuning und Explainability sind optionale Vertiefungen. Checkpoints und Kandidaten werden vor der abschliessenden Testevaluation aus der Validierung ausgewählt.

Für `kmader/rsna-bone-age/versions/2` wurden 12'611 eindeutige Bild-Label-Paare im Trainingsbestand vollständig geprüft. Der Datenbericht dokumentiert den CSV-PNG-Abgleich, die Ausschlussregeln und die Dekodierung. Die explorative Analyse zeigt Altersverteilung, Untergruppen und Bildabmessungen. [Datenprüfung](DATASET_AUDIT.md) · [Explorative Analyse](DATASET_EDA.md) · [Setup-Guide](SETUP_GUIDE.md) · [Datensatz](https://www.kaggle.com/datasets/kmader/rsna-bone-age)

## Nachweise für das FHNW-Bewertungsraster

Das Bewertungsraster für Deep Learning HS 2026 umfasst **100 reguläre Punkte** und **5 optionale Bonuspunkte**. Für die Regression stellen Altersintervalle die Verteilung dar, die das Raster als Klassenverteilung bezeichnet. Die Fehleranalyse verwendet vorzeichenbehaftete Abweichungen in Monaten. Der Bericht verlinkt pro Kriterium die passende Grafik, Tabelle oder Code-Stelle. [Projektbericht](PROJECT_REPORT.md) · [Abgabecheckliste](SUBMISSION_CHECKLIST.md) · [Abgabereview](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/24)

| Kriterium | Punkte | Geplanter Nachweis | Issues |
| --- | --- | --- | --- |
| Datensatzanalyse | 15 | Altersverteilung und Altersintervalle visualisieren, Untergruppen zählen und Imbalancen mit ihren Folgen für die Regression diskutieren. [Nachweis](DATASET_EDA.md) | [#4](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/4), [#5](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/5) |
| Datenaufbereitung und Splitting | 10 | Split-Anteile, Seed und Alters-Strata begründen, Untergruppen je Split ausweisen und auf Überschneidungen prüfen. [Aufteilung](DATASET_SPLIT.md) · [Bildvorverarbeitung](DATA_PIPELINE.md) | [#6](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/6), [#7](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/7) |
| Wahl und Begründung der Metriken | 10 | MAE in Monaten als direkt interpretierbare Hauptmetrik begründen und RMSE zur stärkeren Gewichtung grosser Fehler ergänzen. [Nachweis mit Handrechnung](BASELINE.md#kennzahlen) | [#9](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/9), [#18](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/18) |
| Data Augmentation | 10 | Anatomisch plausible Transformationen begründen, in Code umsetzen und anhand von Vorher-nachher-Beispielen prüfen. [Nachweis mit Reproduktionsbefehlen](DATA_PIPELINE.md#augmentation-im-training) | [#8](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/8) |
| Lossfunktion | 5 | Regressionsloss und seine Gewichtung grosser Fehler für das gemeinsame Versuchsdesign begründen. [Huber-Loss](MODELS_AND_TRAINING.md#trainingsablauf-und-loss) | [#10](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/10) |
| Bestehendes Modell | 10 | Einsatz von ImageNet-ResNet18, Übertragbarkeit auf Röntgenbilder und den zunächst eingefrorenen Backbone begründen. [Vortrainiertes ResNet18](MODELS_AND_TRAINING.md#vortrainiertes-resnet18) | [#12](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/12) |
| Eigenes Modelldesign | 15 | CNN mit Architekturübersicht, Tensorformen, Parameterzahl und nachvollziehbaren Designentscheidungen dokumentieren. [CNN-Architektur](MODELS_AND_TRAINING.md#eigenes-cnn) | [#11](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/11) |
| Performanceanalyse und Vergleich | 10 | Beide Netze mit der Median-Referenz anhand von MAE und RMSE vergleichen und die Trainingskurven interpretieren. [Versuchsplan](EXPERIMENTS.md) · [Median-Referenz](BASELINE.md#validierungsergebnis) · [Testevaluation](TEST_EVALUATION.md) | [#9](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/9), [#14](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/14), [#17](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/17), [#18](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/18) |
| Parameterstudien und Experimente | 10 | Zwei kontrollierte Variationen mit gemeinsamer CNN-Referenz und jeweils einem veränderten Faktor auswerten. [Hypothesen und Einstellungen](EXPERIMENTS.md) | [#15](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/15) |
| Fehleranalyse | 5 | Residuen, sechs Röntgenbeispiele und Unterschiede nach Alter und erfasster Geschlechtsvariable auswerten. [Fehleranalyse und Fallauswahl](ERROR_ANALYSIS.md) | [#19](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/19), [#20](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/20) |
| Explainability | 5 Bonus | Optional Grad-CAM oder Saliency mit Beispielen, Reproduktionsangaben und methodischen Grenzen | [#21](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/21) |

## Meilensteine

Die Zwischentermine bis zum 17. Dezember dienen der Teamplanung. Alle Termine beziehen sich auf Europe/Zurich. Die offizielle Abgabeuhrzeit steht auch im Abgabe-Issue und in der Beschreibung des letzten GitHub-Meilensteins.

| Meilenstein | Termin |
| --- | --- |
| [Projektgrundlage](https://github.com/SimonBAI25/rsna-bone-age-fhnw/milestone/1) | 27.11.2026 |
| [Daten und Splits](https://github.com/SimonBAI25/rsna-bone-age-fhnw/milestone/2) | 30.11.2026 |
| [Baseline und Modelle](https://github.com/SimonBAI25/rsna-bone-age-fhnw/milestone/3) | 04.12.2026 |
| [Training und Parameterstudie](https://github.com/SimonBAI25/rsna-bone-age-fhnw/milestone/4) | 09.12.2026 |
| [Test und Fehleranalyse](https://github.com/SimonBAI25/rsna-bone-age-fhnw/milestone/5) | 12.12.2026 |
| [Interne Fertigstellung](https://github.com/SimonBAI25/rsna-bone-age-fhnw/milestone/6) | 17.12.2026 |
| [Moodle-Abgabe](https://github.com/SimonBAI25/rsna-bone-age-fhnw/milestone/7) | 18.12.2026 · 12:00 Uhr |

## Arbeitspakete

**P0** Pflicht für die Abgabe · **P1** wichtig für Durchführung und Aussagekraft · **P2** optionale Vertiefung

Im Board verwendet das Team **Backlog → To Do → In Progress → Review → Done**. Vor dem Verschieben nach Done prüft es die Akzeptanzkriterien und verlinkt die zugehörige Umsetzung mit Tests oder Messnachweisen.

| Issue | Aufgabe | Priorität | Fällig | Blockiert durch |
| --- | --- | --- | --- | --- |
| [#1](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/1) | Verifizierte Arbeitsumgebungen und Zugriffe dokumentieren | P1 | 26.11.2026 | – |
| [#3](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/3) | Projektgerüst und sichere Datenpfade vorbereiten | P0 | 27.11.2026 | – |
| [#4](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/4) | Kaggle-Version 2 bereitstellen und Labels mit PNGs abgleichen | P0 | 28.11.2026 | [#3](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/3) |
| [#5](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/5) | Altersverteilung, Bildformate und Untergruppen analysieren | P0 | 29.11.2026 | [#4](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/4) |
| [#6](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/6) | Feste Train-, Validation- und Test-Splits erzeugen | P0 | 29.11.2026 | [#4](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/4) |
| [#7](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/7) | PyTorch Dataset, DataLoader und Bildvorverarbeitung erstellen | P0 | 30.11.2026 | [#6](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/6) |
| [#8](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/8) | Plausible Bildaugmentation im Training testen | P0 | 30.11.2026 | [#7](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/7) |
| [#9](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/9) | Median-Baseline und Regressionsmetriken implementieren | P0 | 01.12.2026 | [#6](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/6) |
| [#10](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/10) | Trainingsschleife mit Loss, Checkpoints und CSV-Log umsetzen | P0 | 02.12.2026 | [#7](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/7), [#9](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/9) |
| [#11](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/11) | Eigenes CNN für die Knochenalterregression entwickeln | P0 | 03.12.2026 | [#10](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/10) |
| [#12](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/12) | ImageNet-ResNet18 mit Regressionskopf einbinden | P0 | 04.12.2026 | [#10](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/10) |
| [#13](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/13) | Colab mit Datensatz und beiden Modellpfaden kurz testen | P1 | 05.12.2026 | [#8](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/8), [#11](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/11), [#12](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/12) |
| [#14](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/14) | Vergleichsläufe für CNN und ResNet18 protokollieren | P0 | 07.12.2026 | [#13](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/13) |
| [#15](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/15) | Kontrollierte Parameterstudie auf Validation durchführen | P0 | 09.12.2026 | [#14](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/14) |
| [#16](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/16) | Teilweises Fine-Tuning von ResNet18 vergleichen | P2 | 09.12.2026 | [#14](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/14) |
| [#17](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/17) | Validation-Ergebnisse vergleichen und Modellwahl festschreiben | P0 | 10.12.2026 | [#15](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/15) |
| [#18](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/18) | Finale Testevaluation der festgelegten Modellvarianten ausführen | P0 | 11.12.2026 | [#17](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/17) |
| [#19](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/19) | Residuen und auffällige Einzelfehler analysieren | P0 | 12.12.2026 | [#18](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/18) |
| [#20](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/20) | Fehler nach Alter und erfasster Geschlechtsvariable vergleichen | P1 | 12.12.2026 | [#18](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/18) |
| [#21](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/21) | Optionale Explainability mit Grad-CAM oder Saliency prüfen | P2 | 12.12.2026 | [#17](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/17) |
| [#22](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/22) | Wissenschaftlichen Bericht und Abgabegrafiken fertigstellen | P0 | 15.12.2026 | [#5](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/5), [#19](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/19), [#20](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/20) |
| [#23](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/23) | Reproduzierbarkeit in einer frischen Umgebung verifizieren | P0 | 16.12.2026 | [#1](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/1), [#18](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/18) |
| [#24](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/24) | Abgabepaket im Team prüfen und intern freigeben | P0 | 17.12.2026 | [#22](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/22), [#23](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/23) |
| [#25](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/25) | Freigegebenes Projekt in Moodle abgeben und Eingang prüfen | P0 | 18.12.2026 · 12:00 Uhr | [#24](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/24) |

## Projektstruktur

| Pfad | Zweck |
| --- | --- |
| [README.md](../README.md) | Einstieg, Ziele und zentrale Links |
| [AGENTS.md](../AGENTS.md) | Arbeitsregeln für Codex und Zusammenarbeit |
| [docs/SETUP_GUIDE.md](SETUP_GUIDE.md) | Geprüfte Installationen, Zugriffe und Wiederherstellung |
| `docs/` | Projektplan, Methodik, Bericht und Abgabecheckliste |
| [`configs/`](../configs/) | Feste Split-IDs und später Experimentkonfigurationen |
| [`notebooks/`](../notebooks/) | Explorative Analyse, später auch GPU-Ausführung und Auswertungen |
| [`src/data/paths.py`](../src/data/paths.py) | Gemeinsame Konfiguration des Datenpfads |
| `src/data/`, `src/models/`, `src/training/`, `src/evaluation/` | Modulare Struktur für die folgenden Arbeitspakete |
| `tests/` | Geplante Tests für Splits, Datenpipeline, Metriken und Modelle |
| [`data/`, `runs/`, `checkpoints/`, `artifacts/`](../.gitignore) | Lokale Daten und Laufartefakte ausserhalb der Git-Versionierung |

Für die Datenpipeline ist `data/raw/` der lokale Standardpfad. `RSNA_DATA_DIR` kann den Pfad überschreiben, etwa für ein anderes Laufwerk oder die Colab-Laufzeit. Befehle zur Prüfung des Pfads stehen im [Setup-Guide](SETUP_GUIDE.md#lokalen-datenpfad-prüfen). Zugangsdaten bleiben in der jeweiligen Umgebung.

## Planungspunkte für das Team

- Moodle führt die verbindlichen Dateiformate und Bestandteile. Prüft sie früh und legt die Person fest, die den Upload kontrolliert. [#25](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/25)
- Prüft die Datenqualität und speichert disjunkte Split-IDs vor dem Modellvergleich. Verwendet bestätigte Gruppen-IDs oder Duplikatbefunde nur bei ausreichender Datengrundlage. [#4](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/4) · [#6](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/6)
- Colab hat den CUDA-Tensortest auf einer Tesla T4 bestanden. Das Notebook für den Kurzlauf prüft Datenzugriff, beide Modelle und ihre Checkpoints. [Kurzlauf und Sicherung](SETUP_GUIDE.md#kurzlauf-mit-beiden-modellen) · [#13](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/13)
- Verwendet die Tage nach der Parameterstudie für Modellauswahl, Fehleranalyse und Reproduktion. Die finale Freigabe am 17. Dezember schafft Zeit für den Moodle-Upload am 18. Dezember. [#15](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/15) · [#23](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/23) · [#24](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/24)
