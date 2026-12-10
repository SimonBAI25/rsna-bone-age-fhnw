# Fehleranalyse auf dem Testsplit

Die Analyse verwendet die 1'892 festgeschriebenen Testvorhersagen des CNN `cnn-batch-size-nw7s2zo4`, der ResNet18-Referenz `resnet18-reference-6skqv5yb` und des Trainingsmedians. Ein Residuum ist **Vorhersage minus Knochenalter laut Label** in Monaten. Positive Werte bedeuten eine Überschätzung. [Testbericht](TEST_EVALUATION.md#ergebnis-auf-dem-testsplit) · [Einzelvorhersagen](results/test_predictions.csv)

## Fehlermuster

![Residuen gegen Knochenalter und Histogramme für Trainingsmedian, CNN und ResNet18](figures/test_residuals.png)

Das mittlere Residuum beträgt beim CNN **+7,05 Monate** und bei ResNet18 **+1,12 Monate**. Beim CNN fällt der mittlere absolute Fehler tiefer aus. Beide Modelle überschätzen die jüngsten Altersbänder im Mittel und unterschätzen die ältesten. Beim CNN betragen die mittleren Residuen **+47,57 Monate** im jüngsten Band und **−32,17 Monate** im ältesten Band. Der Trainingsmedian ist von 108 bis unter 144 Monaten am genauesten, weil viele Labels nahe an seiner konstanten Vorhersage von 132 Monaten liegen. [Gruppenwerte](results/test_subgroup_metrics.csv)

## Auffällige Fälle

Für jedes Bildmodell wurden die grösste Über- und Unterschätzung und der untere mittlere Fall nach absolutem Fehler gewählt. Bei Gleichstand entscheidet die kleinere Bild-ID. Die reproduzierbare Montage zeigt die sechs Aufnahmen mit Label, Vorhersage und Residuum.

| Modell | Auswahl | Bild-ID | Label (Monate) | Vorhersage (Monate) | Residuum (Monate) |
| --- | --- | ---: | ---: | ---: | ---: |
| CNN | Grösste Überschätzung | 4017 | 24 | 107,21 | +83,21 |
| CNN | Grösste Unterschätzung | 14343 | 204 | 125,85 | −78,15 |
| CNN | Referenzfall | 11729 | 69 | 82,34 | +13,34 |
| ResNet18 | Grösste Überschätzung | 2808 | 9 | 100,53 | +91,53 |
| ResNet18 | Grösste Unterschätzung | 3889 | 204 | 107,48 | −96,52 |
| ResNet18 | Referenzfall | 8510 | 84 | 104,43 | +20,43 |

Die stark überschätzten Aufnahmen 4017 und 2808 wirken im Vergleich mit den Referenzfällen kontrastarm. Bei 14343 überlagert ein helles längliches Objekt Handgelenk und Mittelhand. Bei 3889 nimmt die Hand einen kleineren Teil der Aufnahme ein und steht leicht schräg. Solche Bildmerkmale könnten die Erkennbarkeit anatomischer Details beeinflussen. Die Häufung mittlerer Alterswerte in den Trainingsdaten kann zur Tendenz zur Mitte beitragen. Die Fallbeispiele zeigen mögliche Einflüsse, deren Beiträge sich aus dieser Analyse nicht bestimmen lassen. Für eine klinische Übertragung wären eine externe Validierung an unabhängigen Aufnahmen und eine Prüfung der Referenzlabels erforderlich. [Datensatzanalyse](DATASET_EDA.md) · [Exakte Fallwerte](results/test_residual_examples.csv)

## Untergruppen

![MAE nach festen 36-Monats-Bändern und der CSV-Variable male mit Fallzahlen](figures/test_group_mae.png)

Die Auswertung verwendet die 36-Monats-Bänder aus dem Split. Die Untergrenze zählt zum Band, die Obergrenze zum nächsten. `male=True` kennzeichnet im Datensatz männlich erfasste Fälle, `male=False` die andere erfasste Gruppe. Der CSV-Export enthält je Gruppe Fallzahl, MAE, RMSE und das mittlere Residuum für alle drei Modelle sowie die Schnittmengen aus Alter und `male`. [Split-Definition](DATASET_SPLIT.md) · [Vollständige Gruppenmetriken](results/test_subgroup_metrics.csv)

| CSV-Variable | Fälle | CNN-MAE (Monate) | ResNet18-MAE (Monate) |
| --- | ---: | ---: | ---: |
| `male=False` | 867 | 19,39 | 22,70 |
| `male=True` | 1'025 | 13,45 | 23,56 |

Die beiden Gruppen unterscheiden sich im medianen Knochenalter (120 bzw. 150 Monate). Beim CNN bleibt ein Unterschied auch innerhalb einzelner Bänder sichtbar, etwa von 108 bis unter 144 Monaten mit 17,17 bzw. 11,71 Monaten MAE bei 247 bzw. 251 Fällen. Die Werte beschreiben den beobachteten Testsplit und erlauben keine Ursachen- oder Fairnessaussage. Im ältesten Band liegen insgesamt 14 Fälle vor, davon drei mit `male=False`. Deren Kennzahlen können durch einzelne Fehler stark beeinflusst werden. [Vollständige Gruppenmetriken](results/test_subgroup_metrics.csv)

## Reproduktion

Für die Bilder muss das [Audit-Manifest](DATASET_AUDIT.md) unter `artifacts/dataset_audit_full.json` liegen. Für Grad-CAM zusätzlich `training/best.pt` aus dem Ergebnis-ZIP von `cnn-batch-size-nw7s2zo4` entpacken. Beispiel für Windows mit lokalem Kaggle-Archiv und entpacktem Lauf unter `runs/`:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.error_analysis --archive data/raw/rsna-bone-age.zip --cnn-checkpoint runs/cnn-batch-size-nw7s2zo4/training/best.pt
```

Dieser Aufruf erzeugt die sechs Bildbeispiele und zusätzlich `artifacts/error_analysis/cnn_gradcam.png`. Er prüft die Checkpoint-Prüfsumme und vergleicht jede CNN-Prognose mit dem archivierten Wert (Toleranz 0,001 Monate). Oben steht jeweils die Modelleingabe, unten die Überlagerung. Die Werte sind pro Bild auf das jeweilige Maximum normiert. Farbintensitäten sind deshalb nur innerhalb eines Bilds vergleichbar. Bei fehlender positiver Aktivierung bleibt die Aufnahme ohne Farbüberlagerung.

Für die Auswertung ohne Grad-CAM unter Linux:

```bash
.venv/bin/python -m src.evaluation.error_analysis
.venv/bin/python -m src.evaluation.error_analysis --examples
```

Beide Aufrufe speichern die CSVs und Diagramme in `artifacts/error_analysis/`. `--examples` prüft zusätzlich die Originalbilder gegen das Datenaudit und erstellt dort `residual_examples.png`. Die fertige Montage liegt in der privaten Projektablage unter `05_Fehleranalyse/Fallbeispiele.png`. Bei einem lokalen Kaggle-Archiv kann dessen Pfad über `--archive` angegeben werden. [Auswertungscode](../src/evaluation/error_analysis.py)
