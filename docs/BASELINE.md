# Median-Baseline und Fehlerkennzahlen

Die Baseline sagt für jedes Bild das Medianalter der Trainingslabels voraus. Der Median minimiert den absoluten Trainingsfehler unter den konstanten Vorhersagen. Er liefert einen Vergleichswert dafür, wie viel die Modelle aus den Bildern lernen. Alle Modelle werden auf denselben [fixierten Splits](DATASET_SPLIT.md) verglichen.

## Kennzahlen

- **MAE in Monaten** ist die Hauptmetrik. Er mittelt die absoluten Abweichungen und beantwortet direkt, wie viele Monate eine Vorhersage im Mittel vom Label abweicht.
- **RMSE in Monaten** zieht die Wurzel aus dem Mittel der quadrierten Abweichungen. Durch das Quadrieren beeinflussen grosse Fehler den RMSE stärker.

Bei absoluten Abweichungen von 0, 0, 0 und 20 Monaten ergeben sich `MAE = 20 / 4 = 5` und `RMSE = √(400 / 4) = 10` Monate. Dieser Fall und die Schätzung des Trainingsmedians sind in den [automatisierten Tests](../tests/test_baseline.py) abgedeckt.

## Validierungsergebnis

| Trainingsfälle | Validierungsfälle | Trainingsmedian | MAE | RMSE |
| ---: | ---: | ---: | ---: | ---: |
| 8'827 | 1'892 | 132 Monate | 32,74 Monate | 41,25 Monate |

Eine unabhängige Berechnung mit scikit-learn bestätigte beide Kennzahlen auf denselben IDs. Der interne Testsplit bleibt für die abschliessende Evaluation reserviert.

## Reproduktion

Der Aufruf benötigt die geprüfte CSV `boneage-training-dataset.csv` im [konfigurierten Datenordner](SETUP_GUIDE.md#lokalen-datenpfad-prüfen). Unter Windows verwende `.\.venv\Scripts\python.exe` als Interpreter.

```bash
.venv/bin/python -m src.evaluation.baseline
.venv/bin/python -m unittest discover -s tests -v
```

`artifacts/median_baseline_validation.json` protokolliert die ungerundeten Werte, Fallzahlen und SHA-256-Prüfsummen der Label- und Split-Dateien.
