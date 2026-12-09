# Vergleichsläufe und Parameterstudie

Die vier Läufe verwenden die fixierten **8'827 Trainingsbilder** und **1'892 Validierungsbilder** aus Kaggle-Version 2. Die Median-Baseline liegt auf dieser Validierung bei **32,74 Monaten MAE**. Alle Netze verwenden Huber-Loss mit einer Schwelle von 12 Monaten, AdamW und Seed `42`. Pro Lauf sind höchstens 20 Epochen vorgesehen, mit fünf Epochen Geduld beim Early Stopping nach Validierungs-MAE. Die Referenzen verwenden Lernrate `0.001` und Batchgrösse `32`. [Baseline](BASELINE.md) · [Trainingskonfiguration](../configs/training.toml)

| Lauf | Modell | Abweichung von der Referenz | Vorab-Hypothese |
| --- | --- | --- | --- |
| `cnn-reference` | Eigenes CNN | Gemeinsame Einstellungen | Referenz für beide Varianten |
| `resnet18-reference` | ResNet18, ImageNet-Backbone eingefroren | Modellarchitektur und zugehörige Normalisierung | Transfermerkmale können die Validierung verbessern |
| `cnn-learning-rate` | Eigenes CNN | Lernrate `0.0003` | Kleinere Schritte können die Validierung stabilisieren und die Konvergenz verlangsamen |
| `cnn-batch-size` | Eigenes CNN | Batchgrösse `16` | Mehr Updates pro Epoche können die Validierung beeinflussen und die Laufzeit erhöhen |

## Daten und Durchführung in Colab

Das vorbereitete ZIP enthält die vollständigen Train- und Validierungssplits und die Original-CSV. Jede PNG wurde vor der Grössenänderung mit dem Audit abgeglichen. Die Daten sind verlustfrei **nach dem bestehenden Resize auf 224 Pixel an der längeren Seite und vor Padding und Normalisierung** gespeichert. Dadurch reduzieren sich Transfer und Dekodieraufwand bei gleichen Eingabetensoren. Die geschützten Testbilder gehören nicht zum Paket. [Datenaudit](DATASET_AUDIT.md) · [Datenpipeline](DATA_PIPELINE.md)

Mit dem vollständigen Audit-Manifest lassen sich die Daten-ZIPs mit `python -m src.data.comparison_data --output-dir artifacts/vergleichsdaten` neu erstellen. Die Datenzelle akzeptiert das zusammengefasste ZIP oder sämtliche Teile gemeinsam.

1. Öffne das [Vergleichsnotebook](../notebooks/03_colab_vergleich.ipynb) mit **T4 GPU** und führe die Vorbereitung aus.
2. Führe die Datenzelle aus und wähle das vorbereitete Daten-ZIP. Der Prüfschritt gleicht die Bild-IDs und alle PNG-Prüfsummen ab.
3. Starte zunächst `cnn-reference` und `resnet18-reference`. Führe danach die beiden CNN-Varianten aus. Lade das Ergebnis-ZIP jeweils vor dem Beenden der Sitzung herunter.

Wenn Colab eine neue Laufzeit zuweist, führe Vorbereitung und Daten-Upload erneut aus. In einer laufenden Sitzung steht der einmal geprüfte Datenordner für alle Läufe bereit.

Das Ergebnis-ZIP enthält die Run-ID, Datenprüfsumme und Einstellungen, das Epochenprotokoll mit MAE, RMSE und Laufzeiten, die Lernkurven und den besten Checkpoint. Colab zeigt zusätzlich das kompakte `experiment.json` mit Metriken und Checkpoint-Prüfsumme an. Fehler und Unterbrechungen werden im Experimentprotokoll festgehalten, sofern die Sitzung das Schreiben noch zulässt. [Vergleichsläufe](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/14) · [Parameterstudie](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/15)

## Validierungsergebnisse

| Modell | Validierungs-MAE (Monate) | Validierungs-RMSE (Monate) | Beste Epoche | Laufzeit |
| --- | ---: | ---: | ---: | ---: |
| [Trainingsmedian](BASELINE.md#validierungsergebnis) | 32,74 | 41,25 | – | – |
| [CNN-Referenz](results/cnn-reference-3k2zgnys.json) | 16,02 | 21,47 | 15 | 8 min 34 s |

Die CNN-Referenz lief am 9. Dezember 2026 auf einer Tesla T4 über 20 Epochen. Die Konfiguration, die Datenprüfsumme und die Fallzahlen stimmen mit dem Versuchsplan überein. Der Validierungs-MAE liegt **16,71 Monate bzw. 51,1 %** unter dem Trainingsmedian. Die Validierungswerte schwankten zwischen den Epochen. Epoche 9 lag bei 48,06 Monaten und die letzte Epoche bei 18,30 Monaten. Die Tabellenwerte stammen vom nach Validierungs-MAE ausgewählten Checkpoint aus Epoche 15. Das gespeicherte JSON stammt aus dem Colab-Protokoll und enthält die gemeldete Checkpoint-Prüfsumme. [Run `cnn-reference-3k2zgnys`](results/cnn-reference-3k2zgnys.json)

## Auswahl vor der Testevaluation

Wir vergleichen die Varianten mit `cnn-reference` anhand von Validierungs-MAE, RMSE und Laufzeit auf der T4. Die beste CNN-Variante hat den niedrigsten Validierungs-MAE, bei Gleichstand den niedrigeren RMSE. Bei weiterem Gleichstand gilt die Reihenfolge der Tabelle. Für die abschliessende Testevaluation werden der Median, das gewählte CNN und der ResNet18-Referenzcheckpoint mit ihren Run-IDs versioniert festgeschrieben. [Modellauswahl](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/17)
