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
| [ResNet18-Referenz](results/resnet18-reference-6skqv5yb.json) | 23,03 | 28,65 | 20 | 10 min 42 s |
| [CNN · Lernrate 0,0003](results/cnn-learning-rate-ey0vtolu.json) | 17,89 | 23,84 | 19 | 7 min 43 s |
| [CNN · Batchgrösse 16](results/cnn-batch-size-nw7s2zo4.json) | 15,38 | 20,41 | 19 | 7 min 40 s |

![Validierungs-MAE je Epoche für beide Referenzläufe mit Trainingsmedian](figures/reference_validation_mae.png)

Beide Referenzen liefen am 9. Dezember 2026 auf einer Tesla T4 über 20 Epochen. Quellrevision, Trainingskonfiguration, Datenprüfsumme und Fallzahlen stimmen überein. Die Grafik verwendet die auf drei Nachkommastellen gerundeten Validierungswerte aus der Colab-Ausgabe. Die Run-Protokolle enthalten die gemeldeten Checkpoint-Prüfsummen. Für ResNet18 liegt auch das vollständige Training- und Validierungsprotokoll vor. [Epochenwerte](results/reference_validation_epochs.csv) · [CNN-Protokoll](results/cnn-reference-3k2zgnys.json) · [ResNet18-Protokoll](results/resnet18-reference-6skqv5yb.json) · [ResNet18-Epochenprotokoll](results/resnet18-reference-6skqv5yb-epochs.csv)

Das CNN senkte den MAE gegenüber dem Trainingsmedian um **16,71 Monate bzw. 51,1 %**. Sein Validierungs-MAE schwankte deutlich und war in Epoche 15 am niedrigsten. Beim eingefrorenen ResNet18 sank der Validierungs-MAE in jeder der 20 Epochen. Der letzte Checkpoint lag **9,70 Monate unter dem Median**. Beim gemeinsamen Epochenbudget lag der beste CNN-Checkpoint **7,01 Monate unter ResNet18** und erreichte auch den niedrigeren RMSE.

## Parameterstudie

Beide CNN-Varianten änderten je eine Einstellung gegenüber der Referenz. Quellrevision, Datenprüfsumme, Fallzahlen und die protokollierte T4-Umgebung stimmen für alle vier Läufe überein.

- Mit Lernrate `0.0003` lag der beste Validierungs-MAE **1,86 Monate höher** als bei der CNN-Referenz. Der beste Checkpoint entstand vier Epochen später. Der Lauf dauerte rund 51 Sekunden weniger.
- Mit Batchgrösse `16` sank der beste Validierungs-MAE um **0,64 Monate** und der RMSE um **1,06 Monate**. Der beste Checkpoint entstand in Epoche 19. Der Lauf dauerte rund 54 Sekunden weniger.

Pro Einstellung liegt ein Lauf mit Seed `42` vor. Die gemessenen Unterschiede beschreiben diese Läufe.

Das Originalarchiv des CNN-Referenzlaufs `cnn-reference-3k2zgnys` enthält alle 20 Trainings- und Validierungsepochen. Das Laufprotokoll und die SHA-256-Prüfsumme des Checkpoints stimmen mit der archivierten Referenz überein. [Epochenprotokoll](results/cnn-reference-3k2zgnys-epochs.csv) · [Lernkurven der CNN-Referenz](figures/cnn_reference_learning_curves.png)

## Ergänzender Augmentationsversuch

`cnn-augmentation` aktiviert kleine Drehungen und Helligkeitsänderungen ausschliesslich im Training. Alle übrigen Einstellungen entsprechen `cnn-reference`, einschliesslich Seed 42, Lernrate 0,001 und Batchgrösse 32. Verglichen werden MAE und RMSE auf dem bestehenden Validierungssplit. Der Versuch ergänzt die abgeschlossene Auswertung. Die Kandidatenliste der festgeschriebenen Testevaluation bleibt erhalten.

Öffne das [Colab-Vergleichsnotebook](../notebooks/03_colab_vergleich.ipynb) mit T4 GPU. Lade in der Vorbereitung die Projekt-ZIP vom selben GitHub-Stand wie das Notebook. Lade in der Datenzelle die acht Teile `RSNA_Vergleich_01.zip` bis `RSNA_Vergleich_08.zip` gemeinsam hoch. Wähle anschliessend `cnn-augmentation` und sichere das Ergebnis-ZIP nach Abschluss.

Am 10. Dezember 2026 lief `cnn-augmentation-gaxu1r1n` auf einer RTX 4080 unter Windows. Die 8'827 Trainingsbilder wurden zufällig gedreht (±5°) und in der Helligkeit variiert (Faktor 0,95 bis 1,05). Die 1'892 Validierungsbilder blieben unverändert. Das Training dauerte 426,68 Sekunden. Nach fünf Epochen ohne Verbesserung endete es in Epoche 18.

| CNN mit Batchgrösse 32 | Beste Epoche | Validierungs-MAE (Monate) | Validierungs-RMSE (Monate) |
| --- | ---: | ---: | ---: |
| Referenz ohne Augmentation | 15 | 16,02 | 21,47 |
| Mit Augmentation | 13 | 17,86 | 23,34 |

Aus den ungerundeten Messwerten ergeben sich um 1,83 Monate höhere absolute Fehler im Mittel und ein um 1,87 Monate höherer RMSE. Der erneut geladene Checkpoint aus Epoche 13 reproduzierte beide Werte exakt. Datenmanifest, PyTorch- und torchvision-Versionen stimmen überein. Je Variante liegt ein Lauf vor, auf unterschiedlichen GPUs (T4 und RTX 4080). Daraus lässt sich kein allgemeiner Nachteil der Augmentation ableiten. Der Versuch fand nach der Modellwahl statt und verwendete ausschliesslich Training und Validierung.

![Trainings- und Validierungsverlauf mit Augmentation](figures/cnn_augmentation_learning_curves.png)

[Laufprotokoll](results/cnn-augmentation-gaxu1r1n.json) · [Epochenwerte](results/cnn-augmentation-gaxu1r1n-epochs.csv) · [Windows-Aufruf](SETUP_GUIDE.md#windows-mit-rtx-4080-und-cuda)

 Für die bereits ausgeführten Varianten sind die Epochenwerte archiviert. [CNN-Referenz](results/cnn-reference-3k2zgnys-epochs.csv) · [ResNet18](results/resnet18-reference-6skqv5yb-epochs.csv) · [Lernrate](results/cnn-learning-rate-ey0vtolu-epochs.csv) · [Batchgrösse](results/cnn-batch-size-nw7s2zo4-epochs.csv)

## Ergänzende Versuche mit drei Seeds

Nach der Modellwahl wurden drei weitere Einstellungen jeweils einzeln gegen `cnn-reference` (Lernrate 0,001, Batchgrösse 32) getestet. Verglichen wurde ausschliesslich auf dem Validierungssplit. Modellwahl und Testevaluation bleiben unverändert.

| Lauf | Änderung gegenüber der Referenz |
| --- | --- |
| `cnn-dropout` | Dropout 0,3 vor dem linearen Regressionskopf |
| `cnn-flip` | Horizontales Spiegeln mit Wahrscheinlichkeit 0,5, nur im Training |
| `cnn-contrast` | Kontrastfaktor zufällig zwischen 0,9 und 1,1, nur im Training |

Damit alle Varianten gleich lang trainieren, liefen sie und die Referenz **20 Epochen ohne Early Stopping**. Um die Streuung durch die zufällige Initialisierung und Bildreihenfolge abzuschätzen, wurde jede Einstellung mit den Seeds **42, 43 und 44** auf einer Tesla T4 in Google Colab trainiert. Der beste Checkpoint wurde wie bisher nach dem Validierungs-MAE gewählt.

| Lauf | Bester Validierungs-MAE, Mittel (Monate) | Standardabweichung | Differenz zur Referenz | MAE der Epochen 16–20, Mittel | Standardabweichung |
| --- | ---: | ---: | ---: | ---: | ---: |
| Referenz | 16,01 | 0,13 | – | 22,70 | 5,04 |
| Kontrast ±10 % | 15,69 | 1,17 | −0,32 | 21,55 | 2,71 |
| Dropout 0,3 | 16,19 | 0,69 | +0,19 | 18,97 | 0,75 |
| Spiegeln | 17,13 | 0,43 | +1,12 | 21,00 | 2,37 |

![Trainings- und Validierungs-MAE der ergänzenden Versuche für je drei Seeds](figures/ergaenzung_kurven.png)

- Die Referenz lag in allen drei Läufen zwischen 15,87 und 16,13 Monaten und bestätigt den ursprünglichen Lauf `cnn-reference-3k2zgnys` (16,02).
- Spiegeln erhöhte den besten Validierungs-MAE in allen drei Läufen (16,64 bis 17,42). Eine mögliche Erklärung ist, dass gespiegelte Aufnahmen eine Handseite zeigen, die im Datensatz selten vorkommt. Dies wurde nicht gesondert geprüft.
- Bei Kontrast und Dropout ist der Unterschied zur Referenz kleiner als die Streuung der eigenen Läufe. Ein Effekt auf den besten Validierungs-MAE lässt sich daraus nicht ableiten.
- Dropout senkte den mittleren MAE der letzten fünf Epochen von 22,70 auf 18,97 Monate bei deutlich geringerer Streuung. Die Validierungskurven schwankten damit weniger stark.

Drei Seeds pro Einstellung erlauben eine grobe Einschätzung der Streuung, aber keine belastbaren Signifikanzaussagen. [Einzelne Läufe](results/ergaenzung_einzelne_laeufe.csv) · [Zusammenfassung](results/ergaenzung_zusammenfassung.csv) · [Colab-Notebook](../notebooks/05_colab_ergaenzung.ipynb) · [Konfiguration](../configs/experiments.toml)

Reproduktion: `python -m src.training.experiments --run cnn-flip --seed 43 --patience 0 --data-dir DATEN --results-dir ERGEBNISSE`. `--patience 0` schaltet Early Stopping aus.

## Auswahl vor der Testevaluation

Die vorab festgelegte Auswahlregel verwendet den niedrigsten Validierungs-MAE, danach den niedrigeren RMSE und bei weiterem Gleichstand die Reihenfolge im Versuchsplan. Am 10. Dezember 2026 wurde `cnn-batch-size-nw7s2zo4` mit **15,38 Monaten** als bestes CNN festgeschrieben. Die abschliessende Testevaluation vergleicht diesen Checkpoint mit `resnet18-reference-6skqv5yb` und dem Trainingsmedian von 132 Monaten. Die Auswahl enthält Run-IDs, beste Epochen und Checkpoint-Prüfsummen. [Versionierte Modellwahl](../configs/final_selection.json) · [Befehle für Modellwahl und Test](TEST_EVALUATION.md) · [Modellauswahl](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/17)
