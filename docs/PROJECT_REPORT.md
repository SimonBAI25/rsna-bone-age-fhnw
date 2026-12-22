# RSNA Bone Age

FHNW · BSc Business Artificial Intelligence · Deep Learning · Herbstsemester 2026

## Zusammenarbeit im Team

Simon Manger, Thomas Bartels und Berivan Brand haben gemeinsam am Projekt gearbeitet. Wir haben uns nach dem Deep-Learning-Unterricht vor Ort getroffen, unsere Zwischenstände besprochen und Arbeitsschritte und Ergebnisse gegenseitig geprüft. Alle drei Teammitglieder haben zur Projektarbeit beigetragen.

## Forschungsfrage und Ergebnis

Wie genau lässt sich das Knochenalter aus einer Handröntgenaufnahme schätzen? Wir vergleichen ein eigenes CNN und ein vortrainiertes ResNet18 mit einer konstanten Schätzung aus den Trainingsdaten. Das anhand der Validierung gewählte CNN erreichte auf 1'892 Testbildern einen mittleren absoluten Fehler von **16,17 Monaten**. ResNet18 lag bei **23,17 Monaten**, der Trainingsmedian bei **32,90 Monaten**. Die Fehler waren in den jüngsten und ältesten Gruppen deutlich grösser. [Testbericht](TEST_EVALUATION.md#ergebnis-auf-dem-testsplit) · [Messdaten](results/test_metrics.json)

## Datensatz und Aufteilung

Die RSNA-Challenge untersuchte die automatische Knochenalterschätzung anhand pädiatrischer Handaufnahmen [1]. Für unsere eigene Aufteilung verwenden wir den Kaggle-Datensatz [2]. Kaggle-Version 2 des RSNA-Bone-Age-Datensatzes liefert **12'611** Handröntgenbilder als Graustufen-PNG und eine CSV mit Bild-ID, Knochenalter in Monaten und dem booleschen Feld `male`. Der vollständige Audit bestätigte die Zuordnung und Lesbarkeit aller 12'611 Bild-Label-Paare sowie unterschiedliche Datei-Prüfsummen. Von den Fällen liegen 9'441 zwischen 84 und unter 180 Monaten. Die Anteile für `male=False` und `male=True` betragen 45,8 % beziehungsweise 54,2 %. [Datensatz](https://www.kaggle.com/datasets/kmader/rsna-bone-age/versions/2) · [Datenaudit](DATASET_AUDIT.md) · [Verteilung](DATASET_EDA.md#altersverteilung-und-untergruppen)

![Altersverteilung nach der CSV-Variable male und Verteilung der Bildabmessungen](figures/dataset_distributions.png)

Die Aufteilung mit Seed `42` reserviert 70 % fürs Lernen und je 15 % für Modellwahl und Test. Die feste CSV enthält 8'827 Trainings-, 1'892 Validierungs- und 1'892 Test-IDs. Stratifiziert wurde gemeinsam nach 36-Monats-Bändern und `male`. Breite Bänder mindern die Gefahr leerer Gruppen bei seltenen Alterswerten. Der Split ist auf Bildebene disjunkt. Patienten-IDs fehlen, weshalb mehrere Aufnahmen derselben Person und visuelle Beinahe-Duplikate unklar bleiben. [Split-Methode und Fallzahlen](DATASET_SPLIT.md) · [Split-IDs](../configs/splits/rsna_v2.csv)

## Vorverarbeitung und Augmentation

Beide Netze skalieren die längere Bildseite bilinear auf 224 Pixel und ergänzen die kürzere Seite mit symmetrischen Rändern. Das Seitenverhältnis und der Bildausschnitt bleiben erhalten. Das CNN erhält einen Graustufenkanal. ResNet18 erhält drei Kopien des Kanals mit ImageNet-Normalisierung. Das Modell verwendet das Bild als Eingabe. `male` dient der Aufteilung und der Fehleranalyse. [Bildpipeline](DATA_PIPELINE.md#bildvorverarbeitung) · [Konfiguration](../configs/image_preprocessing.toml)

Die implementierte Augmentation simuliert leichte Lage- und Helligkeitsunterschiede mit Rotationen von −5° bis +5° und einem Helligkeitsfaktor von 0,95 bis 1,05. Der Bildausschnitt bleibt bei der Rotation erhalten. Eine lokale Bildvorschau und reproduzierbare Batch-Tests prüfen beide Transformationen. Die vier Vergleichsläufe verwendeten die gemeinsame Einstellung `augment = false`. Damit blieb die Bildverarbeitung zwischen den CNN-Varianten konstant. Ein [ergänzender Validierungsversuch](EXPERIMENTS.md#ergänzender-augmentationsversuch) nach der Modellwahl ergab mit Augmentation einen MAE von 17,86 Monaten gegenüber 16,02 Monaten ohne Augmentation (jeweils Batchgrösse 32). Bei einem Lauf je Variante auf unterschiedlichen GPUs bleibt offen, wie stabil dieser Unterschied ist. [Augmentation und Vorschau](DATA_PIPELINE.md#augmentation-im-training) · [Augmentationstests](../tests/test_data_augmentation.py)

## Modelle, Loss und Kennzahlen

- **Trainingsmedian.** Die konstante Vorhersage von 132 Monaten stammt aus den Trainingslabels. Sie minimiert den absoluten Trainingsfehler unter konstanten Schätzungen. [Baseline](BASELINE.md)
- **Eigenes CNN.** Vier Blöcke aus 3×3-Faltung, Batch-Normalisierung, ReLU und Max-Pooling erhöhen die Kanalzahl von 16 auf 128. Adaptives 2×2-Pooling erhält grobe Ortsinformation bei kleiner Eingabe für den linearen Regressionskopf. Alle 97'905 Parameter sind trainierbar. [Architektur und Tensorformen](MODELS_AND_TRAINING.md#eigenes-cnn)
- **ResNet18.** ResNet18 verwendet Residualverbindungen [3]. Die ImageNet-vortrainierten Faltungen können allgemeine Kanten- und Texturmerkmale liefern. Der Backbone bleibt eingefroren. Ein linearer Regressionskopf ersetzt den Klassifikationskopf und trainiert 513 Parameter. [Transfermodell](MODELS_AND_TRAINING.md#vortrainiertes-resnet18) · [Torchvision-Referenz](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

Der Huber-Loss wächst für kleine Residuen quadratisch und ab 12 Monaten linear. Die Jahresschwelle verbindet eine feine Gewichtung kleiner Abweichungen mit geringerem Einfluss grosser Fehler auf die Gradienten. AdamW, höchstens 20 Epochen und fünf Epochen Geduld beim Early Stopping bildeten die gemeinsame Trainingsgrundlage. Der **MAE** lässt sich direkt als durchschnittliche absolute Abweichung in Monaten lesen. Der **RMSE** gewichtet grosse Abweichungen stärker. Der Validierungs-MAE entscheidet über den besten Checkpoint. [Trainingskonfiguration](../configs/training.toml) · [Loss-Begründung](MODELS_AND_TRAINING.md#trainingsablauf-und-loss) · [Metriken](BASELINE.md#kennzahlen)

## Modellvergleich und Parameterstudie

Die Referenzen verwendeten Lernrate 0,001 und Batchgrösse 32. Zwei kontrollierte Versuche änderten beim CNN je eine Einstellung. Alle vier Läufe verwendeten dieselbe Datenprüfsumme, denselben Seed und eine Tesla T4. [Versuchsplan und Run-IDs](EXPERIMENTS.md) · [Konfiguration](../configs/experiments.toml)

| Lauf | Bester Validierungs-MAE | Validierungs-RMSE | Beste Epoche | Laufzeit |
| --- | ---: | ---: | ---: | ---: |
| CNN-Referenz | 16,02 | 21,47 | 15 | 8 min 34 s |
| ResNet18-Referenz | 23,03 | 28,65 | 20 | 10 min 42 s |
| CNN, Lernrate 0,0003 | 17,89 | 23,84 | 19 | 7 min 43 s |
| CNN, Batchgrösse 16 | **15,38** | **20,41** | 19 | 7 min 40 s |

Die kleinere Lernrate erhöhte den besten Validierungs-MAE um 1,86 Monate. Die kleinere Batchgrösse senkte ihn um 0,64 Monate. Pro Einstellung wurde ein Lauf gemessen. Mit nur einem Seed lässt sich die Streuung zwischen Wiederholungen nicht schätzen. Insbesondere der Vorteil von 0,64 Monaten könnte bei anderer Initialisierung oder Reihenfolge der Trainingsbilder kleiner ausfallen oder sich umkehren. Die Modellwahl gilt deshalb für die vier beobachteten Läufe. Das CNN mit Batchgrösse 16 hatte den tiefsten Validierungs-MAE und wurde vor der Testauswertung festgeschrieben. [Auswahlregel](EXPERIMENTS.md#auswahl-vor-der-testevaluation) · [Versionierte Checkpoint-Auswahl](../configs/final_selection.json)

![Lernkurven des ausgewählten CNN mit Trainings- und Validierungs-MAE sowie Huber-Loss](figures/cnn_learning_curves.png)

Beim gewählten CNN sank der Trainings-MAE bis Epoche 20 leicht weiter, während der Validierungs-MAE von 15,38 auf 18,86 stieg. Die Auswahl der Epoche 19 folgt deshalb dem Validierungs-MAE. Beim eingefrorenen ResNet18 sanken Trainings- und Validierungs-MAE bis zur letzten Epoche auf 23,02 und 23,03 Monate. [ResNet18-Lernkurven](figures/resnet18_learning_curves.png) · [CNN-Epochenprotokoll](results/cnn-batch-size-nw7s2zo4-epochs.csv) · [ResNet18-Epochenprotokoll](results/resnet18-reference-6skqv5yb-epochs.csv)

Das Originalarchiv des CNN-Referenzlaufs `cnn-reference-3k2zgnys` enthält alle 20 Trainings- und Validierungsepochen. Das Laufprotokoll und die SHA-256-Prüfsumme des Checkpoints stimmen mit der archivierten Referenz überein. [Epochenprotokoll](results/cnn-reference-3k2zgnys-epochs.csv) · [Lernkurven der CNN-Referenz](figures/cnn_reference_learning_curves.png)

### Ergänzende Versuche mit drei Seeds

Nach der Modellwahl prüften wir drei weitere Einstellungen einzeln gegenüber der CNN-Referenz mit Batchgrösse 32: Dropout von 0,3 vor dem Regressionskopf, horizontales Spiegeln mit Wahrscheinlichkeit 0,5 und einen Kontrastfaktor zwischen 0,9 und 1,1. Spiegeln und Kontrast wirkten nur im Training. Damit alle Varianten gleich lang trainierten, liefen sie 20 Epochen ohne Early Stopping. Jede Einstellung wurde mit den Seeds 42, 43 und 44 auf einer Tesla T4 trainiert und ausschliesslich auf der Validierung verglichen. [Versuchsdetails](EXPERIMENTS.md#ergänzende-versuche-mit-drei-seeds) · [Einzelne Läufe](results/ergaenzung_einzelne_laeufe.csv)

| Variante | Bester Validierungs-MAE, Mittel ± SD | MAE der Epochen 16–20, Mittel ± SD |
| --- | ---: | ---: |
| CNN-Referenz | 16,01 ± 0,13 | 22,70 ± 5,04 |
| Kontrast ±10 % | 15,69 ± 1,17 | 21,55 ± 2,71 |
| Dropout 0,3 | 16,19 ± 0,69 | **18,97 ± 0,75** |
| Spiegeln | 17,13 ± 0,43 | 21,00 ± 2,37 |

Die Referenz bestätigte den ursprünglichen Lauf mit 16,02 Monaten. Spiegeln erhöhte den besten Validierungs-MAE in allen drei Läufen. Bei Kontrast und Dropout war der Unterschied zur Referenz kleiner als die Streuung zwischen den Seeds. Dropout senkte jedoch den mittleren MAE der letzten fünf Epochen um 3,73 Monate, und die Validierungskurven schwankten deutlich weniger. Drei Seeds erlauben eine grobe Einschätzung der Streuung, aber keine Signifikanzaussage. Modellwahl und Testauswertung blieben unverändert.

![Trainings- und Validierungs-MAE der ergänzenden Versuche für je drei Seeds](figures/ergaenzung_kurven.png)

### Abschliessender Test

| Modell | Testbilder | MAE (Monate) | RMSE (Monate) |
| --- | ---: | ---: | ---: |
| Trainingsmedian | 1'892 | 32,90 | 41,44 |
| CNN mit Batchgrösse 16 | 1'892 | **16,17** | **20,63** |
| ResNet18 mit eingefrorenem Backbone | 1'892 | 23,17 | 28,52 |

Das ausgewählte CNN lag beim Test-MAE **50,8 % unter der Median-Baseline** und **6,99 Monate unter ResNet18**. Die Auswertung verwendete die vorher festgeschriebenen Checkpoints und dieselben Test-IDs. Die Metriken wurden aus den archivierten Einzelvorhersagen nachgerechnet. [Testprotokoll](results/test_metrics.json) · [Einzelvorhersagen](results/test_predictions.csv)

## Fehleranalyse und Grenzen

Beide Bildmodelle überschätzen die jüngsten Altersbänder und unterschätzen die ältesten im Mittel. Beim CNN liegen die mittleren Residuen bei +47,57 Monaten unter 36 Monaten und bei −32,17 Monaten ab 216 Monaten. Im ältesten Band liegen nur 14 Fälle vor. Der CNN-MAE beträgt 19,39 Monate bei `male=False` und 13,45 Monate bei `male=True`. Die beiden Gruppen haben unterschiedliche Altersverteilungen. Die Detailanalyse weist Fallzahlen und Messwerte je Alter und `male` aus. [Residuen und Untergruppen](ERROR_ANALYSIS.md) · [Gruppenmetriken](results/test_subgroup_metrics.csv)

Die sechs reproduzierbar ausgewählten Röntgenbeispiele zeigen unter anderem kontrastarme Aufnahmen und ein helles Objekt über dem Handgelenk. Solche Aufnahmeunterschiede und die geringe Vertretung extremer Alterswerte sind mögliche Einflüsse. Aus den Beispielen lassen sich keine Ursachen nachweisen. Die Aussagekraft beschränkt sich auf den Testsplit dieses Datensatzes. Eine klinische Übertragung erfordert externe Daten und eine Prüfung der Referenzlabels. [Fallauswahl, Bildbeispiele und Reproduktion](ERROR_ANALYSIS.md#auffällige-fälle)

### Bildnachweise und Grad-CAM

Die sechs Testfälle sind im Notebook tabellarisch ausgewertet. Ihre Bildmontage ist separat in der privaten Projektablage dokumentiert. Die [Falltabelle](results/test_residual_examples.csv) enthält die zugehörigen IDs und Fehlerwerte. Der [Reproduktionsweg](ERROR_ANALYSIS.md#reproduktion) beschreibt die Erstellung aus dem Originalarchiv.

Grad-CAM [4] zeigt, welche Bereiche des letzten CNN-Blocks positiv zur Altersschätzung beitragen. Wir verwenden den festgelegten Checkpoint aus Epoche 19 von `cnn-batch-size-nw7s2zo4` und alle vier Validierungsbilder der vorab festgelegten Kurzlaufstichprobe. Die Gradienten der skalaren Prognose werden pro Merkmalskarte räumlich gemittelt. Die gewichteten Karten werden summiert, auf positive Werte begrenzt, auf Bildgrösse interpoliert und pro Aufnahme normiert.

| Validierungs-ID | Label (Monate) | Prognose | Prognose − Label | Beobachtung |
| --- | ---: | ---: | ---: | --- |
| 1385 | 36 | 84,8 | +48,8 | Der hellste Bereich liegt über den Fingern. Auch am rechten Bildrand ist eine schwächere Aktivierung sichtbar. |
| 1389 | 138 | 140,9 | +2,9 | Die Karte betont die Fingeransätze und den Daumenbereich. |
| 1390 | 156 | 144,8 | −11,2 | Die Aktivierung verteilt sich breit über mehrere Finger und deren Ansätze. |
| 1391 | 180 | 181,4 | +1,4 | Ein kleiner Bereich am Zeigefingeransatz ist besonders ausgeprägt. |

Bei ID 1385 weicht die Schätzung trotz einer klaren Aktivierung auf der Hand um fast vier Jahre nach oben ab. Eine helle Region ist daher kein Mass für die Genauigkeit. Aktivierungen am Rand geben Anlass, den Einfluss von Markierungen gesondert zu prüfen. Aus den vier Bildern lassen sich weder Ursachen noch eine allgemeine anatomische Strategie ableiten. Wegen der Normierung sind Helligkeiten nur innerhalb eines Bildes vergleichbar.

Die private Moodle-Fassung enthält die Grad-CAM-Grafik und eine Augmentationsvorschau. Die Bild-IDs der [Validierungsstichprobe](../configs/splits/rsna_v2_smoke.json) unterscheiden sich von den sechs Testfällen. [Grad-CAM-Berechnung](../src/evaluation/error_analysis.py)

## Literatur und Datenquellen

1. Halabi, S. S. et al. (2019). [The RSNA Pediatric Bone Age Machine Learning Challenge](https://doi.org/10.1148/radiol.2018180736). *Radiology*, 290(2), 498–503.
2. Mader, K. [RSNA Bone Age, Version 2](https://www.kaggle.com/datasets/kmader/rsna-bone-age/versions/2). Kaggle, Datensatz.
3. He, K., Zhang, X., Ren, S. & Sun, J. (2016). [Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf). CVPR.
4. Selvaraju, R. R. et al. (2017). [Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf). ICCV.

## Nachweise für die Bewertung

| Kriterium | Nachweis |
| --- | --- |
| Datensatzanalyse | [Verteilung, Beispiele und Imbalancen](DATASET_EDA.md) |
| Datenaufbereitung und Splitting | [Stratifizierung](DATASET_SPLIT.md) und [Bildpipeline](DATA_PIPELINE.md) |
| Wahl und Begründung der Metriken | [MAE und RMSE](BASELINE.md#kennzahlen) |
| Data Augmentation | [Strategie und Reproduktion](DATA_PIPELINE.md#augmentation-im-training) |
| Lossfunktion | [Huber-Loss](MODELS_AND_TRAINING.md#trainingsablauf-und-loss) |
| Bestehendes Modell | [ResNet18 und ImageNet-Gewichte](MODELS_AND_TRAINING.md#vortrainiertes-resnet18) |
| Eigenes Modell-Design | [CNN-Blöcke und Tensorformen](MODELS_AND_TRAINING.md#eigenes-cnn) |
| Performanceanalyse | [Lernkurven und Testergebnis](#modellvergleich-und-parameterstudie) |
| Parameterstudie | [Zwei kontrollierte Einzelvergleiche](EXPERIMENTS.md#parameterstudie) · [Ergänzende Versuche mit drei Seeds](#ergänzende-versuche-mit-drei-seeds) |
| Fehleranalyse | [Residuen, Fälle und Untergruppen](ERROR_ANALYSIS.md) |
| Explainability | [Grad-CAM auf vier Validierungsbildern](#bildnachweise-und-grad-cam) |

Die erneute Prüfung aus einem frischen CPU-Klon reproduzierte den Datensplit, die Modellwahl und die Tabellen der Fehleranalyse. [Reproduktionsnachweis](REPRODUCIBILITY.md)
