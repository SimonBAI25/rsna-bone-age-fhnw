# Explorative Datensatzanalyse

Die Analyse umfasst 12'611 verifizierte Bild-Label-Paare aus `kmader/rsna-bone-age/versions/2`. Jedes Paar besteht aus einer Handröntgenaufnahme im PNG-Format und einem Knochenalter in Monaten. Die CSV enthält ausserdem die Bild-ID und das boolesche Feld `male`. Die Analyse bezieht sich auf den gelabelten Bestand vor der Projektaufteilung. [Datenprüfung](DATASET_AUDIT.md) · [Notebook](../notebooks/01_dataset_eda.ipynb)

![Gestapeltes Altershistogramm nach male-Gruppe und Dichte der Bildabmessungen](figures/dataset_distributions.png)

## Altersverteilung und Untergruppen

| Datensatzgruppe | Anzahl | Anteil | Median in Monaten | Bereich in Monaten |
| --- | ---: | ---: | ---: | ---: |
| `male=False` | 5'778 | 45,8 % | 120 | 4–216 |
| `male=True` | 6'833 | 54,2 % | 150 | 1–228 |
| Gesamt | 12'611 | 100 % | 132 | 1–228 |

9'441 Bilder (74,9 %) haben ein Knochenalter von mindestens 84 und weniger als 180 Monaten. Das häufigste 12-Monats-Intervall reicht von 156 bis unter 168 Monate und enthält 1'947 Bilder (15,4 %). Unter 12 Monaten liegen 13 Fälle (7 mit `male=False`, 6 mit `male=True`). Ab 228 Monaten liegen 19 Fälle, alle mit `male=True`. Die vollständige Kreuztabelle mit beiden Gruppen je Intervall steht im Notebook. [Notebook](../notebooks/01_dataset_eda.ipynb)

## Bildabmessungen

Alle 12'611 PNGs sind Graustufenbilder (Pillow-Modus `L`). Die Breiten reichen von 521 bis 3'001 Pixeln, die Höhen von 640 bis 2'989 Pixeln. Die separat berechneten Mediane betragen 1'277 Pixel für die Breite und 1'624 Pixel für die Höhe. 12'061 Bilder sind höher als breit. Die Montage im Notebook zeigt sechs reproduzierbar ausgewählte Beispiele mit Originalabmessungen und Alterslabel. [Notebook](../notebooks/01_dataset_eda.ipynb)

## Folgen für den Modellvergleich

- **Aufteilung.** Gemeinsame Strata aus `male` und 12-Monats-Intervallen sind an den Rändern teils leer oder dünn besetzt. Issue #6 prüft breitere Altersbänder, die Anteile beider Gruppen und Fallzahlen in jeder Teilmenge. [Aufteilung](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/6)
- **Lernen.** Bei ungewichteter Optimierung beeinflussen häufige Altersbereiche den durchschnittlichen Loss stärker. Die variierenden Bildabmessungen erfordern eine gemeinsame Eingabeform. Eingabegrösse, Augmentation und mögliche Neugewichtung werden nach der Aufteilung mit Training und Validation beurteilt. [Datenpipeline](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/7) · [Augmentation](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/8)
- **Auswertung.** Der Gesamt-MAE wird durch Fallzahlen, gruppenweise MAE-Werte und mittlere vorzeichenbehaftete Abweichungen ergänzt. Die Gruppen haben unterschiedliche Altersverteilungen. Bei der Interpretation von Fehlerunterschieden sind deshalb sowohl das Alter als auch die Fallzahlen zu berücksichtigen. Der fixierte Testsplit dient der abschliessenden Evaluation. [Testevaluation](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/18) · [Untergruppenfehler](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/20)

## Reproduktion

Erzeuge bei Bedarf zuerst das vollständige Manifest mit `python -m src.data.audit --full` in der Projektumgebung. Öffne danach `notebooks/01_dataset_eda.ipynb` in Jupyter, wähle den Projektkernel und führe alle Zellen aus. Für reine Kommandozeilenausführung nutze den folgenden Befehl im Projektordner mit der eingerichteten Umgebung. Unter Windows ist der Projektinterpreter `.venv\Scripts\python.exe`. [Datenprüfung](DATASET_AUDIT.md#prüfung-reproduzieren) · [Setup-Guide](SETUP_GUIDE.md)

```bash
.venv/bin/python -m jupyter nbconvert --to notebook --execute notebooks/01_dataset_eda.ipynb --output-dir=artifacts --output=eda_executed.ipynb --ExecutePreprocessor.timeout=180
```

Das Notebook liest sechs PNGs aus dem versionierten Kaggle-Archiv oder einem lokal angegebenen ZIP und vergleicht ihre SHA-256-Werte mit dem Manifest. Die ausgeführte Notebook-Kopie, die erzeugte Verteilungsgrafik und die Beispielmontage liegen unter `artifacts/`. Die hier eingebundene Grafik ist eine Kopie der aggregierten Verteilungsgrafik. Speichere Änderungen am versionierten Notebook mit geleerten Ausgaben.
