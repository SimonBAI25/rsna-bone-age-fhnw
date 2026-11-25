# Feste Datenaufteilung

Alle Modelle verwenden dieselben [Split-IDs](../configs/splits/rsna_v2.csv) aus den 12'611 geprüften, gelabelten Bildern der Kaggle-Version 2. Die Aufteilung **70 / 15 / 15** lässt den grössten Teil fürs Lernen und reserviert je 1'892 Fälle für die Modellwahl und die abschliessende Evaluation. Das separate Kaggle-Testmaterial gehört nicht zu diesen Projekt-Splits. [Datenprüfung](DATASET_AUDIT.md)

## Methode

Der [Split-Code](../src/data/split.py) sortiert zuerst nach Bild-ID. Mit scikit-learn 1.9.1 und dem festen Seed `42` trennt er 30 % ab und teilt diese anschliessend hälftig in Validation und Test. Beide Schritte berücksichtigen gemeinsam das **Knochenalter in 36-Monats-Bändern** und das Datensatzfeld `male`. Die breiteren Bänder vermeiden leere Strata, die bei 12-Monats-Intervallen an den Altersrändern auftreten. Die Bandgrenzen zählen jeweils links zum Intervall. [Explorative Analyse](DATASET_EDA.md)

## Verteilung

Jede Zelle zeigt die Fallzahlen für `male=False / male=True`.

| Knochenalter (Monate) | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| [0, 36) | 92 / 95 | 20 / 20 | 19 / 20 |
| [36, 72) | 411 / 335 | 88 / 72 | 88 / 72 |
| [72, 108) | 1152 / 606 | 247 / 130 | 247 / 130 |
| [108, 144) | 1151 / 1172 | 247 / 251 | 247 / 251 |
| [144, 180) | 1010 / 2034 | 217 / 436 | 216 / 436 |
| [180, 216) | 217 / 487 | 46 / 104 | 47 / 105 |
| [216, 240) | 11 / 54 | 2 / 12 | 3 / 11 |
| **Gesamt** | **4044 / 4783** | **867 / 1025** | **867 / 1025** |

Alle 14 Kombinationen kommen in jedem Split vor. Im obersten Altersband umfasst `male=False` insgesamt 16 Fälle. Die Fehlerwerte für diese Kombination sind wegen der kleinen Fallzahlen in Validation und Test besonders unsicher.

## Leakage-Prüfung und Reproduktion

Der Check bestätigt, dass jede verifizierte Bild-ID genau einem Split zugeordnet ist und alle PNG-Prüfsummen verschieden sind. Die CSV enthält Bild-IDs und keine Patienten-IDs. Die Prüfung deckt identische Dateien ab. Mehrere Aufnahmen derselben Person und visuelle Beinahe-Duplikate bleiben mit diesen Angaben ungeklärt.

Der folgende Aufruf verwendet das vollständige Audit-Manifest aus [Issue #4](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/4).

```bash
.venv/bin/python -m src.data.split
```

Unter Windows verwende `.\.venv\Scripts\python.exe -m src.data.split`. Der Aufruf reproduziert die versionierte CSV bytegleich und gibt die Fallzahlen aus. Modellwahl und Vorverarbeitungsentscheidungen verwenden Train und Validation. Test bleibt für die Bewertung nach der fixierten Modellwahl reserviert.
