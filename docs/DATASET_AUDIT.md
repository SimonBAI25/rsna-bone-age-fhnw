# Datenprüfung für RSNA Bone Age

Geprüfte Quelle ist `kmader/rsna-bone-age/versions/2`. Das ZIP-Archiv umfasst 9'972'356'463 Bytes. Die Prüfung bezieht sich auf `boneage-training-dataset.csv` und die numerisch benannten PNGs unter `boneage-training-dataset/`. Das separat mitgelieferte Kaggle-Testmaterial liegt ausserhalb des gelabelten Projektbestands. [Kaggle-Datensatz](https://www.kaggle.com/datasets/kmader/rsna-bone-age) · [Issue #4](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/4)

## Ergebnis der vollständigen Prüfung am 25.11.2026

| Prüfung | Ergebnis |
| --- | --- |
| Labelzeilen | 12'611 |
| Trainings-PNGs im Archiv | 12'611 |
| Eindeutige Bild-Label-Zuordnungen mit gültigen Feldern | 12'611 |
| Ungültige Labelzeilen | 0 |
| Doppelte Label-IDs | 0 |
| Doppelte Bild-IDs | 0 |
| Label-IDs ohne Trainingsbild | 0 |
| Trainingsbild-IDs ohne Label | 0 |
| Unerwartete Dateinamen im Trainingsordner | 0 |
| Vollständig dekodierte Trainings-PNGs | 12'611 von 12'611 |
| Nicht lesbare Trainings-PNGs | 0 |
| Gruppen mit byte-identischem Inhalt | 0 |
| Für die nächsten Projektphasen verifizierte Bild-Label-Paare | **12'611** |

Der CSV-Abgleich verwendet `id`, `boneage` und `male`. Er übernimmt Paare mit eindeutiger numerischer Bild-ID, einem ganzzahligen Alter von mindestens null Monaten, einem gültigen booleschen Feld und vollständig dekodierbarem PNG. Mehrdeutige, fehlende, verwaiste und fehlerhafte Einträge werden im Detailbericht ausgewiesen. In Version 2 erfüllten alle 12'611 gelabelten Paare diese Regeln.

Bei der Dekodierung prüft Python den ZIP-Dateieintrag und Pillow lädt die PNG-Pixel vollständig. Der vollständige Lauf ergab 12'611 verschiedene SHA-256-Dateiwerte. Die unabhängige Vorprüfung dekodierte zusätzlich 64 zufällig ausgewählte Paare mit Seed `42`. Der Detailbericht `artifacts/dataset_audit_full.json` enthält je verifiziertem Paar den PNG-Pfad im Archiv, die Bildabmessungen, den Modus und die Prüfsumme. Inhaltlich ähnliche Bilder bleiben ein Prüfgegenstand für die Split-Planung. [Prüfskript](../src/data/audit.py) · [Split-Issue](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/6)

## Prüfung reproduzieren

Starte den Audit aus dem Projektordner mit der eingerichteten virtuellen Umgebung. Der Remote-Audit liest benötigte Bereiche des versionierten ZIP-Archivs und schreibt den Detailbericht nach `artifacts/`. Das Verzeichnis ist in [`.gitignore`](../.gitignore) eingetragen.

```bash
.venv/bin/python -m src.data.audit
.venv/bin/python -m src.data.audit --full
```

In Windows PowerShell wird derselbe Modulaufruf über den Projektinterpreter ausgeführt.

```powershell
.\.venv\Scripts\python.exe -m src.data.audit
```

Mit `--full` werden alle Trainings-PNGs dekodiert. Falls der versionierte ZIP-Download bereits auf einem lokalen Laufwerk liegt, verwende `--archive <Pfad-zur-ZIP>` zusammen mit `--full`. Der Bericht kennzeichnet, ob der Audit direkt vom Kaggle-Archiv oder von einem bereitgestellten lokalen ZIP gelesen hat.

Für eine vollständige lokale Arbeitskopie benötigt KaggleHub während der Extraktion Platz für das Archiv und die entpackten Dateien. Plane rund 20 GB plus Reserve ein und verwende den Datenpfad aus dem [Setup-Guide](SETUP_GUIDE.md#lokalen-datenpfad-prüfen). Die Rohdateien bleiben ausserhalb der Git-Versionierung.

Der folgende Aufruf lädt die fixierte Version in ein leeres Datenverzeichnis auf einem Laufwerk mit ausreichendem Platz.

```python
import kagglehub

from src.data.archive import DATASET_VERSION
from src.data.paths import get_data_dir

kagglehub.dataset_download(DATASET_VERSION, output_dir=str(get_data_dir()))
```
