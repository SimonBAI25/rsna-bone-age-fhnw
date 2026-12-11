# Setup-Guide für RSNA Bone Age

FHNW · BSc Business Artificial Intelligence · Deep Learning · Herbstsemester 2026

## Windows-Arbeitsplatz

| Bereich | Geprüfter Stand |
| --- | --- |
| Betriebssystem | Windows 11 Home, 64 Bit, Build `26200` |
| PowerShell | Windows PowerShell `5.1` |
| VS Code | `1.147.0` (x64) |
| Git | `2.45.1.windows.1` |
| GitHub CLI | `2.105.0` |
| Python | Python `3.11.9` in der Projekt-`.venv`, mit `pip 24.0` |
| GPU | Intel Arc Graphics, Treiber `32.0.101.5768`. Die lokale PyTorch-Installation verwendet die CPU. |

Der lokale Git-Test in VS Code zeigte dieselbe neue Datei im integrierten Terminal (`git status --short`) und in der Quellcodeverwaltung. Beim Windows-Klon wurden der in VS Code geöffnete Projektordner und die erwartete `origin`-Adresse durch die Rückmeldung aus Windows bestätigt.

Der Interpreter aus `.venv` meldete Python `3.11.9` und `sys.prefix != sys.base_prefix`. In dieser Umgebung liessen sich `torch`, `torchvision`, `pandas`, `matplotlib` und `scikit-learn` importieren. Ein im lokalen Jupyter-Editor ausgeführter Tensor-Test bestätigte PyTorch `2.15.0+cpu` in derselben `.venv`.

## Codex-Arbeitsumgebung

Codex verwendet eine separate Arbeitskopie unter `/workspace/work/rsna-bone-age-fhnw` auf Debian GNU/Linux 13 (x86-64).

| Werkzeug | Geprüfte Version |
| --- | --- |
| Codex CLI | `0.172.0-alpha.2` |
| Git | `2.56.1` |
| GitHub CLI | `2.46.0` |
| Python | `3.12.14` über `python3` |

Codex hat im Projektordner eine temporäre Datei geschrieben, ihren Inhalt gelesen und die Datei anschliessend entfernt. Die Versionsabfrage der Codex CLI lief trotz einer Warnung zu PATH-Aliassen auf dem schreibgeschützten Dateisystem.

Die Codex-`.venv` verwendet Python `3.12.14`. Geprüft wurden CPU-Tensorrechnung und Bildgrössenänderung, CSV-Lesen, MAE-Berechnung, PNG-Rendering sowie eine tatsächlich ausgeführte Jupyter-Zelle. `pip check` meldete konsistente Paketabhängigkeiten.

## Colab-GPU-Laufzeit

| Bereich | Geprüfter Stand |
| --- | --- |
| GPU | NVIDIA Tesla T4 |
| NVIDIA-Treiber | `580.82.07` |
| PyTorch | `2.14.1+cu130` |
| CUDA-Build | `13.0` |
| Funktionstest | Tensor auf `cuda` angelegt, Quadratsumme geprüft und `CUDA OK` für `Tesla T4` erhalten |

Für eine neue Colab-Sitzung **Laufzeit → Laufzeittyp ändern → Hardwarebeschleuniger → T4 GPU** wählen und verbinden. Die Colab-Laufzeit bringt ihr eigenes CUDA-fähiges PyTorch mit. Bei einem Lauf die angezeigten Versionen und das tatsächlich zugeteilte Gerät protokollieren. [Colab-Dokumentation](https://research.google.com/colaboratory/faq.html)

```python
import torch

values = torch.tensor([1, 2, 3], device="cuda")
assert values.square().sum().item() == 14
print("CUDA OK |", torch.cuda.get_device_name(0))
```

### Kurzlauf mit beiden Modellen

Öffne das [Colab-Notebook](../notebooks/02_colab_smoke.ipynb) in Colab und wähle **T4 GPU**. Die portable Fassung enthält die Projektdateien. Für die Fassung aus GitHub wählst du beim ersten Zellaufruf die ZIP aus **Code → Download ZIP** des privaten Repositories.

Der Kurzlauf liest nur die Label-CSV und je vier Trainings- und Validierungs-PNGs aus Kaggle-Version 2. Für jedes Modell speichert er einen Checkpoint und prüft nach dem Laden die Validierungsmetriken. Die letzte Zelle lädt `rsna-colab-smoke-results.zip` mit Logs, Checkpoints und `smoke_report.json` herunter. Der Bericht enthält GPU-Typ, PyTorch-Version und Batchgrösse. [Issue #13](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/13)

Bei einem Abbruch zeigt die Kurzlauf-Zelle die Ausgabe des Trainingsskripts direkt an. Für die Diagnose zählt die konkrete Fehlermeldung oberhalb der Zeile mit dem Exit-Status. Du kannst die Kurzlauf-Zelle erneut ausführen. Jeder Versuch erhält ein eigenes Ausgabeverzeichnis. Starte den Download nach `SMOKE OK`.

Wenn Kaggle in Colab HTTP 404 zurückgibt, verwende die geprüfte Datei `RSNA_Colab_Stichprobe.zip`. Im portablen Stichproben-Notebook ist diese Option vorbereitet. Im GitHub-Notebook setze `USE_SAMPLE_ZIP = True` und wähle die ZIP beim Kurzlauf. Beide Wege verwenden dieselben festen IDs und prüfen die SHA-256-Werte der acht Originalbilder und der Label-CSV. Die Bilddateien und die Stichproben-ZIP bleiben ausserhalb von Git. [Prüfsummen](../configs/splits/rsna_v2_smoke.json)

Am **9. Dezember 2026** lief der Colab-Kurzlauf auf einer **Tesla T4** mit PyTorch `2.14.1+cu130`, torchvision `0.29.1+cu130` und CUDA `13.0`. CNN und ResNet18 verarbeiteten je vier Trainings- und Validierungsbilder. Beide Checkpoints wurden erfolgreich geladen und die Validierungsmetriken reproduziert. Alle acht Bild-IDs und SHA-256-Prüfsummen aus dem Colab-Protokoll stimmen mit dem Datenaudit überein. Der Lauf erzeugte das Ergebnis-ZIP. Die Messwerte dienen als Funktionsnachweis auf der Stichprobe. [Issue #13](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/13)

## Verifizierte GitHub-Zugriffe

- Der Eigentümer `SimonBAI25` hat das Repository mit `gh repo create SimonBAI25/rsna-bone-age-fhnw --private` unter Windows erstellt. GitHub hat die private Sichtbarkeit bestätigt. [Repository](https://github.com/SimonBAI25/rsna-bone-age-fhnw)
- `gh auth status --hostname github.com` bestätigte unter Windows das aktive Konto `SimonBAI25`. Die Freigabe erfolgte im GitHub-Browserdialog.
- GitHub hat das Anlegen über die Codex-Integration mit HTTP `403` abgelehnt. Codex konnte danach das bestehende Repository über GitHub abrufen und klonen.
- Codex hat den ersten regulären Commit `af0344e` gepusht und den Hash auf `origin/main` geprüft. Issues, Meilensteine, Prioritätslabels und native Issue-Abhängigkeiten wurden aus Codex angelegt und zurückgelesen.
- Die unter Windows ergänzte GitHub-CLI-Freigabe `project` erlaubte die Einrichtung von Projekt 3. Der Windows-Import bestätigte 25 verknüpfte Issues und die private Sichtbarkeit. [Kanban-Board](https://github.com/users/SimonBAI25/projects/3/views/2)
- Zugriffe auf das persönliche Project aus Codex Cloud wurden von GitHub mit HTTP `403` abgelehnt. Befehle für das Board verwenden die separat autorisierte Windows-CLI. `gh project view 3 --owner SimonBAI25` prüft deren Lesezugriff.

## Windows-Arbeitskopie wiederherstellen

Installiere GitHub CLI bei Bedarf in Windows PowerShell. Öffne PowerShell danach erneut und prüfe die Version.

```powershell
winget install --id GitHub.cli --exact --source winget
```

```powershell
gh --version
```

Für die Wiederanmeldung die Freigabe im offiziellen GitHub-Browserdialog prüfen und bestätigen. Als Git-Protokoll wurde für das Projekt HTTPS gewählt.

```powershell
gh auth login --hostname github.com --web
gh auth status --hostname github.com
```

Für eine neue Arbeitskopie in **Dokumente** klonen. Bei einem bestehenden Klon dessen Pfad in `$projektOrdner` einsetzen und ab `git remote get-url origin` fortfahren.

```powershell
$projektOrdner = Join-Path ([Environment]::GetFolderPath('MyDocuments')) 'rsna-bone-age-fhnw'
gh repo clone SimonBAI25/rsna-bone-age-fhnw "$projektOrdner"
git -C "$projektOrdner" remote get-url origin
git -C "$projektOrdner" status --short --branch
code --new-window "$projektOrdner"
```

Die erwartete Adresse für `origin` ist `https://github.com/SimonBAI25/rsna-bone-age-fhnw.git`.

## Windows mit RTX 4080 und CUDA

Am 10. Dezember 2026 lief das CNN unter Windows mit Python 3.14.6, NVIDIA-Treiber 617.14 und CUDA 13.0. In der vorhandenen Projektumgebung mit bereits installierten Python-Abhängigkeiten wurden die beiden CUDA-Pakete mit uv installiert. Die folgenden Befehle sind für PowerShell im Repository gedacht.

```powershell
uv pip install --no-cache --link-mode copy --python .venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu130 --no-deps "torch==2.14.1+cu130" "torchvision==0.29.1+cu130"
uv pip check --no-cache --python .venv\Scripts\python.exe
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
```

Bei der ersten Datenbereitstellung die acht Vergleichs-ZIPs im Download-Ordner ablegen. Das Zielverzeichnis muss neu sein. Der Import prüft alle Bild-IDs und SHA-256-Werte. Das Manifest wird mit LF-Zeilenenden geschrieben, damit seine Prüfsumme mit der Colab-Referenz übereinstimmt.

```powershell
$parts = (Get-ChildItem "$env:USERPROFILE\Downloads\RSNA_Vergleich_0[1-8].zip").FullName
.\.venv\Scripts\python.exe -m src.data.comparison_data --output-dir data/comparison --parts $parts
```

Mit den geprüften Daten lässt sich der ergänzende Validierungsversuch ausführen. Jeder Aufruf startet ein neues Training und speichert die Ergebnisse einschliesslich Checkpoint und ZIP unter `runs/`.

```powershell
.\.venv\Scripts\python.exe -m src.training.experiments --run cnn-augmentation --data-dir data/comparison --results-dir runs --source-revision (git rev-parse HEAD)
```

## Windows-Python-Umgebung wiederherstellen

Im Projektordner mit dem verifizierten Python-Launcher die Umgebung anlegen und die Projektpakete installieren.

```powershell
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu'
.\.venv\Scripts\python.exe -m pip install 'pandas==3.1.1' 'matplotlib==3.11.2' 'scikit-learn==1.9.1' 'notebook==7.6.5' 'ipykernel==7.4.0' 'kagglehub==1.0.3'
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name rsna-bone-age --display-name 'Python (RSNA Bone Age)'
.\.venv\Scripts\python.exe -m notebook
```

Im Notebook den Projektkernel wählen und den Interpreter testen.

```python
import sys
from pathlib import Path

import torch

assert Path(sys.prefix).name == ".venv"
assert torch.tensor([1, 2, 3]).sum().item() == 6
print(f"Jupyter OK | Python {sys.version.split()[0]} | PyTorch {torch.__version__}")
```

## Lokalen Datenpfad prüfen

Der gemeinsame Datenpfad für die Pipeline ist standardmässig `data/raw/`. Die Umgebungsvariable `RSNA_DATA_DIR` akzeptiert einen absoluten Pfad oder einen Pfad relativ zum Repository. Wähle für Rohdaten einen Pfad unter dem ignorierten `data/` oder ausserhalb der Arbeitskopie.

Öffne Windows PowerShell im Projektordner, um den aktuellen Datenpfad anzuzeigen.

```powershell
.\.venv\Scripts\python.exe -m src.data.paths
```

Für ein eigenes Verzeichnis kannst du die Variable in der aktiven PowerShell-Sitzung setzen und den Pfad erneut prüfen.

```powershell
$env:RSNA_DATA_DIR = 'D:\RSNA Daten'
.\.venv\Scripts\python.exe -m src.data.paths
```

Das Bash-Beispiel setzt im Codex-Projektordner einen projektrelativen Pfad für einen einzelnen Aufruf.

```bash
RSNA_DATA_DIR='data/rsna' .venv/bin/python -m src.data.paths
```

## Kaggle-Datenzugriff prüfen

Der Abruf der öffentlichen Trainings-CSV aus Version 2 wurde in Windows und Codex bestätigt. Die Datei enthält **12'611 Labelzeilen** und die Spalten `id`, `boneage` und `male`. Die Inhaltsprüfung aller zugehörigen PNGs ist im Datenbericht dokumentiert. [Kaggle-Datensatz](https://www.kaggle.com/datasets/kmader/rsna-bone-age) · [Datenprüfung](DATASET_AUDIT.md)

```python
import kagglehub
import pandas as pd

csv_path = kagglehub.dataset_download(
    "kmader/rsna-bone-age/versions/2",
    path="boneage-training-dataset.csv",
    output_dir="data/access-check",
)
labels = pd.read_csv(csv_path)
assert len(labels) == 12611
assert {"id", "boneage", "male"} <= set(labels.columns)
print("Kaggle OK | 12611 Zeilen")
```

`data/` enthält lokale Daten. Trainings- und Testläufe verwenden die versionierten IDs aus der [festen Datenaufteilung](DATASET_SPLIT.md). Ein [CPU-Batchtest](DATA_PIPELINE.md#geprüfter-cpu-batch) prüft die beiden Eingabeformate.

## Codex-Arbeitskopie wiederherstellen

Falls die Arbeitskopie in einer Codex-Sitzung fehlt, zuerst die GitHub-Anmeldung prüfen und dann das Repository klonen.

```bash
gh auth status --hostname github.com
mkdir -p /workspace/work
gh repo clone SimonBAI25/rsna-bone-age-fhnw /workspace/work/rsna-bone-age-fhnw
git -C /workspace/work/rsna-bone-age-fhnw remote get-url origin
```

Im Codex-Projektordner die CPU-Umgebung einrichten.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu'
.venv/bin/python -m pip install 'pandas==3.1.1' 'matplotlib==3.11.2' 'scikit-learn==1.9.1' 'notebook==7.6.5' 'ipykernel==7.4.0' 'kagglehub==1.0.3'
.venv/bin/python -m pip check
.venv/bin/python -c 'import torch, torchvision, pandas, matplotlib, sklearn, kagglehub; print("Imports OK")'
```

Für eine frische Linux-CPU-Umgebung mit Python 3.12 stehen die festgeschriebenen Laufzeitpakete auch als Installationsliste bereit. Die Reproduktionsprüfung dokumentiert den neuen Klon, die Prüfschritte und den Kurzlauf mit verifizierten Originalbildern. [CPU-Abhängigkeiten](../requirements-linux-cpu.txt) · [Reproduktionsnachweis](REPRODUCIBILITY.md)
