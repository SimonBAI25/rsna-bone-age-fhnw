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
| Python | `python` startet mit `3.15.2`. Der Launcher `py -0` listet zusätzlich Python `3.11` (64 Bit). Der direkte Aufruf von Python 3.11 steht noch aus. |
| GPU | Intel Arc Graphics, Treiber `32.0.101.5768`. Die Eignung für PyTorch-Training wird in der GPU-Phase geprüft. |

Der lokale Git-Test in VS Code zeigte dieselbe neue Datei im integrierten Terminal (`git status --short`) und in der Quellcodeverwaltung. Beim Windows-Klon wurden der in VS Code geöffnete Projektordner und die erwartete `origin`-Adresse durch die Rückmeldung aus Windows bestätigt.

## Codex-Arbeitsumgebung

Codex verwendet eine separate Arbeitskopie unter `/workspace/work/rsna-bone-age-fhnw` auf Debian GNU/Linux 13 (x86-64).

| Werkzeug | Geprüfte Version |
| --- | --- |
| Codex CLI | `0.172.0-alpha.2` |
| Git | `2.56.1` |
| GitHub CLI | `2.46.0` |
| Python | `3.12.14` über `python3` |

Codex hat im Projektordner eine temporäre Datei geschrieben, ihren Inhalt gelesen und die Datei anschliessend entfernt. Die Versionsabfrage der Codex CLI lief trotz einer Warnung zu PATH-Aliassen auf dem schreibgeschützten Dateisystem.

## Verifizierte GitHub-Zugriffe

- Der Eigentümer `SimonBAI25` hat das Repository mit `gh repo create SimonBAI25/rsna-bone-age-fhnw --private` unter Windows erstellt. GitHub hat die private Sichtbarkeit bestätigt. [Repository](https://github.com/SimonBAI25/rsna-bone-age-fhnw)
- `gh auth status --hostname github.com` bestätigte unter Windows das aktive Konto `SimonBAI25`. Die Freigabe erfolgte im GitHub-Browserdialog.
- GitHub hat das Anlegen über die Codex-Integration mit HTTP `403` abgelehnt. Codex konnte danach das bestehende Repository über GitHub abrufen und klonen.
- `git push --dry-run` war aus Codex erfolgreich. Der erste reguläre Push mit diesem Guide dient als Schreibtest. Der Vergleich von `git rev-parse HEAD` mit `git ls-remote --heads origin main` prüft, ob derselbe Commit auf GitHub liegt.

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

## Codex-Arbeitskopie wiederherstellen

Falls die Arbeitskopie in einer Codex-Sitzung fehlt, zuerst die GitHub-Anmeldung prüfen und dann das Repository klonen.

```bash
gh auth status --hostname github.com
mkdir -p /workspace/work
gh repo clone SimonBAI25/rsna-bone-age-fhnw /workspace/work/rsna-bone-age-fhnw
git -C /workspace/work/rsna-bone-age-fhnw remote get-url origin
```
