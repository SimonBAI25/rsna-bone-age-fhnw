# FHNW-Abgabecheckliste

**Interne Fertigstellung** 17. Dezember 2026

**Projektabgabe** 18. Dezember 2026, 12:00 Uhr (Europe/Zurich)

Das Semesterprogramm nennt den Moodle-Upload am 18. Dezember und verweist für die Projektvorgaben auf ein separates Dokument im Kurs. Das Projektteam gleicht die eingetragene Frist und die konkreten Anforderungen dort ab. [Moodle-Kurs](https://moodle.fhnw.ch/course/view.php?id=69210) · [Abgabevorgaben #2](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/2)

## Im Moodle-Abgabebereich abgleichen

- [ ] Einzureichende Bestandteile und akzeptierte Dateiformate eintragen.
- [ ] Allfällige Vorgaben zu Umfang, Dateinamen, Grösse sowie Daten- oder Code-Beilagen eintragen.
- [ ] Zuständigkeiten für Bericht, Code und Upload im Team bestätigen.

## Teamprüfung

- [ ] Im privaten Abgabepaket `05_Fehleranalyse/Fallbeispiele.png` öffnen und alle sechs IDs mit der [Falltabelle](results/test_residual_examples.csv) abgleichen. Bei verlinkten Dateien den Lesezugriff aus Sicht der Bewertenden prüfen.
- [ ] Die [Augmentationsvorschau](DATA_PIPELINE.md#augmentation-im-training) im zulässigen Format beilegen und anhand der Kursvorgabe klären, ob ein zusätzlicher Trainingsvergleich verlangt ist.
- [ ] Für den optionalen Bonus die [Grad-CAM-Grafik](ERROR_ANALYSIS.md#reproduktion) mit dem gewählten Checkpoint erzeugen, prüfen und die drei Fälle im Bericht interpretieren.

- [x] Der Projektbericht verlinkt den Nachweis zu allen zehn regulären Bewertungskriterien. [Bericht](PROJECT_REPORT.md#nachweise-für-die-bewertung)
- [x] Finale Modellwahl, Testwerte und Fallanalysen sind auffindbar. [Testbericht](TEST_EVALUATION.md) · [Fehleranalyse](ERROR_ANALYSIS.md)
- [x] Ein frischer Klon hat Split, Modellwahl, Trainingsmedian und Gruppenmetriken reproduziert. Beide Modelle bestanden den CPU-Kurzlauf. [Prüfnachweis](REPRODUCIBILITY.md)
- [ ] Die bestätigten Abgabeformate erzeugen und alle Dateien im Team öffnen.
- [ ] Dateiumfang, Git-Stand und Ergebniszahlen für die Abgabe festhalten. Zugangsdaten, Rohbilder und nicht benötigte Laufartefakte gehören nicht in das Paket.
- [ ] Teamfreigabe und verantwortliche Person für den Upload dokumentieren. [Abgabereview #24](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/24)

## Upload kontrollieren

- [ ] Die verantwortliche Person lädt das freigegebene Paket in den richtigen Moodle-Abgabebereich.
- [ ] Abgabestatus, Eingangszeit und vollständige Dateiliste prüfen und im Team bestätigen. [Moodle-Abgabe #25](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/25)
