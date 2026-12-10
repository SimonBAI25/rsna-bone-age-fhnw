# FHNW-Abgabecheckliste

**Interne Fertigstellung** 17. Dezember 2026

**Projektabgabe** 18. Dezember 2026, 12:00 Uhr (Europe/Zurich)

Die Moodle-Aufgabe nennt im Titel 12:00 Uhr und im Feld «Fällig» 12:30 Uhr. Für die Teamplanung gilt die frühere Zeit. Die Aufgabe erlaubt den direkten Upload von Jupyter-Notebooks mit gespeicherten Ausgaben. Die Moodle-Aufgabe erlaubt auch GitHub oder Colab und verlangt bei einer Repository-Freigabe öffentlichen Zugriff. Für diese Abgabe ist der direkte Upload vorgesehen. Ein Gruppenmitglied reicht das Projekt ein. [Moodle-Kurs](https://moodle.fhnw.ch/course/view.php?id=69210)

## Abgabeformat und Zuständigkeit

- [x] Direktupload des [Abgabe-Notebooks](../notebooks/04_rsna_projektabgabe.ipynb) mit gespeicherten Ausgaben. Es enthält Methodik, Experimentierjournal und Ergebnisse.
- [x] Team und Upload-Verantwortung festgehalten. Simon Manger übernimmt den Moodle-Upload. Weitere Teammitglieder sind Thomas Bartels und Berivan Brand.
- [ ] Allfällige zusätzliche Strukturvorgaben aus dem Unterricht und die zulässigen Beilagen im Upload-Dialog abgleichen.

Die laufenden gegenseitigen Prüfungen sind im [Projektbericht](PROJECT_REPORT.md#zusammenarbeit-im-team) beschrieben. Die Freigabe der finalen Abgabedatei erfolgt separat.

## Teamprüfung

- [ ] Im privaten Abgabepaket `05_Fehleranalyse/Fallbeispiele.png` öffnen und alle sechs IDs mit der [Falltabelle](results/test_residual_examples.csv) abgleichen. Bei verlinkten Dateien den Lesezugriff aus Sicht der Bewertenden prüfen.
- [ ] Die [Augmentationsvorschau](DATA_PIPELINE.md#augmentation-im-training) im zulässigen Format beilegen und anhand der Kursvorgabe klären, ob ein zusätzlicher Trainingsvergleich verlangt ist.
- [ ] Für den optionalen Bonus die [Grad-CAM-Grafik](ERROR_ANALYSIS.md#reproduktion) mit dem gewählten Checkpoint erzeugen, prüfen und die drei Fälle im Bericht interpretieren.

- [x] Der Projektbericht verlinkt den Nachweis zu allen zehn regulären Bewertungskriterien. [Bericht](PROJECT_REPORT.md#nachweise-für-die-bewertung)
- [x] Finale Modellwahl, Testwerte und Fallanalysen sind auffindbar. [Testbericht](TEST_EVALUATION.md) · [Fehleranalyse](ERROR_ANALYSIS.md)
- [x] Ein frischer Klon hat Split, Modellwahl, Trainingsmedian und Gruppenmetriken reproduziert. Beide Modelle bestanden den CPU-Kurzlauf. [Prüfnachweis](REPRODUCIBILITY.md)
- [x] CNN-Referenzarchiv geprüft und vollständige Lernkurven belegt. [Epochenprotokoll](results/cnn-reference-3k2zgnys-epochs.csv)
- [ ] Notebook im Team öffnen und freigeben.
- [x] Notebook-Ausgaben und Begleit-ZIP technisch geprüft. Das ZIP enthält die Projektdateien ausserhalb der Git-Metadaten und der lokalen Laufordner. Rohbilder, Checkpoints und virtuelle Umgebung sind ausgeschlossen.
- [ ] Teamfreigabe und Zeitpunkt festhalten. [Abgabereview #24](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/24)

## Technisch geprüfter Abgabestand

| Datei | Verwendung |
| --- | --- |
| `RSNA_Bone_Age_Projektabgabe.ipynb` | Hauptdatei für Moodle. Sechs ausgeführte Codezellen und fünf gespeicherte Grafiken. |
| `RSNA_Bone_Age_Begleitdateien.zip` | Optionale Beilage, falls zulässig. Enthält Code, Notebook, Dokumentation und Ergebnisdateien zur erneuten Ausführung. |

Das Notebook umfasst 905,794 Bytes. SHA-256 `549a771082ef009b6621f50196b2be434f1fbda2a177d3a71c3b4062509574ee`. Quellstand der Auswertung ist `1389176` mit ergänztem Notebook und verifiziertem CNN-Referenzprotokoll. Der Abschlusstest umfasst 1’892 Bilder. MAE in Monaten beträgt 16,17 für das CNN, 23,17 für ResNet18 und 32,90 für den Trainingsmedian. [Testbericht](TEST_EVALUATION.md)

## Upload kontrollieren

- [ ] Die verantwortliche Person lädt das freigegebene Paket in den richtigen Moodle-Abgabebereich.
- [ ] Abgabestatus, Eingangszeit und vollständige Dateiliste prüfen und im Team bestätigen. [Moodle-Abgabe #25](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/25)
