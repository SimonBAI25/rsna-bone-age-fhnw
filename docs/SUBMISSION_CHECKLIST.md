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
- [x] Die private Moodle-Fassung enthält zwei Trainingsbilder vor und nach Transformation, den zusätzlichen Trainingsvergleich und die Lernkurven.
- [x] Grad-CAM mit dem ausgewählten CNN für vier Validierungsbilder eingebettet und interpretiert. Die sechs Testfälle wurden separat tabellarisch geprüft.

- [x] Der Projektbericht verlinkt den Nachweis zu allen zehn regulären Bewertungskriterien. [Bericht](PROJECT_REPORT.md#nachweise-für-die-bewertung)
- [x] Finale Modellwahl, Testwerte und Fallanalysen sind auffindbar. [Testbericht](TEST_EVALUATION.md) · [Fehleranalyse](ERROR_ANALYSIS.md)
- [x] Ein frischer Klon hat Split, Modellwahl, Trainingsmedian und Gruppenmetriken reproduziert. Beide Modelle bestanden den CPU-Kurzlauf. [Prüfnachweis](REPRODUCIBILITY.md)
- [x] CNN-Referenzarchiv geprüft und vollständige Lernkurven belegt. [Epochenprotokoll](results/cnn-reference-3k2zgnys-epochs.csv)
- [ ] Notebook im Team öffnen und freigeben.
- [x] Notebook-Ausgaben und Begleit-ZIP technisch geprüft. Für die private Abgabe enthält das ZIP dieselbe Notebook-Fassung wie die Hauptdatei. Einzelne Rohbilder, Checkpoints und virtuelle Umgebung sind ausgeschlossen.
- [ ] Teamfreigabe und Zeitpunkt festhalten. [Abgabereview #24](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/24)

## Technisch geprüfter Abgabestand

| Datei | Verwendung |
| --- | --- |
| `RSNA_Bone_Age_Projektabgabe.ipynb` | Hauptdatei für Moodle. Acht ausgeführte Codezellen, sechs Grafikausgaben und zwei eingebettete Bildmontagen. |
| `RSNA_Bone_Age_Begleitdateien.zip` | Optionale Beilage, falls zulässig. Enthält Code, Notebook, Dokumentation und Ergebnisdateien zur erneuten Ausführung. |

Die private Moodle-Fassung umfasst 2337942 Bytes. SHA-256 `2ddee3c40ee67f7cd5c0eb413fc212bd02a41bd0a3b37ad88bbbe671d13d1864`. Die Repository-Fassung enthält die Berechnungen und Interpretationen. Die beiden Bildmontagen befinden sich ausschliesslich in der privaten Abgabe. Der Test-MAE auf 1’892 Aufnahmen beträgt 16,17 Monate für das CNN, 23,17 für ResNet18 und 32,90 für den Trainingsmedian. [Testbericht](TEST_EVALUATION.md)

## Upload kontrollieren

- [ ] Die verantwortliche Person lädt das freigegebene Paket in den richtigen Moodle-Abgabebereich.
- [ ] Abgabestatus, Eingangszeit und vollständige Dateiliste prüfen und im Team bestätigen. [Moodle-Abgabe #25](https://github.com/SimonBAI25/rsna-bone-age-fhnw/issues/25)
