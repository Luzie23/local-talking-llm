# Chatbot V18 für das DIAMOND-G-Forschungsinterview

V18 startet lokal im Browser mit Texteingabe. Der Leitfaden deckt manische, hypomane und depressive Episoden ab. Für einen Test mit synthetischen Antworten reichen Python, Ollama und der entpackte Projektordner. Der Start legt beim ersten Aufruf eine eigene Python-Umgebung und, ohne Datenbankkonfiguration, eine lokale SQLite-Datenbank an.

## Windows von Grund auf

1. **Python 3.12 (64 Bit) installieren.** Verwenden Sie die [offiziellen Python-Downloads für Windows](https://www.python.org/downloads/windows/). Python 3.11 wird ebenfalls unterstützt. Wenn bereits Python 3.13 installiert ist, können Sie 3.12 parallel installieren und gezielt auswählen. Öffnen Sie nach der Installation ein neues PowerShell-Fenster und prüfen Sie die Version.

   ```powershell
   py -3.12 --version
   ```

2. **Ollama installieren und öffnen.** Installieren Sie die [Ollama-App für Windows](https://docs.ollama.com/windows) und starten Sie sie über das Startmenü. Öffnen Sie bei Bedarf ein neues PowerShell-Fenster. Laden Sie das Standardmodell einmalig herunter und prüfen Sie, ob es in der Liste steht.

   ```powershell
   ollama pull gemma3:4b
   ollama list
   ```

3. **V18 entpacken und starten.** Wechseln Sie in PowerShell in den entpackten Ordner, in dem `start_v18.py` liegt. Ersetzen Sie den Beispielpfad durch Ihren Ordner.

   ```powershell
   Set-Location "$env:USERPROFILE\Downloads\V18"
   py -3.12 -X utf8 start_v18.py
   ```

   Beim ersten Start legt das Skript `.venv` an und installiert `requirements.txt`. Das benötigt Internetzugang. Wenn Sie die Umgebung und Pakete separat einrichten möchten, verwenden Sie diese Befehle und führen anschließend den Startbefehl aus.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pip check
   ```

4. **Interview im Browser öffnen.** Öffnen Sie [http://127.0.0.1:5057](http://127.0.0.1:5057), bestätigen Sie die Forschungseinwilligung für den Test und klicken Sie auf **Interview starten**. Wenn ein neuer Testcode angezeigt wird, klicken Sie anschließend auf **Weiter zum Interview**. Beenden Sie den Server in PowerShell mit **Strg+C**.

   - Wenn Ollama fehlt oder keine Verbindung möglich ist, öffnen Sie die Ollama-App und prüfen Sie `ollama list` erneut.
   - Ist Port 5057 belegt, starten Sie mit `py -3.12 -X utf8 start_v18.py --port 5058` und öffnen Sie Port 5058 im Browser.
   - Ein anderer Modellname lässt sich mit `--model MODELLNAME` auswählen. Laden Sie das Modell zuerst mit `ollama pull MODELLNAME`.

## macOS

Installieren und öffnen Sie [Ollama für macOS](https://docs.ollama.com/macos). Installieren Sie Python 3.12 (oder 3.11) und öffnen Sie Terminal im entpackten V18-Ordner.

```bash
ollama pull gemma3:4b
python3.12 -X utf8 start_v18.py
```

Öffnen Sie [http://127.0.0.1:5057](http://127.0.0.1:5057). Für die manuelle Einrichtung gelten `python3.12 -m venv .venv` und `.venv/bin/python -m pip install -r requirements.txt`.

## Lokale Daten und Konfiguration

Die Dateien `.runtime/diamond-v18.sqlite3`, `.runtime/participant-secret` und `session_records/` bleiben im Projektordner. Verwenden Sie für technische Tests fiktive Antworten. Mit vorhandener `DATABASE_URL` verwendet der Start diese externe Datenbank. Die Einrichtung für PostgreSQL und das Anwenden von Migrationen sind in [DATABASE_SETUP.md](DATABASE_SETUP.md) beschrieben. Für eine vorhandene Datenbank muss auch `PARTICIPANT_CODE_SECRET` für die Pseudonymisierung eingerichtet sein.

Die aktiven Studienoptionen stehen in `study_content/study_settings.yaml`. Die DIAMOND-Fragen, die Projektformulierungen und die Verzweigungen stehen in `study_content/interviews/diamond_mood_de.yaml`. Die fachliche Nachprüfung gedruckter Entscheidungszeilen kann bei Bedarf mit `DIAMOND_REVIEW_CONSOLE=1` aktiviert werden.

Eine Verständnisfrage hält die aktuelle Frage offen. Für Folgefragen und Folgeblöcke mit Ja-Voraussetzung prüft der Leitfaden die bestätigte Antwort. Bei einem ausdrücklichen Verzicht bleibt diese Antwort offen und das Interview geht zur nächsten zulässigen Frage.

## Forschungsdaten: Export, Widerruf und Löschung

Beenden Sie vorher den Chatbot und aktivieren Sie die Projektumgebung. Das Skript nutzt die Datenbank aus `DATABASE_URL`. Für die lokale SQLite-Datenbank des normalen Starts setzen Sie `DATABASE_URL` auf `sqlite:///.runtime/diamond-v18.sqlite3`.

```bash
python -m scripts.research_data export --out exports/2027-01-20
python -m scripts.research_data withdraw --pseudonym P-1234ABCD
python -m scripts.research_data delete --pseudonym P-1234ABCD
python -m scripts.research_data delete --pseudonym P-1234ABCD --confirm
```

- **Export** schreibt `export.json` (alle Sitzungsdaten mit Schema-Version und stabilen IDs) und `measurements.csv` (nur Messwerte, keine Antworttexte). Simulationen stehen in einer eigenen Liste. Teilnahmecodes, deren Hashwerte und Zugangsdaten sind nicht enthalten.
- **Widerruf** behält die Daten, schließt sie aber von Export, Wiederverwendung und weiterem Speichern aus.
- **Löschung** zeigt ohne `--confirm` nur eine Vorschau. Mit `--confirm` entfernt sie die Person, alle abhängigen Datensätze und die lokalen JSON-Dateien endgültig. `logs/data_requests.jsonl` hält Zeitpunkt, Anzahl und Belegnummer fest, jedoch kein Pseudonym.
- **Nicht automatisch löschbar** sind frühere Exporte, Datenbank-Backups und Kopien auf anderen Rechnern, in Drive oder in E-Mails. Der Export ist pseudonymisiert und nicht anonym, weil freie Antworten Personen erkennbar machen können.
- Ohne `--pseudonym` fragt das Skript verdeckt nach dem Teilnahmecode. Dafür muss `PARTICIPANT_CODE_SECRET` gesetzt sein.

## Entwicklung und optionale Sprache

- `requirements.txt` installiert den Textbetrieb. `requirements-dev.txt` ergänzt pytest, pdfplumber und pre-commit. `requirements-audio.txt` ergänzt Piper, Whisper und die Audioverarbeitung. Die Pins stammen aus `pyproject.toml` und `uv.lock`.
- Tests und PDF-Abgleich in der Projektumgebung ausführen. Für die bestehende Suite mit Audio-Tests werden die Audio-Abhängigkeiten benötigt. Die PostgreSQL-Integration setzt eine separate Testdatenbank voraus. Live-Tests brauchen außerdem das jeweilige Modell.
- Der normale V18-Start hat ausschließlich Texteingabe. Für eine spätere separate Sprachprüfung installieren Sie die Audio-Abhängigkeiten, holen die Piper-Stimme und starten V18 ausdrücklich mit `--enable-voice`. Erst dann erscheint die Sprachoption im Test-Overlay mit **Strg+Umschalt+R** unter Windows bzw. **Cmd+Umschalt+R** am Mac. Unter macOS verwenden Sie für die Installation `.venv/bin/python` und für den Start `python3.12 -X utf8 start_v18.py --enable-voice`.

  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements-audio.txt
  New-Item -ItemType Directory -Force tts_models
  .\.venv\Scripts\python.exe -m piper.download_voices de_DE-thorsten-high --download-dir tts_models
  py -3.12 -X utf8 start_v18.py --enable-voice
  ```

  Beim ersten Mikrofonaufruf kann zusätzlich das Whisper-Modell geladen werden. Die Sprachfunktion braucht je nach System funktionierende Audiotreiber und Browserberechtigungen.

Nach Aktivierung der Projektumgebung können Sie die Offline-Suite in PowerShell wie folgt starten. Unter macOS verwenden Sie vor dem Test `export DATABASE_URL=sqlite://`.

```powershell
python -m pip install -r requirements-dev.txt -r requirements-audio.txt
$env:DATABASE_URL = "sqlite://"
python -m pytest --ignore-glob="tests/test_live_*" --ignore=tests/test_minimax_integration.py --ignore=tests/test_diagnosis_repository_integration.py --ignore=tests/test_session_recorder_integration.py
python scripts/verify_diamond_pdf.py PFAD_ZUR_ORIGINAL_PDF
```

Mit `python scripts/smoke_text.py --port 5059` lässt sich der lokale Textstart über HTTP prüfen. Ollama muss dafür laufen und `gemma3:4b` muss installiert sein. Der Workflow `v18-smoke.yml` führt den Paket- und Textstart aus einem frischen Checkout mit einer kleinen Ollama-Testantwort aus.
