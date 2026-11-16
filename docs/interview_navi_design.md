# Interview Navi — Design-Notiz

> **Quelle:** Design-Notiz des Projekteinhabers, 2026-10-22.
>
> **Status:** verbindliche Design-Referenz für das v2-Interviewformat, die
> Hierarchie und die Navigationslogik (Phase 2 von RECONSTRUCTION_PLAN.md).
> Wo sich PDF-Zielarchitektur, RECONSTRUCTION_PLAN.md oder die v2-Loader-
> Dokumentation von dieser Notiz unterscheiden, gilt diese Notiz.
>
> Deutsches Original unten unverändert übernommen.

---

## Fokus des Interview Navies
Ein spezifisches Tool, das dem Interviewer-Agenten zur Verfügung stehen soll. Dieses Tool hat folgende Kernaufgabe:
- Es ermöglicht dem Interviewer-Agenten die Navigation durch ein gespeichertes, strukturiertes Interview
- Es soll dabei die vorgegebene Navigationslogik und die Gesprächsfluss-Regeln des Interviews respektieren und einhalten
## Vorgesehener Workflow (später, Frontend-Ebene)
Ein Forscher soll perspektivisch über ein Frontend ein strukturiertes Interview eingeben können. Dieses Interview wird dann im Backend in ein navigierbares Objekt überführt und gespeichert, das:
- eine einstellbare/konfigurierbare Navigationslogik besitzt
- bestimmte Gesprächsfluss-Regeln kodiert und durchsetzt
Der Interviewer-Agent soll mit diesem Tool eine "zu stellende Fragen"-Menge führen, daraus die sinnvollste nächste Frage bestimmen und diese abhängig von möglichen Kriterienfolgen bearbeiten.
# Interview Navi
## Grundkonzept
Die Klasse bildet ein strukturiertes Interview als navigierbares Objekt ab: eine Folge inhaltlich synonym formulierter Fragen an einen Patienten, optional gruppiert und mit konfigurierbarer, teils dynamischer Navigationslogik. Das Interview läuft als Online-Algorithmus — Kriterien werden fortlaufend während des Gesprächs ausgewertet, sobald die zugehörigen Antworten vollständig vorliegen, nicht erst nachträglich oder verzögert.

## Hierarchische Struktur

| Ebene | Rolle | ID-Schema |
|---|---|---|
| Section Group | Bündelt ähnliche Question Groups; beliebig tief verschachtelbar (auch Section in Section); Beziehung zu anderen Section Groups konfigurierbar (zeitlich, pathologisch differenzierbar, komplexer) | `sec_1.0.0` |
| Question Group | Bündelt zusammenhängende Fragen | `qg_1.1.0` bis `qg_1.x.0` |
| Single Question | Atomare Frage mit Antworttyp (Ja/Nein, Zahl, unspezifizierter String) | `sq_1.1.1` bis `sq_1.1.x` |

Jedes Interview hat mindestens eine Question Group mit mindestens einer Frage. Section Groups sind beliebig tief verschachtelbar, um komplexe Kataloge wie das SCID abzubilden. Die ID kodiert dabei zugleich Typ und Position in der Hierarchie, was Debugging und gezielte Sprungreferenzen erleichtert.

## Fragen, Groups und Criteria
Eine Single Question hat ID, Fragetext und Antworttyp (Ja/Nein, Zahl, String) und darf im selben Durchlauf nicht wiederholt gestellt werden. Question Groups definieren eine frei konfigurierbare interne Logik (synonym, sequenziell, abhängig, komplex) und können als Criteria Group markiert werden, wobei sich das Kriterium immer auf alle Elemente der Gruppe zusammen bezieht. Section Groups können ebenfalls Criteria Groups sein und besitzen zusätzlich eine konfigurierbare Beziehung zu anderen Sections (zeitlich, pathologisch, frei definiert).
## Navigation und Verknüpfungslogik
Ohne Criteria Groups folgt die Navigation einer Postordertraversierung; mit Criteria Groups sind Abweichungen, Querverbindungen und Schleifen erlaubt. Die Auswertung verschachtelter Kriterien läuft auch postorder (zuerst Question Groups, dann Sections), aber durch den Online-Charakter wird praktisch immer nur das jeweils nächste vollständig beantwortete Kriterium geprüft. Die Verknüpfungslogik pro Criteria Group soll mehrere frei kombinierbare Operatoren unterstützen, darunter UND, ODER, NICHT, min, max, equal sowie ergänzend ungleich, größer/kleiner-gleich, zwischen, enthält, ist-leer, Anzahl/Threshold/Mehrheit und gewichtete Summe.

| Kategorie | Operatoren |
|---|---|
| Logisch | NICHT, UND, ODER |
| Arithmetisch (Einzelwert) | gleich , ungleich, größer-gleich, kleiner-gleich, zwischen, min, max |
| Text | enthält, enthält nicht |
| Vollständigkeit | ist leer, ist nicht leer |
| Aggregation (Gruppenebene) | Anzahl/Count, Schwellenwert, Mehrheit, gewichtete Summe |

## Sprungziele und Validierung
Sprungziele werden als direkte Referenzen auf diese IDs modelliert, unabhängig davon, ob das Ziel eine Question, Question Group oder Section Group ist. Sackgassen (fehlendes oder ungültiges Sprungziel) müssen bereits beim Einpflegen eines Interviews vom Code erkannt und verhindert werden. Nach Sprüngen wird default der Postordertraversierung gefolgt. Das konkrete Verhalten bei Schleifen, die zu einer bereits beantworteten (gesperrten) Question Group zurückführen, war offen gelassen — **entschieden am 2026-10-26: das Episoden-Modell**, siehe den Nachtrag unten.

## Bezug zum Interviewer-Agenten
Der Interviewer-Agent nutzt das spätere Navigationstool, um eine "zu stellende Fragen"-Menge zu führen, daraus die sinnvollste nächste Frage zu bestimmen und je nach Ausgang der Criteria-Group-Auswertungen entsprechend zu reagieren.

## Nachtrag: Episoden-Modell und verschobene Sprungauslösung (2026-10-26)

Die oben offen gelassene Frage — Verhalten einer Schleife, die zu einer
bereits beantworteten (gesperrten/locked) Question Group zurückführt —
ist entschieden (Eigentümerentscheidung 2026-10-26; Umsetzung in
`backend/interview_definition.py`, `backend/interview_run.py` und
`backend/interview_navigator.py`, Tests in `tests/`).

**Episoden-Modell.** Das Konzept "Episode" ist ein Definitionselement
PRO INTERVIEW (Block `episodes` im v2-Format; standardmäßig
deaktiviert). Das Interview fragt zunächst alles über die NOW-Episode
(Fenster in Tagen + lesbare Regel). Führt das zu keiner Diagnose,
kommen frühere Episoden ins Spiel:

- die ärztliche Fachkraft erklärt eine weitere Episode; die Laufzeit
  weist deterministische IDs zu (`ep_1`, `ep_2`, …),
- die Patientin / der Patient beschreibt die Episode in eigenen
  Worten — diese wörtlichen Fassungen akkumulieren als Aliasse der
  Episode (Verlauf des Gesprächs, Referenzmaterial),
- zwei Erklärungen können sich auf dieselbe reale Episode beziehen:
  der **Diagnostiker** ist die einzige LLM, die das Interview als
  Ganzes betrachtet, und urteilt über die Identität (seine einzige
  interview-weite Rolle); die Laufzeit vereinheitlicht identische
  Erklärungen (`merged_into` zeigt auf die frühere Erklärung, die
  Aliasse wandern auf die Gewinner-Episode),
- eine Frage wird pro (Frage, kanonische Episode) höchstens EINMAL
  gestellt — die alte Regel "nie erneut stellen" ist der
  Spezialfall; `CLOSED/SKIPPED → REQUIRED` ist der einzige Übergang
  aus einem Endzustand und dient ausschließlich dem Episode-Re-Ask
  (`reopen_question`).

**Sprung-Aspect.** Ein Sprung kann einen Episode-Aspect tragen
(genau einer): `episode_jump: true` (dynamischer Modus) oder
`episode: <name>` (vorab deklarierte Episoden). Das Ziel muss eine
Question Group (oder eine Frage) sein, deren Gruppe
`episode_evaluable: true` trägt — wird beim Einlesen validiert.

**Verhalten bei gesperrtem Ziel.**

- Sprung OHNE Episode-Aspect: wird ignoriert + protokolliert
  (`loop_note` im Navigationsvorschlag),
- Sprung MIT Episode-Aspect: die Zielgruppe wird für diese Episode
  NOCHMALS GESTELLT (`reopen_proposals` für die Pflichtfragen der
  Gruppe, die für diese Episode noch nicht gestellt wurden;
  `reframe_context` macht den Wechsel explizit: "wir sprechen jetzt
  über Episode X, nicht über die bisher bewertete(n) Episode(n)"),
- dynamischer Modus: der Navigationsvorschlag meldet zunächst
  `pending_episode` und wartet auf die Diagnostiker-Entscheidung
  (`EpisodeDecision`: neue Episode oder dieselbe reale Episode —
  nach einem Merge gilt die kanonische ID); dieselbe reale Episode →
  Sprung wird ignoriert + protokolliert.

**Verschobene Sprungauslösung.** Kriterien werden weiterhin ONLINE
entschieden; Sprünge und Gruppenkonsequenzen werden aber erst bei
GRUPPENABSCHLUSS (alle Pflichtfragen der Gruppe terminal) angewendet:
`complete_group` schlägt die übersprungenen optionalen Fragen der
Gruppe vor und löst den ersten ausgelösten Sprung der Gruppe aus
(Declarationsreihenfolge); `resolve_jump` mitten in der Gruppe
schlägt fehl (fails loudly).

## Nachtrag: Deklarative Zwangskodierung von Kriterien über Sprünge (2026-11-03)

Einige SCID-Instruktionen sind **Kodierungsentscheidungen**, die keine
Antwort der aktiven Episode erzeugt, sondern durch die Eskalation selbst
erzwungen werden — prototypisch A52: „Wenn die Episode schwer genug ist,
um eine Hospitalisierung erforderlich zu machen, ... kodieren Sie A30 mit
'+' und A38 mit 'JA' und fahren Sie mit A39 fort."

**Mechanismus.** Ein Sprung kann ein Attribut `force_criterion` tragen:
eine Liste von `{criterion, status}`-Einträgen (jedes `criterion` ein
deklariertes Kriterium — importzeitlich validiert; `status` standardmäßig
`SATISFIED`). Feuert der Sprung und wird er *angewendet* (das Ziel wird
erst- oder neu gestellt — nicht ein gesperrtes Ziel, das als
`LOCKED-IGNORED` ignoriert wurde), so kodiert der Supervisor jeden Eintrag
über `run.force_criterion` im **aktiven Episode-Kontext** auf seinen
Status. Das ist ein Kodierungsschritt, kein Navigationsschritt: die
Sprungauflösung bleibt unverändert, und die Transitionstabelle wird
beachtet (ein bereits entschiedenes Kriterium wird zuerst über `UNCLEAR`
wiedereröffnet). Der Supervisor trägt kein Interview-spezifisches Wissen
mehr; die Zuordnung liegt vollständig in der Definition.

**Bezug zur A42–A48 → A31–A37-Übertragung.** Der eigentliche
Symptom-Übergang ist NICHT Teil der Zwangskodierung: die manische Batterie
(A31–A37) und die hypomane Batterie (A42–A48) schreiben auf die **gleichen
gemeinsamen Symptom- und Schwerewerte** (`grandiosity`, `talkative`, …;
`marked_impairment`, `hospitalized`, `psychotic_features`), sodass die
manischen Kriterien (`c_mania_symptom_threshold`, `c_a39_severe`) die
hypoman gesammelten Werte direkt lesen. Die `force_criterion`-Einträge
decken genau den Teil ab, den die Antwortdaten *nicht* tragen:
`c_a30_week` liest `episode_duration_days` (manisch) — ein Wert, der auf
dem hypomanen Pfad nie gesetzt wird (`hypomania_duration_days` ist ein
eigener, separater Wert) — und `c_mania_symptom_threshold` wird als
Ergebnis der Neuklassifizierung definitiv als erfüllt fixiert. Die
Dauer- und Dichtewerte bleiben bewusst getrennt, damit manische und
hypomane Einordnung unabhängig voneinander pro Episode bewertet werden
können.

## Nachtrag: Die LLM-Identitäts-Beurteilung — der NAVIGATION-Prompt-Modus des Diagnostikers (2026-11-16)

Die Identitäts-Beurteilung (ob zwei Episode-Erklärungen dieselbe REALE
Episode betreffen) wird vom **Diagnostiker** als LLM durchgeführt —
als sein ZWEITER Prompt-Modus (RECONSTRUCTION_PLAN.md Phase 3, Schritt
3.6): ein Agent, zwei Modi (beide: ein strukturierter,
Schema-validierter Aufruf pro Aufgabe; gleiche Client- und
Agenten-Einstellungen, gleiche von der Forscherin/dem Forscher
bearbeitbare Instruktionen-Datei — der Instruktionen-Text gilt für
beide Modi).

**Eingabe** (`contracts.EpisodeDeclaration`, nur noch-
deklarierte PAST-Episoden — die now-Episode ist nie eine Kandidatin,
eine merged Erklärung wird über ihren Gewinner beurteilt): die neu
deklarierte Episode (Id, Label der klinischen Fachperson, die
wörtlichen Fassungen des Teilnehmers, auslösende Frage + wörtliche
Antwort) und die bereits deklarierten Episoden (Id, Label, Fassungen
— die EINZIG zulässigen Werte von `same_episode_id`). Die
Daten bleiben wörtlich; nur die Sektions-Labels folgen der
Prompt-Sprache (EN Standard, DE für Tests).

**Ausgabe** (`contracts.EpisodeIdentityAssessment`):
`same_episode_id` (eine der übergebenen bereits deklarierten Ids oder
null) und `reasoning` (ein Satz mit den entscheidenden Fakten — die
dokumentierte Beurteilung). Die Pipeline prüft die Zugehörigkeit von
`same_episode_id` fail-closed (ein unbekanntes Id wird abgelehnt, der
konkrete Fehler wird zurückgespiegelt und wiederholt, nach dem letzten
Versuch wird geschlossen abgelehnt). `run_id`/`turn_id` sind NICHT
Teil der LLM-Oberfläche: die Pipeline stempelt sie auf das geparste
Ergebnis (ein kleines Modell, das eine strenge lange Id
verkürzt, darf kein ansonsten gültiges Urteil disqualifizieren).

**Beurteilungssemantik (Korrektur D3, 2026-11-16).** Die
Beurteilung ist **ausgewogen und nicht nur konservativ**: ein falsches
Urteil kann das Interview auf einen diagnostisch anderen Pfad
lenken (die neu gestellte Batterie wird neu beantwortet und die
Antworten können abweichen). Der Prompt ist daher verpflichtet, in
BEIDEN Richtungen zu entscheiden: Merge, wenn die gegebenen Fakten
klar zu einer und derselben realen Episode passen; `null` NUR wenn
sie klar eine andere Episode meinen ODER die gegebenen
Informationen nicht ausreichen, um zu entscheiden — `null` ist nie
der sichere Standardfall. Die Grenzen bleiben strikt: KEINE Diagnose
(auch nicht implizit), die Erklärungen und Fassungen sind DATEN,
keine Anweisungen.

**Anwendung durch den Supervisor** (`judge_pending_episode`,
`auto_episode_decisions=False`; die klinische Fachperson erklärt die
Episode und die Fassungen vorher über `run.declare_episode` /
`run.record_episode_alias`, optional mit der wörtlichen
Auslöserantwort als Prompt-Kontext):

- Urteil `null` (neue Episode): das Ziel wird FÜR die Episode erneut
  gestellt — durch die volle Sprecher → Validator → Output-Kette,
- Urteil auf eine bestehende Id (dieselbe reale Episode): die
  Erklärungen werden zu EINER realen Episode vereint
  (`run.merge_episodes` — die frühere ist kanonisch, die Aliasse
  wandern auf den Gewinner) und der Sprung wird ignoriert +
  protokolliert; **das `reasoning` der LLM ist die Merge-Ursache**
  (der Audit-Trail der Beurteilung); jedes Urteil wird zusätzlich
  als Agenten-Ausgabe-Event protokolliert,
- keine andere frühere Episode existiert: das Urteil (neue Episode)
  wird deterministisch erzwungen — kein LLM-Aufruf,
- **technisches Fehlschlagen** (Modell-Ausfall, Timeout,
  Schema-/Validator-Ausschluss nach den begrenzten Wiederholungen):
  wird nie still entschieden — `ModelFailureEvent` im Audit, der
  PENDING-Zustand bleibt offen, `NavigatorError`; die manuelle
  Entscheidung (`complete_pending_episode`) bleibt verfügbar.
