# Browse the V7 database in Antigravity IDE

This project uses PostgreSQL for structured interview records. Postgres.app can start and stop a local PostgreSQL server on macOS. SQLTools connects Antigravity IDE to that server, displays tables and executes SQL queries.

## Project files

- `.vscode/extensions.json` recommends SQLTools and its PostgreSQL/Cockroach driver.
- `.vscode/settings.json` contains the local SQLTools connection.
- `sql/01_list_tables.sql` lists database tables.
- `sql/02_latest_answers.sql` shows the latest participant answers and their questions.
- `sql/03_interview_sessions.sql` shows interviews and saved answer counts.

These files configure database access in the IDE. They do not start the PostgreSQL server or the Python chatbot, and they do not create tables. The example queries use SELECT and do not change saved data.

## Connect on this Mac

1. Open Postgres.app and select **V6 Chatbot**. Start it if it is stopped.
2. Open this project folder in **Antigravity IDE**.
3. Open Extensions with **Cmd+Shift+X** and install the recommended **SQLTools** (`mtxr.sqltools`) and **SQLTools PostgreSQL/Cockroach Driver** (`mtxr.sqltools-driver-pg`) if needed.
4. Click the **SQLTools** database icon in the left activity bar.
5. Connect to **V6 local PostgreSQL**.
6. Expand **V6 local PostgreSQL → local_talking_llm → Schemas → public → Tables**. Right-click `participant_turns` and choose **Show Table Records** to inspect answers in a results grid. The **Describe Table** action shows column information.
7. Open one file in `sql/` and click the **Run on active connection** action above its query. Alternatively, select the SQL text (Cmd+A selects the whole file), then press **Cmd+E, Cmd+E** on macOS to run that selection. SQLTools also provides query commands in the Command Palette; labels may vary slightly by extension version.

The configured connection is:

| Setting | This Mac |
|---|---|
| Server | `127.0.0.1` |
| Port | `5432` |
| Database | `local_talking_llm` |
| PostgreSQL user | `YOUR_POSTGRES_USER` |
| Password | Empty; the existing local server currently accepts this connection |

No password or API key is saved in this project connection.

## Teammates: adapt the connection to your own machine

The saved username above belongs to the Mac where this setup was created. It is not a shared team account. Each teammate needs a running local PostgreSQL server and their own database/login. Postgres.app is optional: PostgreSQL installed another way works too.

1. Follow the application's database setup and apply its Alembic migrations to your local database. From the project root and an environment with the declared dependencies installed, the migration command is `alembic upgrade head`. Configure your own `.env` first; do not run this against somebody else's database.
2. In SQLTools, edit the connection's server, port, database and username to match your own local installation. Use **Test Connection**, then save and connect.
3. If your server requires a password, choose **Ask on connect** or SQLTools' credential storage rather than saving a real password in `.vscode/settings.json`.
4. Your application connection is configured separately by `DATABASE_URL` in your local `.env`. SQLTools does not automatically read that URL. Point both connections to the same database if you want to inspect the running chatbot's records.

Changing shared workspace settings may appear as a Git change. Keep each person's private credentials out of commits. These settings do not share this Mac's database or its saved interview records with other computers.

## Where the answers are saved

| Table | Contents |
|---|---|
| `participants` | Participant identifiers and access-code hashes |
| `interview_sessions` | Interview sessions, guide information and status |
| `participant_turns` | Each saved question/answer turn; answer text is in `participant_response` |
| `interview_item_records` | Per-item outcomes such as answered/skipped and provisional ratings |
| `judgment_assessments` | Judgment Agent assessments and evidence information |
| `navigation_decisions` | Proposed, validated and executed navigation information |
| `system_events` | Technical events |
| `alembic_version` | Applied database migration version |

The application's recorder invokes database writes during turn processing. A query displays data already committed to PostgreSQL. After another answer is saved, rerun the query or refresh the table view to see it.

## Troubleshooting

- **Connection refused:** start PostgreSQL and check the configured port.
- **Role does not exist:** use your actual PostgreSQL login in SQLTools.
- **Password authentication failed:** supply the credentials for your own local server.
- **No tables:** check the selected database and whether its migrations have been applied.
- **No new answers:** confirm SQLTools and the chatbot point to the same database, and check whether the turn saved successfully.
- **Read-only project folder:** Antigravity must be able to write `.vscode/settings.json` to save workspace connections.
- **DuckDB reports that the table does not exist:** the separate DuckDB extension may also add **Run All**, **Peek**, or a `:memory:` selector above SQL files. Those controls use its DuckDB connection. For V6's PostgreSQL database, use SQLTools' **Run on active connection** with **V6 local PostgreSQL** selected instead.

Official SQLTools documentation: https://vscode-sqltools.mteixeira.dev/en/drivers/postgre-sql
