# Clinic Scheduler

AI-powered appointment scheduling for small and medium clinics in Colombia.

The planned product sends patients appointment reminders on WhatsApp, understands text
and voice replies to confirm, cancel or reschedule, and offers new times from each
doctor's real availability. Every model-written message is checked by an independent
evaluator before it reaches a patient.

**Status: milestones M0 to M4 delivered; the Launch milestone (M5, M11 and M12) built and
waiting for its servers.** What is here:

- **M0 to M2**: the data model, encryption, audit log, spreadsheet importer, and the
  scheduling engine, whose double bookings are refused by the database.
- **M3 and M4**: the conversation (a generator that writes only courtesy wording while code
  renders every fact, a deterministic validator and an independent model as judge), the
  WhatsApp webhook and sender, reminders, the no-reply ladder (e-mail; SMS has no provider
  yet), voice, and the management reports.
- **M5, security**: accounts with a second factor, roles, who did each thing, the controlled
  export of complete data, the audit log's own download and its anchors outside the database.
- **M11, the panel**: agenda, patients, cases, settings, users, audit and exports, used from
  the dashboard, which is [its own repository](#the-dashboard).
- **M12, operations**: [`deploy/`](deploy/RUNBOOK.md), with staging and production,
  pipelines, backups, restores and alerts.

---

## Requirements

- Python 3.12 or newer
- PostgreSQL 16 or newer, running, with an account allowed to create databases and
  roles (the default `postgres` superuser is). The `btree_gist` extension ships with
  standard PostgreSQL installers.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.lock   # the exact versions CI tests with
pip install -e . --no-deps
cp .env.example .env              # then set POSTGRES_PASSWORD to your postgres password

python main.py
```

`main.py` is the single entry point in the root. Each step is safe to repeat:

```
[1/7] Database localhost:5432/clinic ...     created if missing
[2/7] Runtime role 'clinic_app' ...          created, or password aligned with .env
[3/7] Applying migrations ...
[4/7] Checkpoint schema ...                  LangGraph tables in the `conversation` schema
[5/7] Background job schema ...              Procrastinate tables in the `jobs` schema
[6/7] Seeding synthetic data ...             only into an empty database; see below
[7/7] API on http://127.0.0.1:8000
```

The first time, it also prints a link to activate the demo clinic's administrator: with the
[dashboard](#the-dashboard) running, open it, choose a password and add the second factor to an
authenticator app. Nothing with patients in it answers without signing in.

Then open http://127.0.0.1:8000/docs.

| Option | Effect |
|---|---|
| `--host`, `--port` | Bind address and port (default `127.0.0.1:8000`) |
| `--skip-seed` | Do not seed synthetic data |
| `--seed` | Seed synthetic data in `staging` or `production` (automatic only in `local` and `ci`) |
| `--no-serve` | Run every step except starting the API |
| `--reset-db` | Drop and recreate the database first. Refused unless `APP_ENV` is `local` or `ci` and `ALLOW_REAL_PATIENT_DATA=false` |
| `--reload` | Restart the API when source files change |

Without a PostgreSQL installed, `docker compose up -d` starts one for development. The whole
system in containers, as a server runs it, is `bash deploy/rehearse.sh`.

The background work (reminders, expired holds, the monitor) is a second process:

```bash
python -m src.scheduling.jobs worker
```

### The dashboard

A Next.js application in its own repository, `clinic-scheduler-web`. It is what clinics use;
the API sends no CORS headers and on a server cannot be reached from outside, apart from the
WhatsApp webhook.

### Synthetic data in every environment

Until the compliance gate is signed (`ALLOW_REAL_PATIENT_DATA=false`), every environment
holds synthetic data only, so every environment can be seeded:

| `APP_ENV` | Seeding | `/docs`, the plain import screens and `--reset-db` |
|---|---|---|
| `local`, `ci` | Automatic into an empty database | Enabled |
| `staging`, `production` | Only with `--seed` (and the `seed` extra installed) | Disabled |

Once `ALLOW_REAL_PATIENT_DATA=true`, seeding is refused everywhere, so synthetic records
never sit beside real ones. The seeder enforces this itself, not only `main.py`.

## Configuration

Settings are read from the environment, then `.env`, then one file per setting in the
directory named by `SECRETS_DIR` (the format Docker secrets, Kubernetes secret mounts and
Vault Agent produce). See [`.env.example`](.env.example) for every setting.

This file interface is how the secrets manager is wired in: whichever one the hosting
provider offers delivers its secrets as files into `SECRETS_DIR`, with no vendor SDK in the
code: [`deploy/setup_volumes.py`](deploy/setup_volumes.py) takes them as JSON from any
manager's command and gives each service only its own. Outside `local` and `ci` the application
refuses to start on a missing or placeholder secret.

Two database accounts are used on purpose:

| Account | Settings | Used by | Privileges |
|---|---|---|---|
| Owner | `POSTGRES_USER`, `POSTGRES_PASSWORD` | `main.py`, migrations | Creates the database, schema and runtime role |
| Runtime | `APP_DB_USER`, `APP_DB_PASSWORD` | The API and the seeder | Read and write application tables; only read and insert on the audit log |

In `staging` and `production` the application refuses to start if the encryption keys
are shorter than 32 characters or placeholders, if the runtime password is missing or a
placeholder, or if the connection to PostgreSQL could go unencrypted. The API and the worker
run there without the owner's password; only the migration step has it.

## Signing in, and who may do what

`POST /auth/sign-in` takes an e-mail and a password, `POST /auth/second-factor` the code of the
authenticator app, and the answer is a session cookie. The clinic is the account's: a request
that names another is refused, and PostgreSQL's row-level security would show it nothing anyway.

| Role | May |
|---|---|
| `staff` | Appointments, agendas, patients, cases, follow-up |
| `clinic_admin` | All of that, and reports, shared phones, imports, exports, the audit log, users and settings |

Five failed attempts lock an account for 15 minutes. Accounts are made by the clinic's
administrator, and the first one, or one that lost access, with
`python -m src.accounts.manage --help`. In synthetic-data mode `/docs` lists every route.

- Document and phone numbers show only their last four characters. One patient's contact is
  shown on request, and each time is an entry in the audit log.
- Complete data of many patients leaves in one way: an export, asked for by an administrator
  who gives a reason and signs in again, approved by a second one if the clinic has two and
  wants it, encrypted until it is downloaded, once, from a link that expires.
- Every read and write of a patient's data is recorded with who did it. `GET
  /review/audit-log/verify` checks the whole chain, against the database's anchors and the ones
  kept outside it; `python -m src.audit.check` does it without an account.

## What M0 guarantees, and the test that proves each

| Guarantee | Enforced by | Proven by |
|---|---|---|
| No overlapping active bookings or holds for a doctor, even under concurrent writes | PostgreSQL exclusion constraint | `tests/integration/test_constraints.py` |
| Every patient-data read through the API is audited | Repositories record each access | `tests/integration/test_review_api.py` |
| The application cannot rewrite the audit log | Runtime role granted only SELECT and INSERT; a trigger also rejects UPDATE and DELETE from any role | `tests/integration/test_migrations.py` |
| An altered audit entry, or one removed or inserted before the newest, is detected | SHA-256 hash chain covering every field except the entry's id and hashes | `tests/integration/test_audit_service.py` |
| Audit entries commit before the response is sent | Request session closes when the endpoint returns | `tests/unit/test_error_handling.py` |
| The database schema matches the models | Hand-written migration; tables, columns, indexes, keys, CHECK and exclusion constraints compared | `tests/integration/test_migrations.py` |
| Direct identifiers are stored as ciphertext | AES-256-GCM per column | `tests/integration/test_review_api.py`, `tests/unit/test_crypto.py` |
| Soft-deleted patients appear in no patient query | Repository filters | `tests/integration/test_review_api.py` |
| Nothing with patients answers without a session, and `/docs` is not served outside synthetic-data mode | The session dependency on every router; OpenAPI document not served | `tests/unit/test_review_access.py`, `tests/unit/test_error_handling.py` |
| A new route that serves patients without an audit entry fails the tests | Every route is found and called | `tests/integration/test_route_coverage.py` |
| Complete data does not leave without a second sign-in, a reason and one use | The export service | `tests/integration/test_data_exports.py` |
| No secrets in source control | gitleaks in CI and pre-commit | CI job `Secret scan` |

## M1: importing a clinic's spreadsheet

Upload the export a clinic already keeps — any column names, Spanish or English,
one sheet or eight — and the importer works out what each column is, converts
every row, shows what it found, and writes nothing until a person approves it.

Nothing is guessed and nothing is repaired. A value the file cannot settle
becomes a question for a human. A damaged document number or an unreachable
phone is flagged, never corrected: the nearest valid number belongs to somebody
else, and a reminder sent there discloses an appointment to the wrong person.

### Try it with three prepared files

```bash
python -m tests.fixtures.onboarding.generate_client_demo
python main.py --reset-db
```

Then open **http://localhost:8000/onboarding/demo** and drag in each file from
`tests/fixtures/onboarding/`. Each one shows a different thing the importer has
to get right:

| File | What it contains | What you should see |
|---|---|---|
| `A_mobiles_in_a_phone_column.xlsx` | 5 patients; one column headed `phone` holding mobile numbers | **Blocked**, with a question: the column was read as the landline but holds mobiles. Reminders only go to the mobile, so a person decides. One row is separately flagged for a number that is not assigned in Colombia. |
| `B_blank_optional_columns.xlsx` | 5 patients; most optional columns empty, as real clinic data is | **4 of 5 import.** A blank optional column is not a question — the clinic did not record the value. The one held back has a contact number that is present and wrong. |
| `C_english_headings.xlsx` | 3 sheets in English, with bare `date` and `time` columns | **All three sheets map with no corrections.** One row asks about a status that genuinely means different things in different clinics. |

`--reset-db` matters on a second run: without it the same document numbers match
existing records and you will see updates rather than new rows, which is correct
behaviour but confusing to read.

**On file C the commit writes `Appointments: 0`, and that is deliberate.**
Appointment rows are read, mapped and validated, but writing them needs the
booking transaction that arrives in M2 — writing them any other way would go
around the database constraint that makes double-booking impossible. The screen
says so rather than skipping them quietly.

### More files, and the harder cases

```bash
python -m tests.fixtures.onboarding.generate                 # 14 files, tidy to hostile
python -m tests.fixtures.onboarding.generate_name_shapes     # 4 name-export shapes
python -m tests.fixtures.onboarding.generate_platform_exports # 4 real-system shapes
```

These are **not** in the repository and must be generated: one of them is a zip
bomb, and generating them is what proves every value in them is invented. They
include files the importer must refuse (a zip bomb, an XXE document, an
executable renamed `.csv`) and files it must read anyway (a formula-injection
attempt kept as text, a workbook whose declared size understates it by 4,999
rows).

Three surfaces drive the same API: `/onboarding/demo` for a clean walkthrough,
`/onboarding/test-console` for diagnostics with every internal number, and
`/docs` for the raw API.

## Tests and checks

```bash
pytest -q                                   # unit and integration tests
python -m tests.integration.test_route_coverage   # the audit coverage report, route by route
bash deploy/rehearse.sh                     # the deployment, in Docker, from nothing
ruff check . && ruff format --check .       # lint and formatting
mypy src main.py                            # strict type checking
```

Integration tests never touch the application database. They drop, recreate and
provision a separate `clinic_test` database at the start of each run, using the same
steps as `main.py`. If PostgreSQL is unreachable they are skipped and the reason is shown.

## Layout

```
main.py              entry point
src/bootstrap.py     database, runtime role, migrations
src/accounts/        users, sessions, passwords, second factor; the operator's commands
src/exports/         the controlled export of complete data
src/core/            settings, database, encryption, logging, pagination, time zone
src/audit/           audit context, access log model, recording and verification
src/registry/        clinics, locations, doctors, patients
src/identity/        phone bindings, consents
src/scheduling/      appointment types, availability, appointments
src/conversation/    conversation graph, templates, safety gate, checkpoint storage
src/channels/        WhatsApp, email and speech providers; the 24-hour window
src/workers/         reminders, the no-reply ladder and the monitor
src/devdata/         synthetic data seeder
src/api/             application factory, sign-in, middleware, health, review API, webhook
migrations/          Alembic migrations
deploy/              servers, pipelines' commands, backups, runbook
tests/               unit/ and integration/
```

## Known limitations

- The API is one process. The request limits, the live updates and the open imports live in its
  memory; `src/core/ratelimit.py` is where a shared backend would plug in first.
- Patient data must not be stored in a conversation channel whose value is a bare string, number
  or boolean: LangGraph writes those into the `checkpoints` row without consulting the encrypting
  serializer. Structured values are encrypted.
- The checkpoint retention sweep runs in the background worker (`python -m src.scheduling.jobs
  worker`, every five minutes) with the other sweeps; it does not run unless the worker does.
- The audit chain is anchored every hour, so up to an hour of the newest entries is not yet
  witnessed. What makes a rewritten chain visible is the copy of the anchors in a bucket with a
  retention lock, which the server's operator has to provide (`deploy/RUNBOOK.md`).
- SMS has no provider, so its switch in a clinic's settings changes nothing yet.
- The document type list follows MinSalud's Documento Técnico 1 under Resolución 948 de 2026.
  That table now lives outside the resolution and can change without a new norm, so it needs
  re-checking before real clinic files are imported.

## License

Proprietary. All rights reserved.
