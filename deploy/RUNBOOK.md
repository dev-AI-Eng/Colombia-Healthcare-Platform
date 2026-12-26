# Runbook: staging and production

One Linux server for staging, another for production. On each, everything is a container described in [`compose.yml`](compose.yml) and changed only through [`deploy.sh`](deploy.sh). All of it can be tried on any machine with Docker, with invented data, before touching a server:

```bash
bash deploy/rehearse.sh
```

It installs the system from nothing, checks the locks, makes a backup, restores it into a second empty server, deploys a version that fails and comes back from it, changes the passwords and certificates, and looks for every secret in every log, image and definition. It ends with an error if one promise was not kept.

Contents: [What runs](#what-runs) · [First installation](#first-installation) · [Pipelines](#pipelines) · [Deploying](#deploying) · [Going back](#going-back) · [Backups and restoring](#backups-and-restoring) · [Secrets and keys](#secrets-and-keys) · [Accounts](#accounts) · [Alertas](#alertas) · [Regular work](#regular-work)

## What runs

| Service | What it is | Reached from |
|---|---|---|
| `caddy` | The only door: public TLS, HTTP to HTTPS, request size limits. `/webhooks/whatsapp` goes to the API and everything else to the dashboard | The internet, ports 80 and 443 |
| `web` | The dashboard and the landing page (its own repository) | `caddy` |
| `api` | The API. One process: the live updates, the open imports and the request limits are kept in its memory | `web`, and `caddy` for the webhook |
| `worker` | Reminders, the no-reply ladder, expired holds, the monitor | Nobody |
| `db` | PostgreSQL 17 with pgAudit | `api`, `worker`, `backup` |
| `backup` | An encrypted copy every hour, and what leaves the server | Nobody |

Every connection between them is TLS with the certificate checked, by an authority made on the server whose key is thrown away once it has signed. PostgreSQL has no way to the internet. No container runs as root, can write its own files or holds a secret that it does not use.

## First installation

Needed: a Linux server (4 GB of memory, 2 processors and 80 GB of disk are enough for the first clinics) with Docker 26 or later and an encrypted disk; a domain; a bucket for the backups and another with a retention lock for the audit anchors, both outside the provider's account that holds the server if possible; a secrets manager; an SMTP account.

1. **Domain.** Point its `A` record at the server. Open ports 80 and 443 to everybody, and 22 only to where you and the pipelines connect from.
2. **Encrypted disk.** Turn the provider's volume encryption on when the server is created. This is what encrypts the database at rest beneath the columns that the application already encrypts.
3. **Account and files.** As an account that belongs to the `docker` group:
   ```bash
   sudo install -d -o "$USER" /srv/clinic && cd /srv/clinic
   docker login ghcr.io                         # a token that can only read packages
   docker run --rm --entrypoint tar ghcr.io/OWNER/clinic-api:COMMIT -cf - deploy | tar -xf -
   mkdir -p deploy/server && cp deploy/settings.env.example deploy/server/settings.env
   ```
4. **Backup key.** On your own computer, never on the server: `age-keygen -o clinic-production.key`. The line `public key: age1…` goes in `BACKUP_RECIPIENT`. The file is what reads every backup: keep two copies, in two places, with two people.
5. **Secrets.** Create them in the secrets manager, a different set for each environment ([the list](#secrets-and-keys)), and write in `SECRETS_COMMAND` the command that prints them.
6. **Settings.** Fill `deploy/server/settings.env`.
7. **Install.** `deploy.sh postgres COMMIT`, then `deploy.sh api COMMIT`, then `deploy.sh web COMMIT` (each repository has its own commits). In staging, `deploy.sh seed`.
8. **First clinic.**
   ```bash
   deploy/deploy.sh compose exec api python -m src.accounts.manage create-clinic \
     --name "…" --phone "+57…" --address "…" --admin-name "…" --admin-email "…"
   deploy/deploy.sh compose exec api python -m src.accounts.manage connect-whatsapp --clinic ID --number-id ID
   ```
   The first command prints a link that works once. Give it to the administrator by a channel you trust; they choose their password and add the second factor.
9. **WhatsApp.** In Meta's app, set the callback address `https://DOMAIN/webhooks/whatsapp` and the same verify token as the secret.
10. **Outside alarm.** Create a check at a service that writes to you when an address stops being called (every 5 minutes, 15 of grace) and put its address in `HEARTBEAT_URL`. It is what tells you that the server itself is gone.

`ALLOW_REAL_PATIENT_DATA` stays `false` until the compliance checklist is signed. With `true`, the simulator and the invented data are refused.

## Pipelines

`.github/workflows/ci.yml` runs on every push: secret scan, lint with the security rules, types, every test, known vulnerabilities, licences, a scan of the images and this folder, and the rehearsal. After a merge to `main` it publishes the images by commit and deploys staging. `.github/workflows/production.yml` is started by hand. The dashboard's repository has the same two.

In each repository, under Settings → Secrets and variables → Actions:

| Name | Kind | Value |
|---|---|---|
| `STAGING_HOST`, `PRODUCTION_HOST` | variable | `account@server` |
| `STAGING_DOMAIN`, `PRODUCTION_DOMAIN` | variable | The public names |
| `STAGING_KNOWN_HOSTS`, `PRODUCTION_KNOWN_HOSTS` | variable | `ssh-keyscan server`, compared with the provider's console |
| `PRODUCTION_APPROVERS` | variable | GitHub names that may deploy to production, separated by commas |
| `WEB_IMAGE` | variable, API only | `ghcr.io/OWNER/clinic-web`, once that package gives this repository read access |
| `STAGING_SSH_KEY`, `PRODUCTION_SSH_KEY` | secret | Private keys made for this and nothing else |

On the server, the public half goes in `~/.ssh/authorized_keys` tied to one command, so that a stolen key can only choose among versions already published:

```
restrict,command="/srv/clinic/deploy/ssh-command.sh" ssh-ed25519 AAAA… pipeline
```

Protect `main` (pull requests only, the checks required). Keep each SSH key in its environment (Settings → Environments → `staging`, `production`), with the branch limited to `main`; in a private repository that needs GitHub's Pro or Team plan. **Kept as repository secrets, anybody who can push any branch can read them and reach production**, so then the right to push is as sensitive as the server's. GitHub's own required reviewers need its Enterprise plan in a private repository; that is why the list of approvers is checked by the workflow.

## Deploying

A merge to `main` deploys staging. Look at it there. Then Actions → Production → Run workflow, with the commit that staging runs and the word `production`. It is refused if the person is not on the list, if the branch is not `main` or if staging runs something else.

On the server, `deploy.sh api COMMIT` copies the database, applies the migrations with the only account that can, starts the new version and waits until it answers. If a step fails, the version before is running again when the command ends, and it ends with an error. Patients' messages that arrive in the seconds between are sent again by Meta.

A migration is never undone. So each one has to leave the previous version working: add in one release, remove in a later one. **The first installation is the baseline**: migrations 0022, 0023 and 0025 change columns that M4's code used, so nothing older than Launch can run on this database.

The database server changes separately and rarely: `deploy.sh postgres COMMIT`. It stops the system for some seconds.

## Going back

`deploy.sh rollback api` or `rollback web`, or the same from the Production workflow. The database stays as it is.

## Backups and restoring

Every hour at minute 10, and before every migration, the whole database is copied, encrypted for the key that is not on the server, and sent to `BACKUP_REMOTE`. The last 24 are kept, one of each of the last 30 days and one of each of the last 12 months. At most one hour of work can be lost.

With them go, each finished day, PostgreSQL's session log (30 days on the server; for the bucket, set a lifecycle rule with the time your counsel says), and, every hour, the audit log's anchors to `ANCHOR_REMOTE`.

That second bucket needs a retention lock in compliance mode (for S3: Object Lock, with a default retention of a year). Without it, whoever has the server's credentials could rewrite the witness too.

**A backup does not contain** `PHI_ENCRYPTION_KEY`, `PHI_BLIND_INDEX_KEY` or `AUDIT_CHAIN_KEY`. Without the first, the names, documents and phones in it cannot be read by anybody, ever. Keep a copy of the three where the backup key is.

**Restoring**, on a new server prepared up to step 6 with the same three keys:

```bash
deploy/deploy.sh postgres COMMIT
deploy/deploy.sh prepare COMMIT
deploy/restore.sh clinic-….dump.age clinic-production.key
deploy/deploy.sh api COMMIT && deploy/deploy.sh web COMMIT
```

`restore.sh` refuses a database that holds anything, checks every entry of the audit log and says how many clinics, patients and appointments came back. Afterwards, compare with the anchors of the locked bucket:

```bash
deploy/deploy.sh compose cp anchors-from-the-bucket api:/tmp/anchors
deploy/deploy.sh compose exec api python -m src.audit.check --anchors /tmp/anchors
```

`MISSING` is expected here when the bucket has an anchor newer than the copy: those entries were written after it and are lost with the old server. Write down the number it gives and the date. `CHANGED`, `REMOVED` or `REWRITTEN` are never expected. Then give `ANCHOR_REMOTE` a new folder in the same bucket: this server uses again the numbers of the lost entries, and the two series must not be mixed.

## Secrets and keys

`SECRETS_COMMAND` prints one JSON object. Generate each with `openssl rand -base64 48`, except those a provider gives.

| Name | Used by | If it changes |
|---|---|---|
| `POSTGRES_PASSWORD`, `APP_DB_PASSWORD`, `BACKUP_DB_PASSWORD` | Migrations; API and worker; backup | Change it in the manager, then `deploy.sh secrets` |
| `PHI_ENCRYPTION_KEY`, `PHI_BLIND_INDEX_KEY` | API, worker | **Never change them alone.** What is already stored could not be read or found. There is no re-encryption command |
| `AUDIT_CHAIN_KEY` | API, worker | The same: the entries already written would stop matching |
| `WHATSAPP_APP_SECRET`, `WHATSAPP_VERIFY_TOKEN`, `WHATSAPP_ACCESS_TOKEN` | API; the last one also the worker | `deploy.sh secrets` |
| `OPENAI_API_KEY`, `GROQ_API_KEY`, `SPEECH_TO_TEXT_API_KEY`, `TEXT_TO_SPEECH_API_KEY`, `DOCUMENT_OCR_API_KEY` | API | `deploy.sh secrets`. All optional |
| `SMTP_PASSWORD` | Worker | `deploy.sh secrets` |
| `RCLONE_CONFIG` | Backup | `deploy.sh secrets`. The whole rclone file, with a destination for each bucket |

A misspelt or missing name stops the command before anything changes, and no value is ever printed. On the server they are files that only each service's account can open, inside Docker's own folder, on the encrypted disk.

If a secret is exposed: make a new one at its provider, `deploy.sh secrets`, revoke the old one, and read the audit log and the session log since the exposure.

`deploy.sh certificates` replaces the internal certificates (they last ten years). The public one renews by itself.

## Accounts

The clinic's administrator manages everybody else from Configuración → Usuarios. What only the operator can do, always after confirming by another channel who is asking:

```bash
deploy/deploy.sh compose exec api python -m src.accounts.manage clinics
deploy/deploy.sh compose exec api python -m src.accounts.manage invite --clinic ID --name "…" --email "…"
deploy/deploy.sh compose exec api python -m src.accounts.manage restore-access --email "…" --verified-by "who checked who they are, and how"
deploy/deploy.sh compose exec api python -m src.accounts.manage drop-second-approver --clinic ID --verified-by "who agreed, and how"
```

Each leaves its entry in the audit log. The operator never needs, and has no command for, a clinic's patients: if an administrator lost access and needs a data export, restore the account and they do it.

Things an administrator should know:

- An export is handed over once. If the download was interrupted, request it again.
- An administrator can turn on the rule of the second approver and only the operator can turn it off, after confirming it with another administrator of the clinic. The approver's access has to be at least three days older than the request, so a new or reset account cannot approve at once.
- `/review/audit-log/verify` checks the chain of the whole platform, because the chain is one. It says whether it is intact and nothing about other clinics.

## Video consultations and scanned pages

Both are off until configured in `settings.env`, then `deploy.sh api COMMIT` again.

- **Video.** `TELEMEDICINE_PROVIDER=jitsi` and `TELEMEDICINE_BASE_URL=https://…`, the address of a Jitsi Meet server the clinic runs or contracts under a data-processing agreement, never a public one. Turn on its [secure domain](https://jitsi.github.io/handbook/docs/devops-guide/secure-domain/), with an account for each doctor: only they open a room, and the patient waits. The links go by e-mail with the `SMTP_*` settings; without them staff copy each link from Teleconsulta.
- **Scanned pages.** `DOCUMENT_OCR_MODEL`, `DOCUMENT_OCR_BASE_URL` and the secret `DOCUMENT_OCR_API_KEY`. Measure the model before choosing it, with pages that are nobody's record: `python -m src.documents.evaluate_ocr FOLDER --threshold 95`.

## Alertas

The monitor runs every 5 minutes, writes to `ALERT_EMAIL_TO` when something starts failing, once a day while it lasts, and when it is over. `deploy.sh compose exec worker python -m src.workers.monitor` runs it now.

| Alerta | Qué significa | Qué hacer |
|---|---|---|
| Las tareas automáticas están atrasadas o fallan | Recordatorios y limpieza no corren a tiempo | `compose logs --tail 200 worker`. Si está detenido: `compose up -d worker`. Un recordatorio atrasado sale en la siguiente vuelta |
| El evaluador rechaza demasiados mensajes | Más del 30 % de los borradores no pasó la revisión, o el proveedor no responde | Los pacientes reciben el texto aprobado y el caso pasa al personal, así que nada inseguro salió. Revise la clave y el estado del proveedor, y si `EVALUATOR_MODEL` sigue existiendo |
| Las notas de voz no se están entendiendo | Más de la mitad de las notas de un día no se pudo usar | Se pide a los pacientes que escriban. Revise el proveedor de voz |
| Hay mensajes que no salen | WhatsApp o el correo rechazó tres o más en una hora | `compose logs worker api`, eventos `reminder.send_failed`, `whatsapp.reply_failed`, `video_link.send_failed` y `no_response.fallback_failed`. Revise el token de Meta, el límite diario del número y las plantillas |
| El sistema está fallando | Cinco o más errores inesperados en una hora | `compose logs --tail 500 api`, evento `unhandled_exception`; cada uno trae el id de la solicitud. Si empezó con una versión nueva: `deploy.sh rollback api` |
| La copia de seguridad no está al día | No hubo copia en 3 horas, falló o no salió del servidor | `compose logs --tail 50 backup` y luego `compose run --rm backup backup.sh once`. Suele ser la clave del almacenamiento o el disco |
| El disco se está llenando | Más del 85 % | `docker system df`. Las versiones viejas se borran con `docker image prune -a`, que no toca los datos |
| La constancia externa de la bitácora falta o no coincide | No se pudo escribir la constancia en 3 horas, o la bitácora ya no tiene un registro que la constancia vio | Si dice que alguien borró o cambió registros, siga el último párrafo de esta sección. Si no: `compose logs worker`, evento `monitor.anchor_failed`. Hasta resolverlo, una alteración de lo más nuevo podría no verse |

Silence is an alarm as well: if the outside service says the calls stopped, the worker or the server is down. `deploy.sh compose ps`, then `deploy.sh compose up -d`.

If **`/auditoría` says that the chain is not intact**, do not restart or repair anything: copy the server's disk, take the anchors from the locked bucket and call whoever answers for the data. It means that somebody changed the log without going through the application.

## Regular work

| When | What |
|---|---|
| Every week | Merge the security updates; read the approvals and unmasked exports in the audit log |
| Every month | `deploy.sh postgres` with the newest commit, for PostgreSQL's fixes; the server's own updates; the newest Caddy release in `compose.yml` (what 2.11.9 has pending is in `.trivyignore.caddy`, and fails CI after its date) |
| Every quarter | Restore the newest backup into a spare server and write down the date and the result |
| Every year | Check that the bucket's retention, the domain and the backup key's two copies are where they should be |
| When the exceptions in `ci.yml` get a fix | Remove them. `test_dependencies.py` fails when the version changes |

Two limits worth knowing. The API is one process on purpose: a second one needs the request limits and live updates moved to shared storage first. And closed sessions are kept (about 4 MB for a clinic in a year): nothing deletes them yet.
