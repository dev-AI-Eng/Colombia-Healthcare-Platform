#!/usr/bin/env bash
# The whole deployment, on this machine, with invented data and secrets made for the occasion.
#
#   bash deploy/rehearse.sh                builds the images, checks everything, leaves nothing
#   KEEP=1 bash deploy/rehearse.sh         leaves it running, and says how to open it
#   API_FROM=image WEB_FROM=image ...      checks images that are already built
#
# Each line of the output is a promise of RUNBOOK.md and docs/ARCHITECTURE.md that was tried
# and not read about. Ends with 1 if one of them was not kept.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
WEB_SOURCE=${WEB_SOURCE:-$ROOT/../clinic-scheduler-web}
HTTP=${HTTP_PORT:-8480} HTTPS=${HTTPS_PORT:-8443}
DOMAIN=clinic.localhost
SITE=https://$DOMAIN:$HTTPS
WORK=$(mktemp -d)
FAILED=0

say() { printf '\n== %s\n' "$*"; }
check() { # what, command...
  local what=$1
  shift
  if "$@" > "$WORK/last" 2>&1; then
    printf '   ok      %s\n' "$what"
  else
    printf '   FAILED  %s\n' "$what"
    tail -12 "$WORK/last" | sed 's/^/           /'
    FAILED=$((FAILED + 1))
  fi
}
refused() { ! "$@"; }
says() { local text=$1; shift; "$@" > "$WORK/said" 2>&1 || true; cat "$WORK/said"; grep -qi -- "$text" "$WORK/said"; }
one() { CLINIC_PROJECT=clinic-rehearsal bash "$WORK/one/deploy.sh" "$@"; }     # the environment
two() { CLINIC_PROJECT=clinic-rehearsal-two bash "$WORK/two/deploy.sh" "$@"; } # a clean one

clean() {
  local status=$?
  if [ -n "${KEEP:-}" ] && [ -f "$WORK/ready" ]; then
    echo "Running at $SITE. To remove it: docker compose -p clinic-rehearsal down -v"
    echo "Its files: $WORK"
  else
    for environment in one two; do
      [ ! -f "$WORK/$environment/server/settings.env" ] || $environment compose --profile once down -v --remove-orphans -t 3
    done > /dev/null 2>&1 || true
    rm -rf "${WORK:?}"
  fi
  exit $status
}
trap clean EXIT

# ---- images -------------------------------------------------------------------
say "images"
if [ -n "${API_FROM:-}" ]; then
  docker tag "$API_FROM" clinic-rehearsal/api:one
else
  docker build -q --target runtime -t clinic-rehearsal/api:one "$ROOT"
fi
docker build -q --target seed -t clinic-rehearsal/api:one-seed "$ROOT"
docker build -q --target db -t clinic-rehearsal/postgres:one "$ROOT/deploy/postgres"
docker build -q --target backup -t clinic-rehearsal/backup:one "$ROOT/deploy/postgres"
if [ -n "${WEB_FROM:-}" ]; then
  docker tag "$WEB_FROM" clinic-rehearsal/web:one
else
  docker build -q -t clinic-rehearsal/web:one "$WEB_SOURCE"
fi
docker tag clinic-rehearsal/api:one clinic-rehearsal/api:two
# A version that starts and dies.
printf 'FROM clinic-rehearsal/api:one\nCMD ["python", "-c", "raise SystemExit(3)"]\n' \
  | docker build -q -t clinic-rehearsal/api:broken - > /dev/null

# ---- secrets nobody will use again --------------------------------------------
random() { head -c 32 /dev/urandom | base64 | tr -d '/+=\n'; }
docker run --rm clinic-rehearsal/backup:one age-keygen > "$WORK/identity" 2> /dev/null
RECIPIENT=$(sed -n 's/^# public key: //p' "$WORK/identity" | tr -d '\r')
VERIFY=$(random)
cat > "$WORK/secrets.json" <<JSON
{
  "POSTGRES_PASSWORD": "$(random)", "APP_DB_PASSWORD": "$(random)", "BACKUP_DB_PASSWORD": "$(random)",
  "PHI_ENCRYPTION_KEY": "$(random)", "PHI_BLIND_INDEX_KEY": "$(random)", "AUDIT_CHAIN_KEY": "$(random)",
  "WHATSAPP_APP_SECRET": "$(random)", "WHATSAPP_VERIFY_TOKEN": "$VERIFY",
  "RCLONE_CONFIG": "[elsewhere]\ntype = alias\nremote = /backups/elsewhere\n"
}
JSON
# One value a line, to look for afterwards where none may be.
grep -oE '"[A-Za-z0-9]{35,}"' "$WORK/secrets.json" | tr -d '"' > "$WORK/values"

environment() { # name subnet
  mkdir -p "$WORK/$1/server"
  tar -C "$ROOT/deploy" --exclude ./server --exclude ./.new -cf - . | tar -xf - -C "$WORK/$1"
  cat > "$WORK/$1/server/settings.env" <<ENV
APP_ENV=staging
DOMAIN=$DOMAIN
CADDY_TLS=internal
SITE_ROBOTS=noindex
HTTP_BIND=127.0.0.1
HTTP_PORT=$HTTP
HTTPS_PORT=$HTTPS
FRONT_SUBNET=$2
API_IMAGE=clinic-rehearsal/api
WEB_IMAGE=clinic-rehearsal/web
POSTGRES_IMAGE=clinic-rehearsal/postgres
BACKUP_IMAGE=clinic-rehearsal/backup
SECRETS_COMMAND=cat "$WORK/secrets.json"
BACKUP_RECIPIENT=$RECIPIENT
BACKUP_REMOTE=elsewhere:copies
ANCHOR_REMOTE=elsewhere:anchors
ENV
}
environment one 172.31.251.0/24
environment two 172.31.252.0/24

# ---- a first installation -------------------------------------------------------
say "first installation"
one postgres one > /dev/null
check "the API is installed on an empty server" one api one
check "the dashboard is installed" one web one
[ $FAILED -eq 0 ] || exit 1 # nothing below means anything without them
check "invented data" one seed
manage() { one compose exec -T api python -m src.accounts.manage "$@"; }
CLINIC=$(manage clinics | grep -oE '[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}' || true)
check "the first administrator gets a link to this site" says "https://$DOMAIN/activate#" \
  manage invite --clinic "$CLINIC" --name "Persona Ensayo" --email ensayo@clinica.example

one compose exec -T caddy sh -c 'cat /data/caddy/pki/authorities/local/root.crt' > "$WORK/root.crt"
# --ssl-no-revoke is for Windows, whose curl asks a certificate made here for its revocation list.
get() { curl -sS --ssl-no-revoke --max-time 15 --cacert "$WORK/root.crt" \
  --resolve "$DOMAIN:$HTTPS:127.0.0.1" --resolve "$DOMAIN:$HTTP:127.0.0.1" "$@"; }
code() { get -o /dev/null -w '%{http_code}' "$@"; }
answers() { local expected=$1; shift; local got; got=$(code "$@"); echo "answered $got"; [ "$got" = "$expected" ]; }

say "the only door"
check "http goes to https" answers 308 "http://$DOMAIN:$HTTP/"
check "the landing page is served over TLS" answers 200 "$SITE/"
check "browsers are told to use https only" says 'strict-transport-security: max-age=31536000' get -I "$SITE/"
check "staging is not for search engines" says 'x-robots-tag: noindex' get -I "$SITE/"
check "a page without a session goes to sign in" answers 307 "$SITE/patients"
for path in /healthz /readyz /openapi.json /auth/session /review/patients; do
  check "the API's $path cannot be reached" refused says '"status"\|"detail"\|"openapi"' get "$SITE$path"
done
check "Meta's address answers its verification" says '^1234$' \
  get "$SITE/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=$VERIFY&hub.challenge=1234"
check "and refuses a message without its signature" answers 403 -X POST -d '{}' "$SITE/webhooks/whatsapp"
head -c 1500000 /dev/zero > "$WORK/large"
check "more than 1 MB is refused outside the import" answers 413 -X POST --data-binary "@$WORK/large" "$SITE/sign-in"

say "TLS behind the door"
query='psql -h db -U clinic_backup -d clinic -Atc "SELECT 1"'
as_backup() { one compose run --rm -T --no-deps backup bash -c "PGPASSWORD=\$(cat /run/secrets/backup_db_password) $1 $query"; }
check "PostgreSQL answers with its certificate checked" says '^1$' as_backup "PGSSLMODE=verify-full PGSSLROOTCERT=/certs/ca.pem"
check "PostgreSQL refuses a connection without TLS" says 'no encryption' as_backup "PGSSLMODE=disable"
check "the superuser cannot come in from the network" says 'pg_hba.conf rejects' \
  one compose run --rm -T --no-deps backup bash -c 'PGPASSWORD=x PGSSLMODE=require psql -h db -U postgres -d clinic -c "SELECT 1"'
probe() { one compose exec -T api python -c "
import http.client, sys
c = http.client.$1('$2', $3, timeout=4)
c.request('GET', '/'); print(c.getresponse().status)"; }
check "the API does not speak plain http" refused says '^[1-5][0-9][0-9]$' probe HTTPConnection api 8000
check "the dashboard does not speak plain http" refused says '^[1-5][0-9][0-9]$' probe HTTPConnection web 3000
check "the database has no way out to the internet" refused \
  one compose exec -T db timeout 4 bash -c 'exec 3<>/dev/tcp/1.1.1.1/443'

say "least privilege"
hardened() {
  local id bad=0
  for id in $(one compose ps -q); do
    docker inspect --format \
      '{{.Name}} user={{.Config.User}} readonly={{.HostConfig.ReadonlyRootfs}} drop={{.HostConfig.CapDrop}} privileged={{.HostConfig.Privileged}}' "$id" \
      | grep -E 'user=([1-9][0-9]*|app|node|postgres)[: ].*readonly=true drop=\[ALL\] privileged=false' \
      || { docker inspect --format '{{.Name}} {{.Config.User}}' "$id"; bad=1; }
  done
  return $bad
}
check "every service: not root, read-only, no capabilities" hardened
check "the API has its own password" one compose exec -T api python -c "open('/run/secrets/app_db_password')"
check "the API does not have the owner's password" refused one compose exec -T api python -c "open('/run/secrets/postgres_password')"
check "nor the backups' keys" refused one compose exec -T api python -c "open('/run/secrets/rclone_config')"
check "the production image cannot invent data" refused docker run --rm clinic-rehearsal/api:one python -c "import faker"

say "copies, and the witnesses"
check "a copy is made and leaves the server" says 'clinic-.*dump.age' one compose run --rm -T backup backup.sh once
check "the monitor runs and leaves an anchor" one compose exec -T worker python -m src.workers.monitor
check "the next copy takes the anchor away" one compose run --rm -T backup \
  bash -c 'backup.sh once && ls /backups/elsewhere/anchors/anchor-*.json && grep "\"copied\": true" /status/backup.json'
session_log() { one compose exec -T db bash -c 'cat /var/log/clinic/*.log'; }
session_log > "$WORK/session.log"
check "the session log has who changed the tables" grep -qE 'user=clinic_owner.*AUDIT: SESSION.*CREATE TABLE' "$WORK/session.log"
check "and what the application wrote" grep -qE 'user=clinic_app.*AUDIT: SESSION.*INSERT INTO app\.' "$WORK/session.log"
check "and who connected" grep -q 'connection authorized: user=clinic_backup' "$WORK/session.log"

say "a restore into a clean server"
# shellcheck disable=SC2016 # expanded in the container, not here
one compose run --rm -T --no-deps backup bash -c 'cat "$(ls /backups/clinic-*.dump.age | tail -1)"' > "$WORK/copy.dump.age" 2> /dev/null
check "the copy cannot be read without the key" refused grep -aq 'PGDMP\|CREATE TABLE' "$WORK/copy.dump.age"
two postgres one > /dev/null
check "a new server up to an empty database" two prepare one
restore() { CLINIC_PROJECT=clinic-rehearsal-two bash "$WORK/two/restore.sh" "$WORK/copy.dump.age" "$WORK/identity"; }
check "the copy is restored and its audit log is intact" says '^intact' restore
grep '^clinics:' "$WORK/said" | sed 's/^/           /' || true
counts='SELECT (SELECT count(*) FROM app.patients), (SELECT count(*) FROM app.appointments), (SELECT count(*) FROM app.users)'
count() { "$1" compose exec -T db psql -U postgres -d clinic -Atc "$counts"; }
same() { local a b; a=$(count one); b=$(count two); echo "$a and $b"; [ "$a" = "$b" ] && [ "${a%%|*}" -gt 0 ]; }
check "with every patient, appointment and account" same
check "a database that holds something is never restored over" says 'not empty' restore
check "the API runs on what was restored" two api one
two compose --profile once down -v -t 3 > /dev/null 2>&1

say "a version that fails, and the way back"
check "a broken version is refused" refused one api broken
check "the version before it is running again" says 'API_TAG=one$' one status
check "and answering" answers 403 -X POST -d '{}' "$SITE/webhooks/whatsapp"
check "a good version replaces it" one api two
check "and can be taken back" one rollback api
check "to the one before" says 'API_TAG=one$' one status
only() { SSH_ORIGINAL_COMMAND=$1 CLINIC_PROJECT=clinic-rehearsal bash "$WORK/one/ssh-command.sh"; }
check "the pipeline's key can ask what runs" says 'API_TAG=one$' only status
check "and cannot do anything else" refused only 'compose exec db psql'
check "nor smuggle a second command" refused only 'status; id'

one compose --profile once logs --no-color > "$WORK/everything" 2>&1 # the next step replaces the containers
say "new passwords and certificates"
sed -i "s/\"APP_DB_PASSWORD\": \"[^\"]*\"/\"APP_DB_PASSWORD\": \"$(random)\"/; s/\"BACKUP_DB_PASSWORD\": \"[^\"]*\"/\"BACKUP_DB_PASSWORD\": \"$(random)\"/" "$WORK/secrets.json"
grep -oE '"[A-Za-z0-9]{35,}"' "$WORK/secrets.json" | tr -d '"' >> "$WORK/values"
check "the passwords are changed" one secrets
check "the certificates are changed" one certificates
check "the site answers afterwards" answers 200 "$SITE/"
check "and a copy can still be made" one compose run --rm -T backup backup.sh once

say "no secret where it can be read"
everywhere() {
  one compose --profile once logs --no-color
  one compose ps -aq | xargs docker inspect
  local image
  for image in api:one api:one-seed web:one postgres:one backup:one; do
    docker history --no-trunc "clinic-rehearsal/$image"
    docker inspect "clinic-rehearsal/$image"
  done
  session_log
  one compose config
}
everywhere >> "$WORK/everything" 2>&1
check "the search finds them where they are" grep -qFf "$WORK/values" "$WORK/secrets.json"
check "not in $(wc -l < "$WORK/everything" | tr -d ' ') lines of logs, definitions and images" \
  refused grep -cFf "$WORK/values" "$WORK/everything"
check "the door's log has the address" grep -aq '/webhooks/whatsapp?"' "$WORK/everything"
check "and not what was asked for in it" refused grep -a 'hub.challenge' "$WORK/everything"

touch "$WORK/ready"
say "$([ $FAILED -eq 0 ] && echo 'every check passed' || echo "$FAILED check(s) FAILED")"
[ $FAILED -eq 0 ]
