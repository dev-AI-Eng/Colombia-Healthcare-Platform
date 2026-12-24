#!/usr/bin/env bash
# Put a copy back, on a server whose database is empty.
#
#   deploy.sh postgres <version>; deploy.sh prepare <version>
#   restore.sh <clinic-….dump.age> <file with the private key>
#
# For a lost server, and for the test every quarter (RUNBOOK.md). It refuses a database that
# holds anything: to go back in time on a live server, set up a second one and compare first.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
if [ $# -ne 2 ] || [ ! -f "$1" ] || [ ! -f "$2" ]; then
  echo "usage: restore.sh <copy> <private key file>" >&2
  exit 2
fi
clinic() { "$HERE/deploy.sh" compose "$@"; }
ask() { clinic exec -T db psql -U postgres -d clinic -AtXq -c "$1"; }

if [ -n "$(ask "SELECT 1 FROM pg_namespace WHERE nspname = 'app'")" ]; then
  echo "This database is not empty. Nothing was changed." >&2
  exit 1
fi

echo "==> restoring $(basename "$1")"
# The key travels in the environment of a container that lives as long as this line.
AGE_IDENTITY=$(cat "$2")
export AGE_IDENTITY
# shellcheck disable=SC2016 # expanded in the container, not here
clinic run --rm -T --no-deps -e AGE_IDENTITY backup \
  bash -c 'age --decrypt -i <(printf "%s\n" "$AGE_IDENTITY") -' < "$1" \
  | clinic exec -T db pg_restore -U postgres -d clinic --exit-on-error --single-transaction
unset AGE_IDENTITY

echo "==> accounts, and any migration newer than the copy"
clinic run --rm -T migrate
echo "==> the audit log"
clinic run --rm -T --no-deps api python -m src.audit.check
echo "==> what came back"
ask "SELECT 'clinics: ' || (SELECT count(*) FROM app.clinics)
       || ', patients: ' || (SELECT count(*) FROM app.patients)
       || ', appointments: ' || (SELECT count(*) FROM app.appointments)"
