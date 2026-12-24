#!/usr/bin/env bash
# The official entrypoint wants a password for the superuser. This one is random and nobody
# keeps it: pg_hba.conf lets the superuser in only through the socket, without one.
set -euo pipefail
POSTGRES_PASSWORD=$(head -c 32 /dev/urandom | base64)
export POSTGRES_PASSWORD
exec docker-entrypoint.sh "$@"
