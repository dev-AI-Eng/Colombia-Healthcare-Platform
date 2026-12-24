#!/usr/bin/env bash
# Gives the owner and the backup account the passwords in this container's secrets: when the
# server is made, and when `deploy.sh secrets` brings new ones. main.py does the runtime's.
set -euo pipefail

psql -v ON_ERROR_STOP=1 -q -U postgres -d postgres <<'SQL'
\set owner_password `cat /run/secrets/postgres_password`
\set backup_password `cat /run/secrets/backup_db_password`
-- These statements hold two passwords, so nothing writes them down.
SET pgaudit.log = 'none';
SET log_statement = 'none';
SET log_min_error_statement = 'panic';
ALTER ROLE clinic_owner PASSWORD :'owner_password';
ALTER ROLE clinic_backup PASSWORD :'backup_password';
SQL
