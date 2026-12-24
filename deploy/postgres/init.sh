#!/usr/bin/env bash
# Once, when the data directory is created: the accounts and the empty database. Everything
# inside the database is the migrations' work.
set -euo pipefail

psql -v ON_ERROR_STOP=1 -U postgres -d postgres <<'SQL'
-- Migrations and the runtime account's password (main.py). Not a superuser.
CREATE ROLE clinic_owner LOGIN CREATEROLE;
-- What the API and the worker connect as. main.py gives it its password and its privileges.
CREATE ROLE clinic_app LOGIN;
GRANT clinic_app TO clinic_owner WITH ADMIN TRUE, INHERIT FALSE, SET FALSE;
-- Reads everything and writes nothing. A copy that respected row-level security would hold
-- no patients at all.
CREATE ROLE clinic_backup LOGIN BYPASSRLS;
GRANT pg_read_all_data TO clinic_backup;

ALTER ROLE clinic_owner SET pgaudit.log = 'all';
ALTER ROLE clinic_app SET pgaudit.log = 'write, ddl, role';

CREATE DATABASE clinic OWNER clinic_owner;
REVOKE CONNECT ON DATABASE clinic FROM PUBLIC;
GRANT CONNECT ON DATABASE clinic TO clinic_app, clinic_backup;
\connect clinic
CREATE EXTENSION pgaudit;
SQL

passwords.sh
