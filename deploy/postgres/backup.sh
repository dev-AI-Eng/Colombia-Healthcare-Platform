#!/usr/bin/env bash
# Copies of the database, encrypted before they touch a disk.
#
#   backup.sh          every hour at minute 10, for ever (the `backup` service)
#   backup.sh once     one copy now; deploy.sh runs this before every migration
#
# The key here is the public one: this server can make copies and cannot read them. Where
# the private one is and who has it: RUNBOOK.md.
set -euo pipefail
umask 077

BACKUPS=/backups
STATUS=/status/backup.json
LOGS=/var/log/clinic
export RCLONE_CONFIG=${RCLONE_CONFIG:-/run/secrets/rclone_config}

say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

# Reads names like clinic-20261224T131000Z.dump.age and prints the ones to delete: all but
# the newest 24, the last of each of 30 days and the last of each of 12 months.
expired() {
  { grep -E '^clinic-[0-9]{8}T[0-9]{6}Z\.dump\.age$' || true; } | sort -r | awk '
    { day = substr($0, 8, 8); month = substr($0, 8, 6); keep = NR <= 24
      if (!(day in days) && ++d <= 30) keep = 1
      if (!(month in months) && ++m <= 12) keep = 1
      days[day]; months[month]
      if (!keep) print }'
}

status() { # ok copied file bytes
  printf '{"finished_at": "%s", "ok": %s, "copied": %s, "file": "%s", "bytes": %s}\n' \
    "$(date -u +%FT%T+00:00)" "$1" "$2" "$3" "$4" > "$STATUS.new"
  chmod 644 "$STATUS.new"
  mv "$STATUS.new" "$STATUS"
}

dump() { # into this file, whole or not at all
  PGPASSWORD=$(cat /run/secrets/backup_db_password) PGSSLMODE=verify-full \
    PGSSLROOTCERT=/certs/ca.pem \
    pg_dump -h db -U clinic_backup -d clinic --format=custom --compress=zstd:3 \
    | age --encrypt -r "$BACKUP_RECIPIENT" -o "$1.new" || return 1
  mv "$1.new" "$1"
}

closed_logs() { # finished days that were not sent yet
  local log
  for log in "$LOGS"/postgresql-*.log; do
    log=${log##*/}
    if [ "$log" != "postgresql-$(date -u +%F).log" ] && [ -e "$LOGS/$log" ] \
      && [ ! -e "$BACKUPS/.sent-$log" ]; then echo "$log"; fi
  done
}

take_away() { # everything that must outlive this server
  [ -n "${BACKUP_REMOTE:-}" ] && [ -n "${ANCHOR_REMOTE:-}" ] || return 1
  rclone copy --include 'clinic-*.dump.age' "$BACKUPS" "$BACKUP_REMOTE/database" || return 1
  # `--immutable`: a file already there with other content is an error, never replaced. The
  # bucket's own retention lock is what makes that true for somebody with this password.
  rclone copy --immutable --include 'anchor-*.json' /anchors "$ANCHOR_REMOTE" || return 1
  local name names
  names=$(closed_logs)
  for name in $names; do
    age --encrypt -r "$BACKUP_RECIPIENT" "$LOGS/$name" \
      | rclone rcat "$BACKUP_REMOTE/session-log/$name.age" || return 1
    touch "$BACKUPS/.sent-$name"
  done
  names=$(rclone lsf "$BACKUP_REMOTE/database" | expired) || return 1
  for name in $names; do
    rclone deletefile "$BACKUP_REMOTE/database/${name:?}" || return 1
  done
}

tidy() {
  local old
  for old in $(find "$BACKUPS" -maxdepth 1 -name 'clinic-*.dump.age' -printf '%f\n' | expired); do
    rm -f "${BACKUPS:?}/${old:?}"
  done
  # A day's session log goes after 30 days, and only once a copy of it is elsewhere.
  # shellcheck disable=SC2044 # the server makes these names, and none has a space
  for old in $(find "$LOGS" -name 'postgresql-*.log' -mtime +30 -printf '%f\n'); do
    if [ -e "$BACKUPS/.sent-$old" ]; then
      rm -f "${LOGS:?}/${old:?}" "${BACKUPS:?}/.sent-${old:?}"
    fi
  done
}

run() {
  local file copied=false
  file="clinic-$(date -u +%Y%m%dT%H%M%SZ).dump.age"
  if ! dump "$BACKUPS/$file"; then
    rm -f "${BACKUPS:?}/${file:?}.new"
    status false false "" 0
    say "FAILED: no copy was made"
    return 1
  fi
  if take_away; then copied=true; else say "the copy did not leave this server"; fi
  tidy
  status true "$copied" "$file" "$(stat -c %s "$BACKUPS/$file")"
  say "$file"
}

case "${1:-}" in
  once) run ;;
  expired) expired ;; # for its test: names in, names out
  '')
    while true; do
      now=$(date +%s)
      sleep $((3600 - (now - 600) % 3600)) &
      wait $! # so a stop is obeyed at once
      run || true
    done
    ;;
  *) echo "usage: backup.sh [once]" >&2; exit 2 ;;
esac
