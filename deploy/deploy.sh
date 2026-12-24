#!/usr/bin/env bash
# Everything that changes what runs on this server. RUNBOOK.md explains when to use each.
#
#   deploy.sh api <version>         copy the database, migrate it, start; back by itself if it fails
#   deploy.sh web <version>         the same without a database
#   deploy.sh postgres <version>    the database server and the backup job
#   deploy.sh rollback api|web      the version that ran before
#   deploy.sh secrets               read them again from the secrets manager, and restart
#   deploy.sh certificates          make new internal certificates, and restart
#   deploy.sh seed                  invented data (refused with real patients)
#   deploy.sh prepare <version>     a new server, up to an empty database (for restore.sh)
#   deploy.sh status                what runs
#   deploy.sh compose ...           docker compose with this server's files
#
# A failed deployment puts the previous version back and ends with an error. It never undoes
# a migration: every migration has to leave the previous version working.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
SERVER=$HERE/server
SETTINGS=$SERVER/settings.env
VERSIONS=$SERVER/versions.env

[ -f "$SETTINGS" ] || { echo "Missing $SETTINGS: copy settings.env.example there." >&2; exit 1; }
touch "$VERSIONS"

value() { # name file
  sed -n "s/^$1=//p" "$2" | tail -1 | tr -d '\r'
}

compose() {
  docker compose --project-name "${CLINIC_PROJECT:-clinic}" \
    --env-file "$SETTINGS" --env-file "$VERSIONS" -f "$HERE/compose.yml" "$@"
}

remember() { # name value
  { grep -v "^$1=" "$VERSIONS" || true; echo "$1=$2"; } > "$VERSIONS.new"
  mv "$VERSIONS.new" "$VERSIONS"
}

say() { echo "==> $*"; }

fetch() { # image:version, unless it is already here
  docker image inspect "$1" > /dev/null 2>&1 || docker pull --quiet "$1"
}

setup() { # secrets, certificates and folders; arguments go to setup_volumes.py
  local command
  command=$(value SECRETS_COMMAND "$SETTINGS")
  [ -n "$command" ] || { echo "SECRETS_COMMAND is empty in $SETTINGS." >&2; return 1; }
  # The values go from one program to the other. They are never a file, an argument or a
  # variable of this script.
  bash -o pipefail -c "$command" | compose run --rm -T setup python deploy/setup_volumes.py "$@"
}

start() { # services: up, and answering within two minutes
  compose up -d --no-build --wait --wait-timeout 120 "$@"
}

files_of() { # image: these files, from the version that is about to run
  local new=$HERE/.new file
  mkdir -p "$new"
  docker run --rm --network none --entrypoint tar "$1" -C deploy -cf - . | tar -xf - -C "$new"
  # Moved one by one: a script that is running keeps the file it started with.
  (cd "$new" && find . -type f) | while read -r file; do
    mkdir -p "$(dirname "$HERE/$file")"
    mv -f "$new/$file" "$HERE/$file"
  done
}

copy() { # before touching a database that has something in it
  [ -z "$1" ] || compose run --rm -T backup backup.sh once
}

change() { # api|web version [same-database]
  local part=$1 version=$2 name image previous services
  name=$(tr '[:lower:]' '[:upper:]' <<< "$part")_TAG
  image=$(value "${name%_TAG}_IMAGE" "$SETTINGS")
  previous=$(value "$name" "$VERSIONS")
  services=("$part")
  [ "$part" = web ] || services=(api worker)

  say "$part: ${previous:-nothing} -> $version"
  fetch "$image:$version"
  [ "$part" = web ] || files_of "$image:$version"
  remember "$name" "$version"
  if [ "$part" = api ] && [ "${3:-}" != same-database ]; then
    if ! { setup && start db && copy "$previous" && compose run --rm -T migrate; }; then
      echo "FAILED: the database was not migrated, and nothing was restarted" >&2
      remember "$name" "$previous"
      [ -z "$previous" ] || files_of "$image:$previous"
      return 1
    fi
  fi
  if start "${services[@]}" && start_the_rest; then
    [ "$previous" = "$version" ] || remember "${name}_BEFORE" "$previous"
    say "$part $version is running"
    return 0
  fi

  echo "FAILED: $part $version did not start" >&2
  compose logs --no-log-prefix --tail 40 "${services[@]}" >&2 || true
  remember "$name" "$previous"
  if [ -z "$previous" ]; then
    compose stop "${services[@]}"
  else
    [ "$part" = web ] || files_of "$image:$previous"
    start "${services[@]}" && echo "$part is back on $previous" >&2
  fi
  return 1
}

start_the_rest() { # the backups and the door, once there is something behind them
  local rest=()
  [ -z "$(value API_TAG "$VERSIONS")" ] || rest+=(backup)
  [ -z "$(value WEB_TAG "$VERSIONS")" ] || rest+=(caddy)
  [ ${#rest[@]} -eq 0 ] || compose up -d --no-build --no-deps --wait --wait-timeout 60 "${rest[@]}"
}

restart() { # what runs here, from the same versions
  local services
  services=$(compose ps --services)
  # shellcheck disable=SC2086 # one word per service
  [ -z "$services" ] || compose up -d --no-build --force-recreate --wait --wait-timeout 120 $services
}

version() { # refuse anything that is not one before it reaches a command line
  [[ ${1:-} =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] || { echo "That is not a version." >&2; exit 2; }
}

# One change at a time.
if command -v flock > /dev/null; then
  exec 9> "$SERVER/.lock"
  case "${1:-}" in
    status | compose) ;;
    *) flock -n 9 || { echo "Another deployment is running." >&2; exit 1; } ;;
  esac
fi

case "${1:-}" in
  api | web)
    version "${2:-}"
    change "$1" "$2"
    ;;
  prepare)
    version "${2:-}"
    [ -z "$(value API_TAG "$VERSIONS")" ] || { echo "This server is not new." >&2; exit 1; }
    fetch "$(value API_IMAGE "$SETTINGS"):$2"
    remember API_TAG "$2"
    setup && start db
    ;;
  postgres)
    version "${2:-}"
    fetch "$(value POSTGRES_IMAGE "$SETTINGS"):$2"
    fetch "$(value BACKUP_IMAGE "$SETTINGS"):$2"
    before=$(value POSTGRES_TAG "$VERSIONS")
    remember POSTGRES_TAG "$2"
    # Before the first `api` there is nothing to start: that step prepares the secrets.
    if [ -n "$(value API_TAG "$VERSIONS")" ] && ! start db backup; then
      echo "FAILED: postgres $2 did not start" >&2
      remember POSTGRES_TAG "$before"
      start db backup
      exit 1
    fi
    say "postgres $2"
    ;;
  rollback)
    [[ ${2:-} =~ ^(api|web)$ ]] || { echo "rollback api, or rollback web" >&2; exit 2; }
    before=$(value "$(tr '[:lower:]' '[:upper:]' <<< "$2")_TAG_BEFORE" "$VERSIONS")
    [ -n "$before" ] || { echo "There is no version before this one." >&2; exit 1; }
    change "$2" "$before" same-database
    ;;
  secrets)
    setup
    # The accounts of the database take their passwords from the same place.
    compose exec -T db passwords.sh
    compose run --rm -T migrate
    restart
    ;;
  certificates)
    setup --renew-certificates
    restart
    ;;
  seed)
    seed=$(value API_TAG "$VERSIONS")-seed
    fetch "$(value API_IMAGE "$SETTINGS"):$seed"
    # What the shell says wins over the files.
    API_TAG=$seed compose run --rm -T migrate python main.py --no-serve --seed
    ;;
  status) grep -E '^(API|WEB|POSTGRES)_TAG=' "$VERSIONS" || true ;;
  compose)
    shift
    compose "$@"
    ;;
  *)
    sed -n '2,/^set /p' "$0" | sed '$d;s/^# \{0,1\}//' >&2
    exit 2
    ;;
esac
