#!/usr/bin/env bash
# All that the pipeline's key can do here. In ~/.ssh/authorized_keys of the deploying account:
#
#   restrict,command="/srv/clinic/deploy/ssh-command.sh" ssh-ed25519 AAAA... pipeline
#
# Whoever steals that key can choose among versions this registry already has, and no more.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
asked=${SSH_ORIGINAL_COMMAND:-}

if [[ $asked =~ ^(api|web)\ ([0-9a-f]{40})$ ]]; then
  exec "$HERE/deploy.sh" "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
elif [[ $asked =~ ^rollback\ (api|web)$ ]]; then
  exec "$HERE/deploy.sh" rollback "${BASH_REMATCH[1]}"
elif [ "$asked" = status ]; then
  exec "$HERE/deploy.sh" status
fi
echo "Only: api <commit>, web <commit>, rollback api|web, status" >&2
exit 2
