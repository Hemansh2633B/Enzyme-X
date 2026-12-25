#!/bin/sh
# Enzyme-X container entrypoint: apply migrations via `enzyme-x init`
# (works from the installed package without alembic.ini), then exec.
set -e
if [ "${ENZYME_X_SKIP_MIGRATIONS:-0}" != "1" ]; then
  echo "[enzyme-x] enzyme-x init (alembic upgrade head) ..."
  enzyme-x init
fi
exec "$@"
