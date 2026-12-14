#!/usr/bin/env bash
set -euo pipefail

# ─────────────────────────────────────────────────────────────────────────────
# Install and configure the bot's local PostgreSQL database.
#
# Usage:   bash deploy/setup_postgres.sh        (install.sh runs it for you)
#
# Safe to re-run — each step is skipped when it's already done:
#   1. Installs PostgreSQL (apt) if it's missing, and starts it
#   2. Creates the database user PG_USER, with a random password written to
#      .env as PG_PASSWORD (unless .env already has one — then that is used)
#   3. Creates the database PG_DATABASE, owned by that user
#   4. Checks the bot can log in with the settings in .env
#
# An existing user or database is never changed. If .env sets DATABASE_URL,
# or PG_HOST points to another machine, nothing is done: that database is
# yours to manage. The bot creates its tables itself on first start.
#
# Testing only: PSQL_ADMIN replaces the local superuser connection
# (sudo -u postgres psql) and skips the apt/systemd step.
# ─────────────────────────────────────────────────────────────────────────────

APP_DIR="${APP_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
ENV_FILE="$APP_DIR/.env"
PSQL_ADMIN="${PSQL_ADMIN:-}"

PLACEHOLDERS=" your_postgres_password your_password YOUR_PASSWORD "

# Value of KEY in .env ("" if unset or commented out), quotes stripped.
env_get() {
    { grep -E "^$1=" "$ENV_FILE" || true; } | tail -n1 | cut -d= -f2- \
        | sed -e "s/^[\"']//" -e "s/[\"']\$//"
}

# Set KEY=VALUE in .env, replacing an existing line. VALUE must be sed-safe
# (the generated password is hex).
env_set() {
    if grep -qE "^$1=" "$ENV_FILE"; then
        sed -i "s|^$1=.*|$1=$2|" "$ENV_FILE"
    else
        printf '%s=%s\n' "$1" "$2" >> "$ENV_FILE"
    fi
}

# Run SQL as the PostgreSQL superuser. SQL comes on stdin or via -c, so a
# password never appears in the process list.
pg_admin() {
    if [ -n "$PSQL_ADMIN" ]; then
        $PSQL_ADMIN -v ON_ERROR_STOP=1 -qtA "$@"
    else
        (cd / && sudo -u postgres psql -v ON_ERROR_STOP=1 -qtA "$@")
    fi
}

echo "▸ PostgreSQL..."

if [ ! -f "$ENV_FILE" ]; then
    echo "  ✗ $ENV_FILE not found — create it first (cp .env.example .env)"
    exit 1
fi

if [ -n "$(env_get DATABASE_URL)" ]; then
    echo "  ✓ DATABASE_URL is set in .env — using that database, nothing to set up"
    exit 0
fi

host="$(env_get PG_HOST)";     host="${host:-127.0.0.1}"
port="$(env_get PG_PORT)";     port="${port:-5432}"
user="$(env_get PG_USER)";     user="${user:-crypto_bot}"
db="$(env_get PG_DATABASE)";   db="${db:-crypto_bot}"
password="$(env_get PG_PASSWORD)"
case "$PLACEHOLDERS" in *" $password "*) password="" ;; esac

case "$host" in
    127.0.0.1|localhost|::1) ;;
    *)  echo "  ✓ PG_HOST=$host is another machine — set that database up there"
        exit 0 ;;
esac

# The names go into SQL: allow only plain identifiers.
for name in "$user" "$db"; do
    if ! [[ "$name" =~ ^[a-z_][a-z0-9_]{0,62}$ ]]; then
        echo "  ✗ '$name' isn't a plain lowercase name (letters, digits, _) — fix PG_USER / PG_DATABASE"
        exit 1
    fi
done

# 1. Install and start the server
if [ -z "$PSQL_ADMIN" ]; then
    if ! dpkg -s postgresql >/dev/null 2>&1; then
        echo "  Installing PostgreSQL..."
        sudo apt-get install -y -qq postgresql
    fi
    sudo systemctl enable --now postgresql >/dev/null 2>&1 || true
fi
for _ in $(seq 1 30); do
    pg_admin -c "SELECT 1" >/dev/null 2>&1 && break
    sleep 1
done
if ! pg_admin -c "SELECT 1" >/dev/null 2>&1; then
    echo "  ✗ PostgreSQL isn't answering — check: sudo systemctl status postgresql"
    exit 1
fi
echo "  ✓ PostgreSQL $(pg_admin -c "SHOW server_version" | cut -d' ' -f1) running"

# 2. The bot's database user
if [ -n "$(pg_admin -c "SELECT 1 FROM pg_roles WHERE rolname = '$user'")" ]; then
    echo "  ✓ User $user exists (left unchanged)"
    if [ -z "$password" ]; then
        echo "  ✗ but .env has no PG_PASSWORD for it. Put its password in .env, or give it"
        echo "    a new one:  sudo -u postgres psql -c \"\\password $user\""
        exit 1
    fi
else
    if [ -z "$password" ]; then
        password="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
        new_password=1
    fi
    pw_sql="${password//\'/\'\'}"      # SQL string literal: double any '
    pg_admin <<SQL
CREATE ROLE "$user" LOGIN PASSWORD '$pw_sql';
SQL
    if [ "${new_password:-}" = 1 ]; then
        env_set PG_PASSWORD "$password"
        echo "  ✓ Created user $user — random password saved to .env (PG_PASSWORD)"
    else
        echo "  ✓ Created user $user with the PG_PASSWORD from .env"
    fi
fi
chmod 600 "$ENV_FILE"   # it holds every secret the bot has

# 3. The database
if [ -n "$(pg_admin -c "SELECT 1 FROM pg_database WHERE datname = '$db'")" ]; then
    echo "  ✓ Database $db exists (left unchanged)"
else
    pg_admin -c "CREATE DATABASE \"$db\" OWNER \"$user\""
    echo "  ✓ Created database $db (owner $user)"
fi

# 4. Can the bot log in?
if PGPASSWORD="$password" psql -h "$host" -p "$port" -U "$user" -d "$db" -qtAc "SELECT 1" \
        >/dev/null 2>&1; then
    echo "  ✓ The bot can connect ($user@$host:$port/$db) — it creates its tables on first start"
else
    echo "  ✗ Login as $user@$host:$port/$db failed — check PG_PASSWORD in .env"
    exit 1
fi
