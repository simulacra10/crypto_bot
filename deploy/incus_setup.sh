#!/usr/bin/env bash
set -euo pipefail

# ─────────────────────────────────────────────────────────────────────────────
# Crypto Bot in an Incus container — run this on the HOST, as a user in the
# incus-admin group (not with sudo), in a terminal: it opens .env in an
# editor for your keys.
#
#   bash deploy/incus_setup.sh             # create, install, start (paper)
#   bash deploy/incus_setup.sh --no-start  # everything but starting the bot
#
# What it does:
#   1. Initialises Incus if it never was (default storage pool and bridge).
#   2. Creates an unprivileged Ubuntu 24.04 container with CPU/memory limits
#      that starts with the host — or reuses it if it exists.
#   3. Checks the container reaches the internet, and that Binance.US serves
#      its network (it refuses locations outside the US).
#   4. Creates the user the bot runs as, clones the repo, and has you fill in
#      .env (Anthropic key, Telegram token and chat id).
#   5. Runs deploy/install.sh inside, with sudo for that user only while it
#      runs: Python, packages, PostgreSQL, systemd services, logrotate.
#   6. Starts the bot — only in paper mode (PAPER=true).
#
# Safe to re-run: what exists is reused; .env is never overwritten.
#
# Settings (environment variables):
#   NAME=crypto-bot   CPUS=6   MEMORY=10GiB   BOT_USER=bot
#   BRANCH=feat/binance-us
#   REPO=https://github.com/simulacra10/crypto_bot.git
#   IMAGE=images:ubuntu/24.04
# ─────────────────────────────────────────────────────────────────────────────

NAME="${NAME:-crypto-bot}"
CPUS="${CPUS:-6}"
MEMORY="${MEMORY:-10GiB}"
BOT_USER="${BOT_USER:-bot}"
BRANCH="${BRANCH:-feat/binance-us}"
REPO="${REPO:-https://github.com/simulacra10/crypto_bot.git}"
IMAGE="${IMAGE:-images:ubuntu/24.04}"
SUDOERS="/etc/sudoers.d/90-crypto-bot-install"

START=1
for arg in "$@"; do
    case "$arg" in
        --no-start) START=0 ;;
        -h|--help) sed -n '5,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $arg (see --help)" >&2; exit 2 ;;
    esac
done

say()  { printf '\n▸ %s\n' "$*"; }
ok()   { printf '  ✓ %s\n' "$*"; }
warn() { printf '  ⚠ %s\n' "$*"; }
die()  { printf '  ✗ %s\n' "$*" >&2; exit 1; }
in_ct()  { incus exec "$NAME" -- "$@"; }
# A command (read from stdin) run as the bot's user, in its login shell.
as_bot() { incus exec "$NAME" -- su - "$BOT_USER" -c 'bash -s'; }

echo "══════════════════════════════════════════"
echo "  Crypto Bot — Incus container setup"
echo "══════════════════════════════════════════"
echo "  Container: $NAME ($CPUS CPUs, $MEMORY)"
echo "  Branch:    $BRANCH"

# ── 1. Incus ───────────────────────────────────────────────────────────────
say "Checking Incus..."
[ "$(id -u)" -ne 0 ] || die "run this as your own user (in incus-admin), not as root"
command -v incus >/dev/null || die "Incus isn't installed: sudo apt install incus"
incus info >/dev/null 2>&1 || die "can't reach Incus as $(whoami). If you were just added to
    incus-admin, log out and back in (or run: newgrp incus-admin), then re-run this."
if [ -z "$(incus storage list --format csv 2>/dev/null)" ]; then
    echo "  Incus was never initialised — creating its default storage pool and bridge"
    incus admin init --minimal
fi
ok "Incus is ready"

# ── 2. Container ───────────────────────────────────────────────────────────
say "Container..."
if incus info "$NAME" >/dev/null 2>&1; then
    ok "$NAME exists — reusing it (its limits are left as they are)"
    if [ "$(incus info "$NAME" | awk '/^Status:/ {print $2}')" != "RUNNING" ]; then
        incus start "$NAME"
    fi
else
    incus launch "$IMAGE" "$NAME" \
        -c limits.cpu="$CPUS" -c limits.memory="$MEMORY" -c boot.autostart=true
    ok "Created $NAME (unprivileged, starts with the host)"
fi

# ── 3. Network ─────────────────────────────────────────────────────────────
say "Checking the container's network..."
# UFW (active on many desktops) drops what the container needs from the host
# — DHCP and DNS on incusbr0 — and everything it forwards to the internet.
ufw_hint() {
    systemctl is-active --quiet ufw 2>/dev/null || return 1
    cat >&2 <<'HINT'
    UFW is active on this host: it drops the container's requests for an
    address (DHCP) and names (DNS), and its traffic to the internet. Allow
    those on Incus's bridge (the rules are permanent), then re-run this:
      sudo ufw allow in on incusbr0 to any port 67 proto udp
      sudo ufw allow in on incusbr0 to any port 547 proto udp
      sudo ufw allow in on incusbr0 to any port 53
      sudo ufw route allow in on incusbr0
      sudo ufw route allow out on incusbr0
HINT
}
for i in $(seq 1 60); do
    [ -n "$(incus list "^${NAME}\$" -c 4 --format csv)" ] && break
    if [ "$i" -eq 60 ]; then
        echo "  ✗ The container got no IPv4 address in 60s." >&2
        ufw_hint || echo "    Check: incus network list, and the host's firewall for incusbr0." >&2
        exit 1
    fi
    sleep 1
done
if ! in_ct timeout 10 bash -c 'exec 3<>/dev/tcp/archive.ubuntu.com/80' 2>/dev/null; then
    echo "  ✗ The container has an address but can't reach the internet." >&2
    if ufw_hint; then
        :
    elif command -v docker >/dev/null; then
        cat >&2 <<'HINT'
    Docker is installed on this host: its firewall drops traffic it doesn't
    know, which includes Incus's bridge. Let it through, then re-run this:
      sudo iptables -I DOCKER-USER -i incusbr0 -j ACCEPT
      sudo iptables -I DOCKER-USER -o incusbr0 -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT
    (These last until reboot; save them with iptables-persistent to keep them.)
HINT
    else
        echo "    Check the host's firewall allows forwarding for incusbr0." >&2
    fi
    exit 1
fi
ok "Online"

say "Installing basics in the container..."
in_ct env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 update -qq
in_ct env DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y -qq \
    sudo git curl nano ca-certificates openssl >/dev/null
ok "sudo, git, curl, nano"

code="$(in_ct curl -s -o /dev/null -w '%{http_code}' --max-time 20 \
        https://api.binance.us/api/v3/ping || true)"
case "$code" in
    200) ok "Binance.US serves this network" ;;
    451|403) die "Binance.US refuses this network (HTTP $code): it only serves the US.
    The container uses this host's internet connection, so the host must be
    somewhere Binance.US serves." ;;
    *) die "couldn't reach Binance.US (HTTP ${code:-no answer}) — try again in a minute" ;;
esac

# ── 4. User, code, .env ────────────────────────────────────────────────────
say "Bot user and code..."
if in_ct id "$BOT_USER" >/dev/null 2>&1; then
    ok "User $BOT_USER exists"
else
    in_ct useradd -m -s /bin/bash "$BOT_USER"
    ok "Created user $BOT_USER (no password, no sudo: manage it from the host)"
fi

as_bot <<EOF
set -e
if [ -d ~/crypto_bot/.git ]; then
    cd ~/crypto_bot
    git fetch -q origin
    git checkout -q "$BRANCH"
    git pull -q --ff-only origin "$BRANCH" || echo "  ⚠ couldn't fast-forward — local changes? Left as is."
    echo "  ✓ Updated ~/crypto_bot ($BRANCH)"
else
    git clone -q --branch "$BRANCH" "$REPO" ~/crypto_bot
    echo "  ✓ Cloned $BRANCH into ~/crypto_bot"
fi
cd ~/crypto_bot
if [ ! -f .env ]; then
    cp .env.example .env
    chmod 600 .env
    sed -i "s/^API_SECRET_KEY=your_random_api_key_here\$/API_SECRET_KEY=\$(openssl rand -hex 32)/" .env
    echo "  ✓ Created .env (API_SECRET_KEY generated; PG_PASSWORD is set by the installer)"
fi
EOF

# The settings with no usable default, still unset or placeholders.
missing() {
    as_bot <<'EOF'
cd ~/crypto_bot
for key in ANTHROPIC_API_KEY TELEGRAM_BOT_TOKEN TELEGRAM_CHAT_ID; do
    value="$(grep -E "^${key}=" .env | tail -1 | cut -d= -f2-)"
    case "$value" in ""|"sk-ant-..."|your_*) echo "$key" ;; esac
done
EOF
}

todo="$(missing)"
while [ -n "$todo" ]; do
    echo
    echo "  .env needs: $(echo $todo | tr ' ' ',' | sed 's/,/, /g')"
    echo "  (paper trading needs no Binance keys; leave PAPER=true)"
    [ -t 0 ] || die "run this in a terminal to edit .env, or edit it yourself:
    incus exec $NAME -- su - $BOT_USER -c 'nano ~/crypto_bot/.env'"
    read -r -p "  Press Enter to open it in nano (Ctrl+O saves, Ctrl+X exits), or Ctrl+C to stop... "
    incus exec -t "$NAME" -- su - "$BOT_USER" -c 'nano ~/crypto_bot/.env'
    todo="$(missing)"
done
ok ".env has the Anthropic key and the Telegram token and chat id"

# ── 5. Install ─────────────────────────────────────────────────────────────
say "Running deploy/install.sh in the container (several minutes)..."
# install.sh uses sudo; the bot's user gets it only while it runs.
cleanup() { incus exec "$NAME" -- rm -f "$SUDOERS" 2>/dev/null || true; }
trap cleanup EXIT
echo "$BOT_USER ALL=(ALL) NOPASSWD: ALL" | in_ct tee "$SUDOERS" >/dev/null
in_ct chmod 440 "$SUDOERS"
incus exec "$NAME" -- su - "$BOT_USER" -c 'cd ~/crypto_bot && bash deploy/install.sh' </dev/null
cleanup
ok "Installed; $BOT_USER's sudo removed again"

# ── 6. Start ───────────────────────────────────────────────────────────────
paper="$(in_ct su - "$BOT_USER" -c "grep -E '^PAPER=' ~/crypto_bot/.env | tail -1 | cut -d= -f2-" \
         | tr '[:upper:]' '[:lower:]')"
if [ "$START" -eq 0 ]; then
    say "Not started (--no-start)."
elif [ "$paper" != "true" ]; then
    say "Not started: .env doesn't say PAPER=true."
    echo "  This script only starts paper trading. Start it yourself once you mean to:"
    echo "    incus exec $NAME -- systemctl start crypto-bot"
else
    say "Starting the bot (paper trading)..."
    in_ct systemctl start crypto-bot
    sleep 10
    if in_ct systemctl is-active --quiet crypto-bot; then
        ok "Running — watch Telegram for its start message"
    else
        warn "It didn't stay up. Its last log lines:"
        in_ct journalctl -u crypto-bot -n 30 --no-pager || true
        exit 1
    fi
fi

cat <<EOF

══════════════════════════════════════════
  From the host:
    incus exec $NAME -- journalctl -u crypto-bot -f      # follow the log
    incus exec $NAME -- systemctl restart crypto-bot      # restart
    incus exec $NAME -- su - $BOT_USER -c 'nano ~/crypto_bot/.env'
    incus snapshot create $NAME before-live               # snapshot
    incus shell $NAME                                     # a shell inside
  The first cycle retrains the ML model (about 18 minutes on 8 cores).
  If it's killed for memory: incus config set $NAME limits.memory=12GiB
══════════════════════════════════════════
EOF
