import os
from urllib.parse import quote
from dotenv import load_dotenv

load_dotenv()

# API keys
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
BINANCE_API_KEY   = os.getenv("BINANCE_API_KEY", "")
BINANCE_SECRET    = os.getenv("BINANCE_SECRET", "")
TELEGRAM_TOKEN    = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID  = os.getenv("TELEGRAM_CHAT_ID", "")
# Who may press approval buttons / run commands. Empty → only the owner of a
# PRIVATE chat (whose user id equals TELEGRAM_CHAT_ID). Required if
# TELEGRAM_CHAT_ID is a group, otherwise every group member is refused.
TELEGRAM_ALLOWED_USER_IDS = {
    u.strip() for u in os.getenv("TELEGRAM_ALLOWED_USER_IDS", "").split(",") if u.strip()
}

# PostgreSQL. DATABASE_URL wins; otherwise it's built from the PG_* parts.
PG_HOST     = os.getenv("PG_HOST", "127.0.0.1")
PG_PORT     = int(os.getenv("PG_PORT", "5432"))
PG_USER     = os.getenv("PG_USER", "crypto_bot")
PG_PASSWORD = os.getenv("PG_PASSWORD", "")
PG_DATABASE = os.getenv("PG_DATABASE", "crypto_bot")
DATABASE_URL = os.getenv("DATABASE_URL") or (
    f"postgresql://{quote(PG_USER, safe='')}:{quote(PG_PASSWORD, safe='')}"
    f"@{PG_HOST}:{PG_PORT}/{PG_DATABASE}"
)

# The old MySQL database — read only by migrate_mysql_to_postgres.py
MYSQL_HOST     = os.getenv("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT     = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER     = os.getenv("MYSQL_USER", "crypto_bot")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "crypto_bot")

# API server key (for dashboard → VPS API authentication)
API_SECRET_KEY = os.getenv("API_SECRET_KEY", "")

# News research (optional — NewsAPI.org free tier: 100 req/day)
# Leave empty to rely on RSS feeds only (completely free, no API key)
NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")

# CoinGecko — optional demo key for higher rate limits (free at coingecko.com)
# Without a key, the free public API works fine (~30 req/min)
COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY", "")

# LunarCrush — social sentiment intelligence (lunarcrush.com/developers)
LUNARCRUSH_API_KEY = os.getenv("LUNARCRUSH_API_KEY", "")

# Exchange — built for "binanceus" (Binance.US). "binance" (binance.com)
# still works where binance.com serves you; it and its testnet refuse the US.
EXCHANGES = {"binance": "Binance", "binanceus": "Binance.US"}
EXCHANGE = os.getenv("EXCHANGE", "binanceus").strip().lower()
if EXCHANGE not in EXCHANGES:
    raise ValueError(f"EXCHANGE={EXCHANGE!r} — use one of: {', '.join(EXCHANGES)}")
EXCHANGE_NAME = EXCHANGES[EXCHANGE]
# binance.com-only data: futures (funding, open interest, long/short,
# liquidations) and the market-wide whale / flow reads. Binance.US has no
# futures, and binance.com blocks the US — so on Binance.US these show N/A.
BINANCE_COM_DATA = EXCHANGE == "binance"
# Binance.US has no testnet (ccxt's sandbox for it is binance.com's, which
# blocks the US): paper trading stands in for it.
TESTNET_AVAILABLE = EXCHANGE == "binance"

# Trading mode — one of three:
#   paper    (default) simulated account on real prices (paper_exchange.py);
#            no keys used
#   testnet  PAPER=false, TESTNET=true: binance.com's sandbox (EXCHANGE=binance)
#   live     PAPER=false, TESTNET=false: real money, every trade asks for your
#            Telegram approval
# PAPER and TESTNET accept only true / false (unset: PAPER=true,
# TESTNET=true). Anything else refuses to start — a typo must never pick
# live trading.
def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if raw == "":
        return default
    if raw not in ("true", "false"):
        raise ValueError(f"{name}={os.getenv(name)!r} — use true or false")
    return raw == "true"


_TESTNET_ASKED = _flag("TESTNET", True)
PAPER = _flag("PAPER", True)
# TESTNET = "no real money" (paper or the sandbox): no approval prompts, etc.
TESTNET = PAPER or _TESTNET_ASKED
LIVE = not TESTNET
MODE = "paper" if PAPER else "testnet" if TESTNET else "live"
MODE_LABEL = {"paper": "PAPER", "testnet": "TESTNET", "live": "🔴 LIVE"}[MODE]

# Paper account (PAPER=true). Fees come out of what you receive, as on
# Binance.US unless you pay them with BNB; check your own fee tier.
PAPER_START_USDT   = float(os.getenv("PAPER_START_USDT", "200"))
PAPER_FEE_PCT      = float(os.getenv("PAPER_FEE_PCT", "0.1"))      # per fill
PAPER_SLIPPAGE_PCT = float(os.getenv("PAPER_SLIPPAGE_PCT", "0.05"))  # beyond bid/ask
SYMBOL  = "BTC/USDT"

# Anchors: analysed EVERY cycle, whatever their rank (BTC drives the market
# context, the ML model and the grid). Other universe coins are picked per
# cycle by coin_selection.py.
SYMBOLS = ["BTC/USDT", "ETH/USDT"]

# The coins the bot may trade ON ITS OWN (universe.py validates them against
# Binance at startup and drops any that fail). Each uses its ASSET_CONFIG
# entry, else DEFAULT_ASSET_LIMITS (the alt tier: $6–8 a trade, ≤15% of the
# portfolio). Universe coins can't be spec-traded — the sleeve and the core
# strategy would cancel each other's stops. Stablecoins, wrapped and
# leveraged tokens never belong here.
UNIVERSE = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "BNB/USDT",
    "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "LINK/USDT", "TON/USDT",
]
# 24h volume a coin needs on the exchange; skipped on testnet. Binance.US
# trades ~1% of binance.com's volume: $100k keeps BTC, ETH, SOL, XRP, ADA and
# DOGE (2026-12-14). Alt trades are $6–8, a sliver of $100k a day; the cost of
# thinner books is gaps — a stop-limit can fill well under its trigger.
UNIVERSE_MIN_QUOTE_VOLUME_USD = {"binance": 20_000_000, "binanceus": 100_000}[EXCHANGE]

# Per-cycle selection (coin_selection.py): each cycle analyses the anchors
# (SYMBOLS), every open position, and the top CYCLE_TOP_N universe coins by
# momentum — strongest first. Each analysed coin costs 3 Claude calls.
CYCLE_TOP_N        = 3
MAX_OPEN_POSITIONS = 4      # coins the bot may hold at once; a buy that would
                            # open a 5th is refused (spec positions don't count)
POSITION_DUST_USD  = 1.0    # a tracked position worth less is treated as closed

# Live approval waits up to 5 minutes. If the price has moved more than this
# since the analysis by the time you approve, the trade is not placed.
APPROVAL_MAX_DRIFT_PCT = 0.02
ALT_REVIEW_TRADES  = 30     # evaluated trades beyond the anchors → one-time
                            # review reminder before widening the universe
ASSET_CONFIG = {
    "BTC/USDT": {
        "base": "BTC",
        "base_trade_usd": 5.0,
        "min_trade_usd": 6.0,
        "max_trade_usd": 15.0,
        "max_alloc_pct": 0.60,
        "ws_symbol": "btcusdt",
        "futures_symbol": "BTCUSDT",
    },
    "ETH/USDT": {
        "base": "ETH",
        "base_trade_usd": 3.0,
        "min_trade_usd": 6.0,
        "max_trade_usd": 10.0,
        "max_alloc_pct": 0.25,
        "ws_symbol": "ethusdt",
        "futures_symbol": "ETHUSDT",
    },
}

# Full names for prompts and news filtering (a headline says "Solana", not
# "SOL"). A coin missing here is still traded; its ticker stands in.
COIN_NAMES = {
    "BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana", "XRP": "XRP",
    "BNB": "BNB", "DOGE": "Dogecoin", "ADA": "Cardano", "AVAX": "Avalanche",
    "LINK": "Chainlink", "TON": "Toncoin", "TRX": "Tron", "DOT": "Polkadot",
    "LTC": "Litecoin", "BCH": "Bitcoin Cash", "NEAR": "NEAR Protocol",
    "SUI": "Sui", "APT": "Aptos", "UNI": "Uniswap", "ATOM": "Cosmos",
}


def coin_name(base: str) -> str:
    return COIN_NAMES.get(base.upper(), base.upper())


# Trading safety limits — code enforces these, Claude just suggests
BASE_TRADE_USD     = 5.0    # Claude's default suggestion
# Once at least this many trades have an evaluated outcome, a Kelly fraction
# of 0 (no measurable edge) means "don't buy" instead of falling back to the
# base size. Below it the stats are defaults/noise, so the base size is used.
KELLY_NO_EDGE_MIN_TRADES = 20
# Binance's real minNotional filter is $5.00 on both BTC/USDT and ETH/USDT
# (verified against exchange.markets 2026-07-23). MIN_TRADE_USD must clear
# that with headroom, or risk-managed sizing (Kelly/ATR/confidence, or a
# circuit-breaker halving) silently produces orders Binance rejects — this
# is what caused ~50% of buy signals over 2026-07-09..07-23 to execute for
# $0. executor.py also checks the live exchange minimum at order time, but
# this static floor should already clear it in the common case.
MIN_TRADE_USD      = 6.0    # Absolute floor per trade
MAX_TRADE_USD      = 15.0   # Absolute ceiling per trade (7.5% of $200)

# Bot-managed take-profit. The Decision agent never emits "sell" and the
# exchange take-profit order was removed (spot balance conflict with the
# stop), so the bot only ever bought and held — gains were never realised
# and every position eventually stopped out (a guaranteed bleed in a range).
# Backtest attribution: ~80% of the strategy's profit comes from taking
# profit at target. Each cycle, if the average-cost position is up by this
# %, sell it to bank the gain — restoring that mechanism.
TAKE_PROFIT_PCT    = 1.5    # realise the position when up this % vs avg entry
EXCHANGE_MIN_NOTIONAL_FALLBACK = 5.0  # used only if live market limits aren't loaded
MAX_BTC_ALLOC_PCT  = 0.60   # Stop buying if BTC > 60% of portfolio
MAX_TOTAL_CRYPTO_PCT = 0.80 # Max total crypto allocation (BTC+ETH) = 80%
STOP_LOSS_PCT      = 0.09   # Pause bot if total portfolio drops 9%

# Limits for a coin with no ASSET_CONFIG entry (a held coin dropped from
# SYMBOLS, or a future allowlist alt) — deliberately small.
DEFAULT_ASSET_LIMITS = {
    "base_trade_usd": 5.0,
    "min_trade_usd": 6.0,
    "max_trade_usd": 8.0,
    "max_alloc_pct": 0.15,
}


def asset_limits(symbol: str | None) -> dict:
    """
    Effective per-coin trade limits: the coin's ASSET_CONFIG entry over
    DEFAULT_ASSET_LIMITS, with any /risk overrides, kept inside MIN_TRADE_USD
    and the current global max trade.
    Sizing, the executor and the cycle all read limits through this, so a
    coin's max_trade_usd / max_alloc_pct are ENFORCED — they used to clamp
    only the advisory trade_usd while orders were sized from global limits.
    """
    import risk_settings   # lazy: risk_settings imports config

    symbol = symbol or SYMBOL
    lim = {**DEFAULT_ASSET_LIMITS, **ASSET_CONFIG.get(symbol, {})}
    lim["base"] = lim.get("base") or symbol.split("/")[0]
    # /risk overrides (per coin), already clamped to their allowed ranges
    lim["max_trade_usd"] = risk_settings.coin_value(lim["base"], "max_trade", lim["max_trade_usd"])
    lim["max_alloc_pct"] = risk_settings.coin_value(lim["base"], "max_alloc", lim["max_alloc_pct"])
    max_trade = risk_settings.get("max_trade")
    lim["min_trade_usd"] = max(MIN_TRADE_USD, lim["min_trade_usd"])
    lim["max_trade_usd"] = max(lim["min_trade_usd"], min(max_trade, lim["max_trade_usd"]))
    return lim

# Alpha-sleeve sizing: a validated ML gate (91.9% OOS win rate across 8
# disjoint windows — see ROADMAP.md Phase 0 exit) earns a larger clip than
# agent-led trades. Quarter-Kelly at the measured edge supports far more
# than 3x; the ramp stays conservative until the 300-trade bar (G3).
GATE_TRADE_MULT    = 3.0   # multiplier on risk-managed size when a gate fires
MAX_GATE_TRADE_USD = 45.0  # absolute ceiling for gate trades

# Grid/DCA limit orders (grid_dca.py) — OFF by default. Unsafe as built:
# levels are $2.50–$3 (below Binance's $5 min notional, so they're rejected);
# they bypass Telegram approval and the execution-health monitor; the order
# list lives only in memory (orphaned on restart); every stop re-placement
# cancels ALL open orders on the symbol, grid included; and resting grid
# sells compete with the whole-position stop for the same balance.
# Testnet only: its orders are placed without your approval, so GRID_ENABLED
# is ignored in live mode (logged at startup).
GRID_REQUESTED = os.getenv("GRID_ENABLED", "false").lower() == "true"
GRID_ENABLED = GRID_REQUESTED and TESTNET and not PAPER   # paper doesn't simulate limits

# Circuit breaker thresholds (Phase-1 risk improvements)
DAILY_LOSS_HALT_PCT   = 0.03  # Pause for the day if portfolio drops 3% intraday
WEEKLY_LOSS_HALT_PCT  = 0.06  # Halt if portfolio drops 6% from the ISO week's start
DRAWDOWN_REDUCE_PCT   = 0.10  # Halve position sizing at 10% drawdown from session peak
DRAWDOWN_HALT_PCT     = 0.20  # Full halt at 20% drawdown from session peak
CONSECUTIVE_LOSS_HALT = 5     # Pause after 5 consecutive losing trades
CYCLE_FAILURE_HALT    = 3     # Halt after 3 consecutive failed analysis cycles

# Hard ceilings for /risk (risk_settings.py). Telegram can move a setting
# anywhere up to its ceiling; going higher is a deliberate code change here.
# The circuit breakers have no entry: from chat they can only be TIGHTENED
# (their ceiling is the value configured above).
RISK_CEILINGS = {
    "max_trade_usd":      30.0,   # any single trade
    "max_gate_trade_usd": 45.0,   # ML-gate trade
    "max_crypto_pct":     0.90,   # total crypto allocation
    "coin_max_alloc_pct": 0.60,   # any one coin's share of the portfolio
    "spec_budget_pct":    0.25,   # spec sleeve, as a share of the core portfolio
    "fear_budget_pct":    0.50,   # fear sleeve, as a share of the core portfolio
    "fear_daily_usd":     30.0,   # fear sleeve, bought per day
}

# ── Fear sleeve (/fear, fear_sleeve.py) ───────────────────────────────────
# Contrarian accumulation, by rule (no Claude): while the Crypto Fear & Greed
# index is under FEAR_BUY_BELOW, buy fear_daily of FEAR_SYMBOL once a UTC day
# until the sleeve's budget is spent. No stop and no take-profit — it sells
# only when you say (/fear sell). Its coins are kept out of the core book, so
# the bot's stops, take-profit and trims never touch them. Off until you set
# a budget: /risk fear_budget $60   or   /risk fear_budget 30%
# History (alternative.me F&G vs BTC, 2018-02 → 2026-12): buying under 20 got
# a better average price than buying every day in each era, but was more
# often down than up 3–6 months later (median −6% at 180 days), and every
# exit tried — +1.5%, +30%, F&G back over 60 or 75 — gave most of the gain back.
FEAR_SYMBOL    = "BTC/USDT"
FEAR_BUY_BELOW = 20      # F&G 0–100; alternative.me calls under 25 "extreme fear"
FEAR_DAILY_USD = 5.0     # default for /risk fear_daily

# ── Speculative sleeve (/spec, spec_sleeve.py) ────────────────────────────
# A ring-fenced budget for trades YOU choose (risky / unlisted coins). Off
# until you set one: /risk spec_budget $20   or   /risk spec_budget 10%
SPEC_DEFAULT_STOP_PCT     = 0.25        # exit when /spec names none ("nostop" to skip)
SPEC_STOP_LIMIT_GAP       = 0.03        # STOP_LOSS_LIMIT fallback: limit 3% under trigger
SPEC_MIN_QUOTE_VOLUME_USD = {"binance": 1_000_000,   # thinner 24h volume →
                             "binanceus": 100_000}[EXCHANGE]  # warning in the prompt
# Bot-suggested spec trades (spec_suggest.py) — never executed without you.
SPEC_SUGGEST_MAX_PER_DAY      = 2       # suggestions sent per calendar day
SPEC_SUGGEST_COOLDOWN_DAYS    = 7       # after you dismiss a coin
SPEC_SUGGEST_MIN_SCORE        = 70      # Claude research score (verdict must be "buy")
SPEC_SUGGEST_MIN_VOLUME_USD   = {"binance": 1_000_000,   # exchange 24h volume —
                                 "binanceus": 250_000}[EXCHANGE]  # HARD filter here
SPEC_SUGGEST_MIN_AGE_DAYS     = 14      # days of trading history on the exchange
SPEC_SUGGEST_PRICE_MATCH_PCT  = 0.05    # CoinGecko vs exchange price (ticker collisions)
SPEC_SUGGEST_BUDGET_SHARE     = 0.40    # proposed size: this share of the budget…
SPEC_SUGGEST_TP_PCT           = 0.50    # …with this take-profit (stop: SPEC_DEFAULT_STOP_PCT)
SPEC_SUGGEST_TTL_HOURS        = 12      # buttons stay live this long
SPEC_SUGGEST_MAX_DRIFT_PCT    = 0.10    # refuse if price moved more since the suggestion
SPEC_SUGGEST_MAX_RESEARCH     = 3       # Claude research calls per daily scan

# Never spec-tradeable: stablecoins / fiat / wrapped tokens (no upside, or a
# duplicate of a core coin). Leveraged tokens (…UP/DOWN/BULL/BEAR) are
# refused by pattern in spec_sleeve.py.
SPEC_EXCLUDED_BASES = {
    "USDT", "USDC", "FDUSD", "TUSD", "DAI", "USDP", "BUSD", "USDE", "PYUSD",
    "EUR", "GBP", "TRY", "BRL", "AUD", "WBTC", "WBETH", "BETH", "BNSOL",
}

# Bot behaviour
ANALYSIS_INTERVAL_HOURS = 4   # Run Claude analysis every 4 hours
# Flash-crash alerts (ws_stream): a drop of 2% in 5 minutes must hold this
# long to count — on thin Binance.US books one trade can print 2% lower and
# recover in seconds. Each alert wakes a full extra analysis cycle (≈3
# Claude calls per coin), so at most one per EMERGENCY_MIN_GAP_MIN.
# Measured on 30 days of Binance.US candles (BTC/ETH/SOL/XRP, Dec 2026):
# 36 wakes a month before, 12 with both.
FLASH_CRASH_CONFIRM_SEC = 60
EMERGENCY_MIN_GAP_MIN   = 60

# Outcome evaluation — how long after a decision we mark it to market to
# judge it. 4h was too short: in a range-bound market almost nothing moved
# ±2% in 4h, so trades resolved "neutral" and win rate / Kelly stayed
# undefined (which pinned position sizing to the floor and left the
# drawdown-reduce circuit breaker dormant). A longer horizon captures more
# of the move the decision was actually betting on, so trades resolve to
# real wins/losses and the risk machinery comes alive.
OUTCOME_HORIZON_HOURS = 12
# One-way execution cost (fee + slippage) subtracted from each trade's
# decision P&L so win rate / expectancy / Kelly are NET of costs, not gross.
# Matches the backtester's per-side assumption (0.1% fee + 0.05% slippage).
# Set it from your own fee tier: Binance.US fees can be higher than 0.1%.
DECISION_COST_PCT = float(os.getenv("DECISION_COST_PCT", "0.15"))

# Correct/wrong/neutral LABEL threshold, volatility-relative.
# A fixed ±2% is regime-blind: in a flat, mean-reverting market almost no
# trade moves ±2% in the horizon, so everything logs "neutral"; in a wild
# market ±2% resolves trivially. Instead the threshold scales with the
# asset's hourly ATR at trade time — "significant" relative to how much this
# asset actually moves. Uses ATR directly (not ATR×√horizon): in a ranging
# market net moves are far smaller than a random walk predicts, so √-scaling
# would over-shoot and keep everything neutral. Floored so noise-level moves
# stay neutral, capped so a volatility spike doesn't demand an absurd move.
OUTCOME_ATR_MULT      = 0.6   # correct/wrong if |move| > this × atr_pct
OUTCOME_MISSED_MULT   = 0.9   # hold = missed_opportunity if |move| > this × atr_pct
OUTCOME_MIN_THRESHOLD = 0.5   # floor (%) — moves smaller than this stay neutral
OUTCOME_MAX_THRESHOLD = 3.0   # cap (%) — never require more than this
OUTCOME_FALLBACK_ATR  = 1.5   # atr_pct to assume if the trade stored none

# Claude models
CLAUDE_MODEL         = "claude-haiku-4-5"   # frequent analysis — cheap
CLAUDE_DEEP_MODEL    = "claude-fable-5"     # deep reasoning: weekly review, thesis, reports, coin research
CLAUDE_DEEP_FALLBACK = "claude-opus-4-8"    # auto-serves the request if Fable's safety classifiers decline
CLAUDE_MAX_TOKENS = 512
