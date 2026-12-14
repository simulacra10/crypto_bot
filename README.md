# 🤖 Claude Crypto Bot — AI-Powered Multi-Coin Trading System

An **open-source AI cryptocurrency trading bot** built with **Claude AI (Anthropic)** — a multi-agent analysis pipeline, a machine-learning ensemble, real-time WebSocket monitoring, and a full Next.js dashboard. It trades **a checked list of liquid coins on Binance.US spot** (BTC and ETH every cycle, plus the strongest alts by momentum), with automated risk management, a self-learning feedback loop, and Telegram control. Every live trade waits for your ✅ in Telegram.

**Built by [Dinesh Wijethunga](https://dineshstack.com)** — full-stack developer & crypto trading-system architect.

> **About this fork** ([simulacra10/crypto_bot](https://github.com/simulacra10/crypto_bot)): built for **Binance.US**, for US residents (binance.com and its testnet refuse US connections; see [Binance.US](#binanceus)). It also adds live-trading safety fixes, multi-coin trading from a checked allowlist, `/risk` limits you can change from Telegram, a separately budgeted speculative sleeve (`/spec`) with bot suggestions, and a move from MySQL to PostgreSQL. See [Using the Bot](#-using-the-bot) for how to run it.

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://python.org)
[![Claude AI](https://img.shields.io/badge/Claude-Fable%205%20%2B%20Haiku-orange?logo=anthropic)](https://anthropic.com)
[![Binance.US](https://img.shields.io/badge/Binance.US-Spot%20API-yellow?logo=binance)](https://www.binance.us)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-blue?logo=postgresql)](https://www.postgresql.org)
[![Next.js](https://img.shields.io/badge/Next.js-16-black?logo=next.js)](https://nextjs.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![Stars](https://img.shields.io/github/stars/dineshstack/crypto_bot?style=social)](https://github.com/dineshstack/crypto_bot/stargazers)

> ⭐ **If this project helps you learn or build, please star it** — it's the simplest way to support the work and helps others discover it.

**Who is this for?** Developers and quant-curious traders who want a real, end-to-end reference for building an **AI trading system** — LLM agent orchestration, ML signal modelling, exchange execution, risk controls, and a production dashboard, all wired together. Use it to learn, fork it for your own strategy, or [contribute](#-contributing--collaborators-wanted).

> 🧪 **Status:** actively developed. It starts in **paper trading**: a simulated account on real Binance.US prices, so you can watch it trade for weeks before any real money is involved. This is a research and educational platform — **not** a get-rich-quick bot and not financial advice. See the [honest project status](#-project-status) and [disclaimer](#-disclaimer) before doing anything with real money.

---

## 📑 Table of Contents

- [Features](#-features)
- [Project Status](#-project-status)
- [Architecture](#-architecture)
- [Tech Stack](#-tech-stack)
- [Multi-Agent Claude Pipeline](#-multi-agent-claude-pipeline)
- [ML Ensemble Model](#-ml-ensemble-model)
- [Risk Management](#-risk-management)
- [Data Sources](#-data-sources)
- [Dashboard](#-dashboard)
- [Telegram Commands](#-telegram-commands)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Using the Bot](#-using-the-bot)
- [Going Live](#-going-live)
- [Running the Tests](#-running-the-tests)
- [Project Structure](#-project-structure)
- [Contributing — Collaborators Wanted](#-contributing--collaborators-wanted)
- [Write-ups](#-write-ups)

---

## ✨ Features

### Trading Intelligence
- **3-Agent Claude AI Pipeline** — Market Analyst, Sentiment Analyst, and Decision Maker run in parallel for every analysis cycle
- **ML Stacking Ensemble** — XGBoost + LightGBM meta-learner with 86% accuracy, trained on 5000+ candles across 3 timeframes
- **HMM 5-State Regime Detection** — Hidden Markov Model classifies market as strong_trend, weak_trend, range, high_vol, or crash with 3-bar persistence filter
- **15+ Data Sources** — Technical indicators, news, social sentiment, on-chain, options, whale monitoring, macro correlations, MVRV-Z score (binance.com futures data only with `EXCHANGE=binance`)
- **Multi-Coin Trading** — a checked allowlist of liquid coins (`config.UNIVERSE`), validated against the exchange at startup: on Binance.US today that's BTC, ETH, SOL and XRP. Each cycle analyses BTC and ETH, every coin the bot holds, and the top 3 of the rest by momentum, strongest first. Each coin is analysed as itself: its own name, news, prices and limits
- **Self-Learning Loop** — Grades each decision against its outcome (default 12h window), turns mistakes into one-line lessons, and injects them into future Claude prompts

### Risk Management
- **Quarter-Kelly Position Sizing** — Conservative 0.25× Kelly with 10pp win-rate discount
- **ATR-Based Regime Stops** — Dynamic stop-loss/take-profit that adapts to volatility regime
- **Circuit Breakers** — Daily loss halt (3%), weekly loss halt (6%), 5 consecutive losses, drawdown sizing cut (10%) and full halt (20%), 3 failed cycles in a row, equity MA filter
- **No-Edge Skip** — once 20+ trades have an outcome and Kelly says there's no edge, buys are skipped instead of forced to the minimum size
- **Per-Coin Limits** — each coin has its own max trade and max share of the portfolio; at most 4 coins held at once
- **RL Position Management** — Q-learning agent adjusts position sizing based on market state and PnL
- **Live Trade Approval** — Every buy/sell (take-profits included) in live mode waits for your Telegram ✅, with ½× / 2× size buttons showing the exact order
- **Paper Trading** — the default: a simulated account on real Binance.US prices, with fees, slippage, precision, minimums and resting stops that fire on real candles, kept in the database across restarts

### Your Controls (Telegram)
- **`/risk`** — change trade size, per-coin and total-crypto caps, and tighten circuit breakers from chat, always inside hard ceilings set in code
- **Speculative Sleeve (`/spec`)** — trade coins outside the allowlist with your own separate budget and exits; its losses never trip the main circuit breakers
- **Bot Suggestions** — while the sleeve has a budget, the bot proposes up to 2 researched spec trades a day; nothing is bought without your press, and `/spec suggestions` tracks how its picks did

### Real-Time Monitoring
- **Binance.US WebSocket Streams** — Live price updates for every coin traded or held (BTC always)
- **Flash Crash Detection** — a >2% drop in 5 minutes that holds for a minute → Telegram alert + emergency analysis (at most one an hour)
- **Volume Spike Detection** — 5× above average triggers alert
- **Liquidation Cascade Monitoring** — Futures liquidation data from binance.com (not available on Binance.US)

### Advisory Tools
- **Coin Screening** — Top 50 cryptocurrencies ranked by momentum score with risk tiers
- **Market Reports** — Claude Opus generates weekly/monthly market reports for client distribution
- **Investment Thesis Generator** — Deep analysis of any cryptocurrency with entry/exit levels, position sizing, risk factors
- **New Coin Research** — Scan trending coins, score 0-100 across 5 dimensions (team, tech, market, tokenomics, use case)

### Dashboard (Next.js)
- **Real-Time Dashboard** — Portfolio value, win rate, Sharpe ratio, agent reasoning, derivatives panel
- **Trade Detail Panel** — Click any trade to see full 3-agent reasoning, ML prediction, risk data
- **Performance Analytics** — Sharpe, Sortino, drawdown, profit factor, per-asset breakdown
- **AI Logs** — Every prompt sent to Claude and every response, grouped by analysis cycle
- **Auto-Refresh Toggle** — Live/Paused mode with 30s refresh
- **Health Bar** — Drawdown %, daily P&L, streak, risk level in header
- **Role-Based Access** — Multi-user login with admin / advisor / client roles (Laravel Sanctum + Spatie permissions); navigation adapts to each user's role
- **Contextual Tooltips** — Every metric has a plain-English `?` hover explanation
- **System Guide** — Complete documentation for users and advisors

---

## 🚦 Project Status

**Honest and up to date** — because that's what makes this useful to learn from.

- ✅ **Fully functional** end-to-end: analysis → decision → risk-managed execution → dashboard, tested on binance.com's **testnet**. The Binance.US support is new: it runs in paper mode, and hasn't placed a real Binance.US order yet.
- 🧪 **In the evaluation phase.** The system is being forward-tested to measure whether the strategy has a real, cost-adjusted edge before any real capital is committed.
- 📊 **What the backtests show so far:** the current strategy behaves like a **defensive, market-neutral scalper** — it sidesteps drawdowns well but does **not** beat simple buy-and-hold in bull markets. Out-of-sample tests survive a placebo/leakage check, but realized returns are small. It is a solid *engineering* platform; the *alpha* is still an open research question.
- 🎯 **This is exactly where contributors can help** — strategy research, better signals, and honest evaluation are the most valuable open problems here.

> **Bottom line:** treat this as a serious, well-engineered reference implementation and a research sandbox — not a proven money printer. That framing is deliberate.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                    VPS (Ubuntu 24.04)                │
│                                                     │
│  ┌──────────────┐    ┌──────────────┐   ┌────────┐ │
│  │  Trading Bot  │───▶│  PostgreSQL  │◀──│  API   │ │
│  │  (main.py)    │    │  (14 tables) │   │ Server │ │
│  └──────┬───────┘    └──────────────┘   │ :8100  │ │
│         │                                └───┬────┘ │
│  ┌──────▼───────┐                           │      │
│  │  Claude AI    │    ┌──────────────┐      │      │
│  │  (3 agents)   │    │  WebSocket   │      │      │
│  └──────────────┘    │ (Binance.US) │      │      │
│                      └──────────────┘      │      │
│  ┌──────────────┐                    ┌─────▼────┐ │
│  │  ML Model     │                    │  nginx   │ │
│  │  (XGB+LGB)    │                    │  :443    │ │
│  └──────────────┘                    └─────┬────┘ │
└─────────────────────────────────────────────┼──────┘
                                              │
                              ┌────────────────▼───────────┐
                              │   Dashboard (Next.js)      │
                              │   Vercel / VPS :3004       │
                              └────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **AI Engine** | Claude Haiku 4.5 (fast 4h analysis), Claude Fable 5 (deep reasoning: weekly reviews, research, reports) with Claude Opus 4.8 fallback |
| **ML Model** | XGBoost + LightGBM stacking ensemble, Optuna hyperparameter tuning |
| **Regime Detection** | Gaussian HMM (hmmlearn) with persistence filter |
| **Feature Selection** | Boruta-SHAP (with scikit-learn fallback) |
| **Trading** | Binance.US Spot API via CCXT (`binanceus`) |
| **Real-Time Data** | Binance.US WebSocket (websockets library) |
| **Database** | PostgreSQL 17 (psycopg 3) |
| **API Server** | FastAPI + Uvicorn |
| **Dashboard** | Next.js 16, React 19, Tailwind CSS 4, Recharts, TradingView Lightweight Charts |
| **Bot Control** | python-telegram-bot (Telegram Bot API) |
| **Deployment** | systemd services, nginx reverse proxy, logrotate |
| **Language** | Python 3.12 (bot), TypeScript (dashboard) |

---

## 🧠 Multi-Agent Claude Pipeline

The bot uses **3 specialized Claude agents** instead of a single prompt:

### Agent 1: Market Analyst
Analyzes 20+ technical indicators, derivatives data, and WebSocket real-time stream. Runs on **Claude Haiku** for speed.

**Inputs:** RSI, MACD, Bollinger Bands, Stochastic RSI, ATR, OBV, VWAP, Ichimoku, funding rate, open interest, long/short ratio, Fear & Greed index (with 7-day trend), multi-timeframe regime consensus. The funding, open-interest and long/short inputs come from binance.com futures and show as N/A on Binance.US.

### Agent 2: Sentiment Analyst
Analyzes external signals from 8 data sources. Runs in **parallel** with Agent 1.

**Inputs:** News headlines (RSS), Reddit sentiment, on-chain data (hash rate, mempool), cross-asset correlations (DXY, S&P500, Gold, VIX), Deribit options (put/call, DVOL, max pain, composite flow score), whale transactions (on-chain, plus binance.com order flow when available), MVRV-Z score.

### Agent 3: Decision Maker
Synthesizes both assessments + ML prediction + portfolio state + past lessons. Has hard rules:
- Won't buy when the coin is near its allocation cap (5 points under it: 55% for BTC, 20% for ETH, 10% for alts)
- Won't sell if RSI > 45 (avoid panic-selling uptrends)
- Defaults to HOLD when signals conflict
- Rejects trades with R:R < 1.0

All Claude API calls are **logged** to the database with full prompt + response for audit transparency.

---

## 📈 ML Ensemble Model

**Architecture:** Stacking ensemble — XGBoost + LightGBM base learners → LogisticRegression meta-learner

| Metric | Value |
|--------|-------|
| Accuracy | 86% (4-fold purged walk-forward CV) |
| F1 Score | 0.80 |
| Features | 62 across 3 timeframes (1h, 4h, 1d) |
| Labels | Triple Barrier (buy/hold/sell) |
| Tuning | 100 Optuna trials (60 XGB + 40 LGB) |
| Retrain | Weekly + drift-triggered (accuracy < 47%) |

**Feature groups:** RSI, Stochastic, MACD histogram, Bollinger position/width, SMA distance, ATR%, volume ratio, returns (1h–48h), volatility (6h–48h), EMA crossovers, OBV change, candle patterns, cyclical time, on-chain (fees, mempool, hash rate), regime encoding.

---

## 🛡️ Risk Management

| Protection | How It Works |
|-----------|-------------|
| **Quarter-Kelly Sizing** | 0.25× Kelly fraction with 10pp win-rate discount, 20% hard cap |
| **ATR Regime Stops** | 1.5× ATR in loss streaks, 2× normal, 3× in high vol |
| **Circuit Breakers** | Daily 3% halt, weekly 6% halt, 5 consecutive losses, 10% drawdown sizing cut, 20% full halt, 3 failed cycles. A halt survives restarts until you send `/start` |
| **No-Edge Skip** | With 20+ evaluated trades and Kelly ≤ 0, buys are skipped (sells are never blocked) |
| **RL Position Manager** | Q-learning adjusts sizing (0.3×–1.2×) based on RSI/trend/vol/PnL state |
| **Live Approval** | Telegram ✅ / ½× / 2× / ❌ buttons for every trade in live mode, take-profits included; expires after 5 minutes |
| **Telegram Access** | Commands and buttons are accepted only from your chat and your user id (set `TELEGRAM_ALLOWED_USER_IDS` for a group chat) |
| **Hard Ceilings** | `/risk` can't go above `config.RISK_CEILINGS`, and circuit breakers can only be tightened from chat |
| **Grid/DCA Strategy** | **Off by default, and testnet only** (`GRID_ENABLED` is ignored in live mode, so it never runs on Binance.US): it trades without approval |
| **Your Own Orders** | The bot tags every order it places and only ever cancels orders with its tag, so orders you place by hand are left alone. On a binance.com account the bot traded before tagging, cancel its old untagged stops by hand |
| **Order Journal** | Every market order is written to the database before anything happens (for a sell, before its stop-loss comes off, with that stop) and carries its own id. Its fill is recorded, and the entry deleted, in one database transaction, so a fill is booked exactly once even across a crash. If the position's stop-loss isn't in place afterwards, the entry stays as a protection task until a stop is verified on the exchange. If the exchange's answer is lost (a timeout, a server error, a fill that isn't final), the bot looks the order up by its id; if it still can't tell, it **halts** without changing any record. See [Interrupted orders](#interrupted-orders) |
| **One Database per Account** | A database belongs to one exchange, one mode (paper, testnet or live) and, for testnet and live, one exchange account. The bot refuses to start on a database recorded for another, so paper positions, history and halts never drive live trades, nor one account's another's |
| **Flash Crash Detection** | >2% drop in 5min → emergency alert + immediate analysis |
| **Allocation Caps** | BTC max 60%, ETH max 25%, other coins max 15% each, total crypto max 80%. Trade size: BTC $6–15, ETH $6–10, alts $6–8 |
| **Position Limit** | At most 4 coins held at once (`MAX_OPEN_POSITIONS`); a buy that would open a 5th is refused, and new coins stop being analysed until one closes |
| **Spec Sleeve** | Spec trades have their own budget (off until you set one, at most 25% of the portfolio); their P&L is kept out of the core portfolio the circuit breakers watch |

---

## 📡 Data Sources

All free, no paid API subscriptions required:

| Source | Data | API |
|--------|------|-----|
| **Binance.US** | Prices, candles, volume, live trades | REST + WebSocket |
| **binance.com futures** | Funding rate, OI, long/short, liquidations (only with `EXCHANGE=binance`) | REST + WebSocket |
| **CoinGecko** | Market cap, rankings, coin details, trending | REST (free tier) |
| **Alternative.me** | Fear & Greed Index (30-day history) | REST |
| **Deribit** | Options put/call ratio, DVOL, max pain, IV skew | REST (public) |
| **Blockchain.info** | Hash rate, transaction count, large transactions | REST |
| **Mempool.space** | Fee rates, mempool size | REST |
| **Reddit RSS** | r/Bitcoin, r/CryptoCurrency sentiment | RSS |
| **CoinDesk/CoinTelegraph** | Crypto news headlines | RSS |
| **Reuters/Kitco** | Macro + gold news | RSS |
| **yfinance** | DXY, S&P500, Gold, US 10Y, VIX | Python library |
| **bitcoin-data.com** | MVRV-Z Score | REST |

---

## 📊 Dashboard

The Next.js dashboard provides full visibility into the trading system:

| Page | Description |
|------|-------------|
| **Dashboard** | Portfolio overview, performance banner, agent reasoning, derivatives panel |
| **Trades** | Full history with click-to-expand detail (3-agent output, ML, risk data) |
| **Analytics** | Sharpe, Sortino, drawdown, profit factor, per-asset breakdown (7d/30d/all) |
| **Screening** | Top 50 coins table: momentum score, sparklines, risk tiers |
| **Reports** | AI-generated market reports from Claude Opus |
| **Research** | Coin research with 5-dimension scoring |
| **AI Logs** | Every Claude API call — full prompt + response audit trail |
| **Backtests** | Historical backtest results with equity curves |
| **Lessons** | Self-correction loop + weekly Opus deep reviews |
| **Activity** | Raw bot event log (trades, errors, circuit breakers) |
| **Guide** | Complete system documentation for users |

Dashboard repo: [crypto_bot_dashboard](https://github.com/dineshstack/crypto_bot_dashboard)

---

## 💬 Telegram Commands

### Trading
| Command | Description |
|---------|-------------|
| `/start` | Start the trading loop. Also clears a circuit-breaker halt and restarts the loss-streak count |
| `/stop` | Pause the bot (stays paused across restarts until `/start`) |
| `/orders` | Interrupted orders that keep trading off; `/orders drop ID` once you've settled one by hand (see [Interrupted orders](#interrupted-orders)) |
| `/status` | Portfolio: each coin held with its value, share, average entry and unrealised P&L; open positions out of 4; the coins being analysed; live prices |
| `/analyze` | Run a full cycle now |
| `/history` | Last 5 trades with outcomes |
| `/performance` | Analytics report with a per-coin section (`/performance 7` for the last 7 days) |
| `/lessons` | Lessons Claude has learned from past decisions |
| `/review` | Run the weekly deep review now |

### Your limits and coins
| Command | Description |
|---------|-------------|
| `/risk` | Show every risk setting with its default and allowed range; change or reset one (see [Changing risk limits](#changing-risk-limits)) |
| `/universe` | The coins the bot may trade, any dropped at startup and why, and which coins the last cycle analysed (anchor, held or top 3) with their momentum scores |
| `/spec` | Speculative sleeve: status, open (`/spec PEPE 8`), close, suggestions, reset (see [The speculative sleeve](#the-speculative-sleeve)) |
| `/buy` | Buy a universe coin at the size you choose (see [Buying by hand](#buying-by-hand)) |
| `/fear` | Fear sleeve: buys BTC once a day in extreme fear, by rule; `/fear sell` to sell it (see [The fear sleeve](#the-fear-sleeve)) |

### Advisory
| Command | Description |
|---------|-------------|
| `/screen` | Scan top 50 coins by momentum |
| `/report` | Weekly market report (Claude Opus); `/report 30` for 30 days |
| `/thesis SOL` | Investment thesis for any coin |
| `/thesis SOL 5000` | Thesis for $5K portfolio |
| `/newcoins` | Scan & score new/trending coins |
| `/research BTC` | Deep-dive any coin |
| `/watchlist` | Saved investment watchlist |
| `/help` | All commands |

---

## 🚀 Installation

### Prerequisites
- Ubuntu 24.04 LTS VPS (8 CPU, 32GB RAM recommended)
- PostgreSQL 15 or newer (`install.sh` installs it)
- Python 3.12
- A [Binance.US](https://www.binance.us) account with a **spot-trading-only** API key (no withdrawals, restricted to your server's IP). Binance.US isn't available in every US state: check yours
- An Anthropic API key and a Telegram bot token (from @BotFather)
- Node.js 22+ (only for the dashboard)
- A server in the US, or anywhere else Binance.US serves (the server's location is what the exchange checks)

### Quick Start
```bash
# 1. Get the code
git clone https://github.com/simulacra10/crypto_bot.git
cd crypto_bot

# 2. Install: Python venv, dependencies, PostgreSQL, systemd services, logrotate
bash deploy/install.sh          # creates .env from .env.example and waits while you edit it

# 3. Start the bot and the API server
sudo systemctl start crypto-bot crypto-bot-api
journalctl -u crypto-bot -f     # or: tail -f logs/bot.log
```

The API server listens on `127.0.0.1:8100` only, since it speaks plain HTTP. Reach it through nginx with HTTPS (set `API_HOST` before running `install.sh` to change this). Run by hand (`venv/bin/python api_server.py`), it also binds `127.0.0.1` unless `API_HOST` says otherwise.

The bot starts in paper trading (`PAPER=true` in `.env`): a simulated $200 account on real Binance.US prices, so your first runs risk nothing. See [Paper trading](#paper-trading). The bot creates its tables on startup, starts its trading loop on its own, and sends a start message to Telegram that includes which coins passed the startup check. Send `/status` and `/universe` to see where it stands.

### PostgreSQL

`install.sh` sets up the database by running `deploy/setup_postgres.sh`:

1. Installs PostgreSQL if it's missing, and starts it.
2. Creates the database user (`PG_USER`, default `crypto_bot`). It gets a random password, saved to `.env` as `PG_PASSWORD`; if you already put a password there, that one is used.
3. Creates the database (`PG_DATABASE`, default `crypto_bot`), owned by that user.
4. Checks the bot can log in with the settings in `.env`, and makes `.env` readable by you only.

It's safe to re-run (`bash deploy/setup_postgres.sh`): each step is skipped when it's already done, and an existing user or database is never changed. If `.env` sets `DATABASE_URL`, or `PG_HOST` points to another machine, it does nothing; set that database up yourself.

The bot creates its tables from `postgres_schema.sql` on every start. It's idempotent, so new tables and indexes land on the next restart.

### Binance.US

The bot is set up for Binance.US (`EXCHANGE=binanceus`, the default). The original project traded on binance.com, which, like its testnet, refuses connections from the US. Compared with binance.com:

- **No testnet.** [Paper trading](#paper-trading), the default, stands in for it: a simulated account on real Binance.US prices.
- **Fewer coins.** Binance.US trades about 1% of binance.com's volume, so a coin needs $100k of 24h volume to be traded (binance.com: $20M). Today that keeps BTC, ETH, SOL, XRP, ADA and DOGE; `/universe` shows what was dropped and why. The volumes are checked at every start, so coins come back if they pick up.
- **No futures data.** Funding rates, open interest, long/short ratios and liquidations come from binance.com futures, so the analysis shows them as N/A, as it does binance.com's whale and exchange-flow reads.
- **The ML model is trained on Binance.US.** A model trained on binance.com gives no signal here: its volume features learned volumes about 100 times higher. On its first cycle the bot retrains on Binance.US history, which took 18 minutes on 8 cores in testing. A test run (December 2026), trained on 3 years ending 3 months ago and backtested on the 3 months it never saw: 6 trades, 5 wins, +0.33%, 0.14% maximum drawdown. With its signals lagged 24 hours, the same backtest loses (2 wins in 7, −0.36%), so the harness isn't leaking. Six trades is far too few to show an edge; treat it as a check that the pipeline works on Binance.US, not as evidence it makes money. Its 89% cross-validation accuracy means little: 87% of the labels are "hold".
- **Fees.** Check your Binance.US fee tier and set `DECISION_COST_PCT` (fee plus slippage per side, in %), so trade results are measured net of what you really pay.
- **USDT pairs.** The bot trades USDT pairs, which have the most volume on Binance.US. Convert the USD you deposit to USDT in your spot wallet.
- **Thin markets.** On a thin order book one trade can print 2% lower and recover in seconds, and every flash-crash alert starts a full extra analysis. So a drop must hold for 60 seconds to count (`FLASH_CRASH_CONFIRM_SEC`), and emergency analyses run at most once an hour (`EMERGENCY_MIN_GAP_MIN`). On 30 days of Binance.US candles that cut the extra cycles from 36 a month to 12.

Outside the US, set `EXCHANGE=binance` to trade on binance.com, with the futures data; its testnet is `PAPER=false` with `TESTNET=true`.

### Moving from MySQL
The bot used MySQL until December 2026. To bring the history across (trades, lessons, and the saved state: halts, positions, the spec sleeve, `/risk` settings):
```bash
sudo systemctl stop crypto-bot crypto-bot-api        # nothing may write during the copy
venv/bin/python migrate_mysql_to_postgres.py --check  # row counts, writes nothing
venv/bin/python migrate_mysql_to_postgres.py          # copy (all or nothing, ids kept)
sudo systemctl start crypto-bot crypto-bot-api
```
It reads the old `MYSQL_*` settings and the new `PG_*` / `DATABASE_URL` from `.env`, and refuses to write into tables that already have rows (`--replace` empties them first, for a re-run).

### Train ML Model
```bash
source venv/bin/activate
python3 -c "import ml_signal, market_data as md; e=md.get_exchange(); ml_signal.train_model(e)"
```

---

## ⚙️ Configuration

### Secrets and settings (`.env`)

Copy `.env.example` to `.env` (the install script does this) and set:

| Setting | Required | What it is |
|---|---|---|
| `ANTHROPIC_API_KEY` | yes | Claude API key |
| `BINANCE_API_KEY`, `BINANCE_SECRET` | live only | Your Binance.US API key: spot trading only, withdrawals off, IP-restricted. Paper trading doesn't use them |
| `EXCHANGE` | | `binanceus` (default, Binance.US) or `binance` (binance.com, outside the US). See [Binance.US](#binanceus) |
| `TELEGRAM_BOT_TOKEN` | yes | From @BotFather |
| `TELEGRAM_CHAT_ID` | yes | Your chat id (from @userinfobot). In a private chat, only you can command the bot |
| `TELEGRAM_ALLOWED_USER_IDS` | group chats | Comma-separated user ids allowed to run commands and press buttons. In a group without it, everyone is refused |
| `PG_PASSWORD` | filled in for you | Database password, generated by `install.sh` for a local database. `PG_HOST`, `PG_PORT`, `PG_USER`, `PG_DATABASE` default to `127.0.0.1`, `5432`, `crypto_bot`, `crypto_bot` |
| `DATABASE_URL` | instead of `PG_*` | e.g. `postgresql://crypto_bot:pass@127.0.0.1:5432/crypto_bot` |
| `API_SECRET_KEY` | for the dashboard | `openssl rand -hex 32` |
| `PAPER` | | `true` (default) = [paper trading](#paper-trading): simulated account, real prices, your keys unused. `false` turns it off |
| `TESTNET` | | Read only with `PAPER=false`: `false` = live; `true` (default) = binance.com's testnet with `EXCHANGE=binance` (Binance.US has none, so the bot refuses to start) |

`PAPER` and `TESTNET` take only `true` or `false` (any case). Anything else, a typo included, stops the bot at startup rather than guess which mode you meant.
| `PAPER_START_USDT` | | Paper account's starting USDT (default `200`) |
| `PAPER_FEE_PCT`, `PAPER_SLIPPAGE_PCT` | | Paper fills: fee per fill, taken from what you receive (default `0.1`), and slippage beyond the bid/ask (default `0.05`), in % |
| `DECISION_COST_PCT` | | Fee + slippage per side, in %, taken off each trade's measured result (default `0.15`). Set it from your fee tier |
| `BOT_AUTO_START` | | `true` (default): the loop starts when the process starts, unless a halt or `/stop` is in force |
| `GRID_ENABLED` | | `false` (default). Ignored in live mode; leave it off |
| `DB_TIMEZONE` | | Database session time zone; defaults to the server's |
| `NEWS_API_KEY`, `COINGECKO_API_KEY`, `LUNARCRUSH_API_KEY` | optional | Higher rate limits / extra sources |
| `MYSQL_*` | migration only | Read by `migrate_mysql_to_postgres.py`; remove after migrating |

### Strategy settings (`config.py`)

These are code settings: change them in `config.py` and restart the bot.

| Setting | Default | What it does |
|---|---|---|
| `UNIVERSE` | BTC ETH SOL XRP BNB DOGE ADA AVAX LINK TON | Coins the bot may trade on its own (USDT pairs). Each is checked against the exchange at startup: TON isn't listed on Binance.US, and most others are too thin |
| `SYMBOLS` | BTC, ETH | Anchors: analysed every cycle whatever their rank |
| `CYCLE_TOP_N` | 3 | Universe coins added each cycle by momentum rank. Each analysed coin costs 3 Claude calls |
| `MAX_OPEN_POSITIONS` | 4 | Coins the bot may hold at once. Counts coins the bot bought and still holds, BTC and ETH included |
| `ASSET_CONFIG` / `DEFAULT_ASSET_LIMITS` | BTC $6–15 / 60%, ETH $6–10 / 25%, others $6–8 / 15% | Per-coin trade size and max share of the portfolio |
| `UNIVERSE_MIN_QUOTE_VOLUME_USD` | $100k ($20M on binance.com) | Minimum 24h volume to stay in the universe (skipped on testnet) |
| `ANALYSIS_INTERVAL_HOURS` | 4 | Time between cycles |
| `FLASH_CRASH_CONFIRM_SEC` / `EMERGENCY_MIN_GAP_MIN` | 60 s / 60 min | A 2%-in-5-minutes drop must hold this long to wake an emergency analysis, and emergency analyses are at least this far apart |
| `TAKE_PROFIT_PCT` | 1.5 | The bot sells a position this % above its average entry |
| `APPROVAL_MAX_DRIFT_PCT` | 2% | A live trade isn't placed if the price moved more than this while you were approving |
| `RISK_CEILINGS` | max trade $30, crypto 90%, one coin 60%, spec 25% | The most `/risk` can ever allow |
| `ALT_REVIEW_TRADES` | 30 | Alt trades with an outcome before the one-time review reminder |

---

## 🧭 Using the Bot

### What happens each cycle

Every 4 hours (or on `/analyze`):

1. **Portfolio checks.** The bot values every coin held, grades past decisions into lessons, and checks the circuit breakers. If one trips, nothing trades.
2. **Choosing coins.** It ranks the universe by momentum (7- and 30-day change, 20-day average, from the exchange's daily candles) and picks BTC, ETH, every coin it holds, and the top 3. `/universe` shows the latest pick.
3. **Each coin, strongest first:** take-profit check → three Claude agents (+ ML for BTC) → timeframe, allocation and position-limit gates → your approval (live) → order with a stop-loss.
4. **Summary.** A Telegram message per coin with the decision and the reason.

A hold is the most common outcome. In paper mode (and on binance.com's testnet), trades execute without asking.

### Paper trading

Paper trading is the default (`PAPER=true`). The whole bot runs as it would live: the analysis, sizing, circuit breakers, coin selection, `/spec` and suggestions. But the account is simulated, on real Binance.US prices, and your API keys are never used. Trades execute without asking, as on a testnet.

The simulated account starts with $200 of USDT (`PAPER_START_USDT`) and is kept in the database, so it survives restarts. It behaves like the real one:

- Buys fill at the live ask, sells at the live bid, plus `PAPER_SLIPPAGE_PCT`.
- The fee (`PAPER_FEE_PCT`) comes out of what you receive: the coin on a buy, USDT on a sell. That's what Binance.US does unless you pay fees with BNB.
- The exchange's precision and minimum order value apply, and an order is refused for insufficient balance just as it would be.
- Stop-losses rest and lock the coins they cover. They fire on real 1-minute candles, including while the bot sleeps between cycles: the candles since the last look are checked.

`/status` shows a line for the paper account: when it started, fills, fees paid and stops resting. Two simplifications: a fill doesn't move the market (the bot's orders are tiny next to the volume), and a stop-limit that triggers fills at its trigger price unless the price gapped below its limit.

To start over, stop the bot and run `venv/bin/python paper_exchange.py reset [USDT]`. That resets only the simulated account; the bot's trade history and positions stay, so for a clean slate use a fresh database as well.

#### One database per account

The database records which account it belongs to the first time the bot starts on it: the exchange and mode (e.g. `binanceus:paper`), and for testnet and live the exchange account the API key belongs to. Started with any other, the bot refuses and says so: positions, the spec sleeve, halts, `/risk` settings and the trade history behind sizing and the circuit breakers would otherwise carry from paper into live, or from one Binance.US account into another. Give each account its own database: set `PG_DATABASE` in `.env` (e.g. `crypto_bot_live`), then run `bash deploy/setup_postgres.sh` to create it.

The exchange account is recognised by its user id where the exchange reports one, so a new API key for the same account just works. Where it doesn't, the bot falls back to a fingerprint of the API key: after rotating the key, stop the bot and run `venv/bin/python account.py bind --force` to confirm it's the same account.

A database with trading history from before this check isn't bound yet, so the bot refuses it until you say whose it is. If it belongs to the account `.env` selects, stop the bot and run `venv/bin/python account.py bind`. The same goes for a testnet or live database bound before exchange accounts were recorded: with trading history, it won't adopt whatever API key is in `.env` until you confirm with `account.py bind`.

### Approving trades (live mode)

Each live trade arrives as a message with the coin, the exact order size after every limit, and the decision's reasoning:

- **✅ Execute**: place the order as shown.
- **½× / 2×**: place it at half or double size. A button appears only when that size is valid and differs from 1×; 2× is still capped at the coin's max trade.
- **❌ Reject**, or no answer within 5 minutes: nothing is placed.

Take-profit sells ask the same way.

After you press, the bot checks again before placing the order. It is **not placed** if, while you were deciding, the bot was stopped or halted, the price moved more than 2% (`APPROVAL_MAX_DRIFT_PCT`), or a cap or the position limit was reached. Buys are placed by dollar amount, so an order never spends more than the amount you approved.

Sells are checked the same way: a take-profit or `/spec close` is refused if the position changed while you decided or the price moved more than 2%, a take-profit also if the gain fell under `TAKE_PROFIT_PCT`, and neither sells more than is held at that moment.

An approval belongs to the trading session it was given in. After `/stop`, a ✅ on an earlier prompt or suggestion places nothing, even once you `/start` again.

### Changing risk limits

```text
/risk                       show every setting, its default and allowed range
/risk max_trade 12          largest single trade, any coin ($)
/risk ETH max_trade 8       largest trade in one coin ($)
/risk SOL max_alloc 10      one coin's max share of the portfolio (%)
/risk max_crypto 70         total crypto share of the portfolio (%)
/risk daily_loss_halt 2     tighten a circuit breaker (they can't be loosened from chat)
/risk reset max_trade       back to the default (/risk reset = all)
```

Values outside a setting's range are refused with the reason. Changes apply straight away and survive restarts.

### Choosing which coins it trades

- **Add or remove a coin:** edit `UNIVERSE` in `config.py` and restart. At startup each coin is checked (USDT pair listed and trading, not a stablecoin/wrapped/leveraged token, exchange minimum within its max trade, ≥ $100k daily volume on Binance.US). Failures are dropped with a reason in the start message and `/universe`.
- **Change its limits:** add an `ASSET_CONFIG` entry for it, or use `/risk COIN max_trade` / `max_alloc`.
- **A coin you remove while it's still held** keeps its stop on the exchange and its take-profit check; the bot just stops buying it.
- Universe coins can't be spec-traded, and spec coins can't be in the universe: a core sell cancels a coin's open orders, which would remove a spec stop.

### Buying by hand

For the coins the bot trades (the universe), at a size you choose:

```text
/buy BTC 100                        buy $100 of BTC, with the bot's usual stop
/buy BTC 50%                        half the portfolio
/buy BTC 20 stop 15                 your own stop, 15% under the price (a stop-market)
/buy BTC 20 nostop                  no stop; one already on the coin stays as it is
```

It shows the spend, the stop and the take-profit, and buys only on your ✅, after re-checking the price (±2%), the caps and that the bot is still trading. The bot's sizing and per-trade maximum don't apply; the exchange minimum, your USDT, the coin's and total crypto's allocation caps and the position limit do. The stop covers your whole position in the coin. It becomes part of the bot's position: the take-profit sells all of it once it's `TAKE_PROFIT_PCT` over its average entry (checked at each analysis), and a later buy by the bot replaces your stop with its usual one. Manual buys aren't counted as the strategy's trades (Kelly, the loss streak and Claude's trade history stay the bot's own).

### The fear sleeve

A contrarian rule, run by code rather than Claude: while the [Crypto Fear & Greed index](https://alternative.me/crypto/fear-and-greed-index/) is **under 20**, the bot buys a fixed amount of BTC **once a day** (UTC) until the sleeve's budget is spent. It never sells on its own.

```text
/risk fear_budget $60               turn it on with a budget (or 30% of the portfolio; at most 50%)
/risk fear_daily $5                 how much it buys a day (default $5)
/fear                               Fear & Greed today, what's held, cost, value, room left
/fear sell                          sell everything the sleeve holds (asks ✅ first)
/risk reset fear_budget             turn it off (what it holds stays in the sleeve)
```

- **When:** it checks at each analysis (every 4 hours) and buys at most once a UTC day. The amount is cut to the room left in the budget, or to your free USDT less $0.50, as long as that's above the exchange minimum.
- **No approval in paper trading.** It buys and tells you in Telegram. In live trading, each buy asks ✅ in the background (the analysis doesn't wait); a no, or no answer within the hour, skips the day.
- **No stop-loss and no take-profit, by design.** The budget is the limit: the sleeve never holds more than that at cost. Selling is up to you.
- **Kept apart from the bot's own BTC.** Its coins and P&L are taken out of the portfolio the strategy and the circuit breakers see (like `/spec`), so the bot's stop, take-profit, trims and allocation caps never touch them, and a fall in them can't halt the main strategy. The bot's stops are never sized over the sleeve's coins.
- It runs only while the bot is trading: `/stop` or a circuit-breaker halt pauses it too. `/fear sell` works either way.

Why this shape: on daily Fear & Greed and BTC prices from February 2018 to December 2026, $10 bought on each day under 20 and held got a better average price than $10 bought every day, in each era (2018–19, 2020–21, 2022–23, 2024–26). But it was more often down than up 3–6 months later (median −6% after 180 days), and every exit tried gave most of the gain back: selling at +1.5%, at +30%, or when the index recovered past 60 or 75. Fear can also last for months while prices keep falling, as in 2018, 2022 and most of 2026. Treat it as a way to get a better average price on BTC you mean to hold for a long time, not as a trade.

### The speculative sleeve

For coins outside the universe that you want to trade yourself, with a separate budget:

```text
/risk spec_budget $20               turn the sleeve on with a fixed budget (or 10% of the portfolio)
/spec PEPE 8                        buy $8 of PEPE, default stop 25% below entry
/spec PEPE 8 stop 30 tp 50          your own stop and take-profit
/spec PEPE 8 nostop                 no stop order
/spec                               budget, room left, open positions
/spec close PEPE                    sell a spec position
/spec suggestions                   how the bot's suggested picks did
/spec reset                         forget realised losses (restores room)
```

Every open and close asks for ✅ first, and only one spec order runs at a time, so two approvals can't both spend the same room. Adding to an open position moves its stop to cover the whole position. If a sell only partly fills, the rest stays in the sleeve with its stop put back. Room is the budget minus open cost and realised losses, so losses stop at the budget until you raise it or reset. Spec P&L is kept out of the core portfolio, so it never trips the main circuit breakers.

While the sleeve has a budget, the bot scans new and trending coins once a day and suggests at most 2. Each suggestion has passed code filters (exchange volume, history, price match) and Claude research (score ≥ 70). It shows the research, size and exits with **½× / ✅ Take it / 2× / ❌ Dismiss**, stays open 12 hours, and is refused if the price moved more than 10% since.

### Monitoring

- **`/status`** for positions, **`/performance`** for the record (overall and per coin), **`/history`** for the last trades, **`/lessons`** for what it has learned.
- **Alerts** arrive on their own: circuit-breaker halts, flash crashes and volume spikes, orders that failed or were left without a stop, and the one-time review after 30 alt trades.
- **Logs:** `logs/bot.log`; in the database, the `trades` table (every decision, holds included) and the `events` table (trades, coin selections, risk changes, halts).

### Pausing and halts

`/stop` pauses trading, and the pause survives restarts. A circuit breaker halts the same way and tells you why. Review what happened, then `/start` to resume: it clears the halt and restarts the loss-streak count.

While stopped or halted, no buy goes through: core trades and spec buys are refused even if you press ✅ on a prompt sent earlier, and still after you `/start` again. The check is made at the last moment, right before the order goes to the exchange. An order already sent when you `/stop` can't be recalled, but its fill is still recorded. `/spec close` still works, since selling only reduces risk. If `/stop` can't save the halt to the database it says so; and if the bot restarts and can't read the halt state, it stays stopped until you send `/start`.

#### Interrupted orders

An order interrupted by a crash, a database error or an exchange that won't confirm the outcome stays in the order journal. On every boot and every `/start`, before trading, the bot settles each one:

- It looks the order up on the exchange by its id. Not there: it never went out. Filled: the fill is recorded now, in the ledger it was for (core or spec), exactly once.
- It makes sure the position has the stop-loss the bot meant it to have: one a sell had taken off is put back, one a buy hadn't placed yet is placed. A stop only counts if it is the bot's, sits under the market and no more than 1% under the intended trigger, and its remaining quantity covers the position: after an add-on buy, the old stop over the old quantity isn't enough. Its type must be as strong as asked: a stop-market satisfies a stop-limit, never the reverse (a stop-limit can trigger and not fill when the price gaps through its limit), and a stop-limit needs at least the gap under its trigger that was asked for. A stop the bot places is read back from the exchange before it counts: Binance(.US) only acknowledges a stop order, so the reply alone doesn't show it resting. A buy's stop covers what the bot holds in that position, never other coins in the account.

A fill whose stop-loss couldn't be placed (rejected, say) is recorded straight away, and its entry stays as a protection task: every start tries the stop again, and trading stays off until it's in place. A task is cleared only when the order reports its stop verified, or that none was needed. If anything goes wrong in between, the task stays. Recovery settles each coin's tasks together: it places one stop that satisfies all of them (the most quantity, the tightest trigger, the strongest type) and clears them only if every one is covered, so a later task's stop can't replace one an earlier task was cleared for. A replacement stop also keeps what the bot's existing stop on the coin gave (its quantity, a stop-market stays a stop-market), so a smaller task never shrinks a larger stop, and a coin's stop isn't touched at all while one of its orders is still unsettled. That merged stop is saved to the journal before the old one is cancelled; if saving fails, nothing is cancelled, and if the new stop is then rejected, the next start retries the full merged stop, not the smaller task.

While a coin owes a stop-loss, or has an order whose outcome isn't settled, the running bot won't buy more of it: the buy is refused before anything is sent. Sells and closes still work, and other coins trade as usual. A stop placed later (after a sell, say) clears a task only if it's checked to cover it; otherwise `/stop` then `/start` settles it. When a sell leaves part of the position, the new stop is sized to everything left: the position less what sold (or more, if the old stop covered coins beyond it), not the old stop's size less what sold. Its trigger is the released stop's and/or the position's own (a spec position's stop % under its average entry; a trim's new long stop), whichever is tighter. If neither is known, the sell raises a task to settle by hand. A spec position opened without a stop needs none. What the remainder needs is journaled with the sell, before it's sent, so a crash after a partial fill leaves recovery the same obligation. A completed sell and the same sell recovered after a crash use one rule, so they leave the same stop: a trim keeps the stronger of its new stop and the one it released. The remainder is checked against a fresh balance: a sell that submitted less than the tracked position (because less was held) still owes a stop on whatever the account holds afterwards, and nothing if it holds none. The same happens when cancelling a stop gets no answer and the stop's state can't be read: the sell isn't sent on a guess.

You get a message listing what was settled. Orders an older version of this branch left unsettled (under `pending_orders`) are moved into the journal on the first start; since that version didn't record where they belonged, they're settled by hand. An order it can't settle (the exchange is unreachable, or the order isn't final yet) keeps trading off: `/start` says why and tries again each time, and `/orders` lists what's waiting. If one can never be settled, check it on the exchange by its id, fix the records by hand if it filled, then `/orders drop ID`.

---

## 🔴 Going Live

Run in paper mode first (see [Rolling out alt coins](#rolling-out-alt-coins)). Then:

1. Create a Binance.US API key: spot trading only, no withdrawals, restricted to your server's IP
2. Set `PAPER=false` and `TESTNET=false` in `.env`, and give live its own database: `PG_DATABASE=crypto_bot_live`, then `bash deploy/setup_postgres.sh` (see [One database per account](#one-database-per-account))
3. Deposit USD to Binance.US and convert it to USDT in your spot wallet
4. Restart: `sudo systemctl restart crypto-bot crypto-bot-api`
5. Every trade now requires your Telegram ✅ approval before executing (see [Approving trades](#approving-trades-live-mode))

### Rolling out alt coins

1. **Paper first.** Let paper trading run a few weeks (on binance.com, its spot testnet works too, though it lists only some pairs). The start message and `/universe` show which universe coins can be traded. Check `/status` (per-coin positions) and `/performance` (per-coin record).
2. **Live with 3–4 coins.** Trim `config.UNIVERSE` to BTC, ETH and one or two alts for the first live weeks. Alts trade $6–8 and hold at most 15% of the portfolio each, and the bot holds at most `MAX_OPEN_POSITIONS` (4) coins at once.
3. **Review after ~30 alt trades.** When `ALT_REVIEW_TRADES` (30) alt trades have an outcome, the bot sends their per-coin record once. Widen the universe only if the alts are holding their own.

If "pay fees with BNB" is on in your Binance.US account, fees come out of your BNB balance and a BNB position slowly shrinks below what the bot has recorded. Turn it off, or leave BNB out of the universe.

---

## 🧪 Running the Tests

```bash
venv/bin/python -m unittest discover -s tests -t .
```

The tests use fakes for Binance, Telegram and Claude, so they need no keys and place no orders. GitHub Actions runs them on every pull request, once per exchange (`EXCHANGE=binanceus` and `binance`), with a PostgreSQL service. The database tests are skipped unless `TEST_DATABASE_URL` points at a PostgreSQL database they may wipe:

```bash
TEST_DATABASE_URL=postgresql://postgres:test@127.0.0.1:5432/crypto_bot_test \
  venv/bin/python -m unittest discover -s tests -t .
```

---

## 📁 Project Structure

```
crypto_bot/
├── main.py                 # Telegram bot + trading loop + circuit breakers
├── claude_analyzer.py      # 3-agent Claude pipeline with full logging
├── ml_signal.py            # ML ensemble + HMM regime + training pipeline
├── market_data.py          # Technical indicators + derivatives + F&G trend
├── executor.py             # Trade execution with risk-managed sizing
├── risk_manager.py         # Quarter-Kelly + ATR stops + RL adjustment
├── database.py             # PostgreSQL data layer
├── api_server.py           # FastAPI REST API (20+ endpoints)
├── ws_stream.py            # WebSocket real-time data + anomaly detection
├── multi_asset.py          # Per-coin snapshots + whole-portfolio valuation
├── universe.py             # Tradable allowlist, checked against the exchange at startup
├── paper_exchange.py       # Paper trading: simulated account on real prices
├── account.py              # One database, one account (exchange, mode, exchange account)
├── order_journal.py        # Orders journaled in the database until their fill is booked
├── coin_selection.py       # Per-cycle coin ranking + position limit
├── risk_settings.py        # /risk limits inside hard ceilings
├── spec_sleeve.py          # Speculative sleeve: budget, opens, exits
├── spec_suggest.py         # Daily spec-trade suggestions + their track record
├── trade_pnl.py            # Net per-trade decision P&L (analytics, Kelly)
├── analytics.py            # Performance metrics (Sharpe, Sortino, etc.)
├── coin_screener.py        # Top 50 coin momentum screening
├── report_generator.py     # AI market report generation
├── thesis_generator.py     # Investment thesis generator
├── grid_dca.py             # Grid/DCA sideways strategy
├── rl_position.py          # Q-learning position management
├── onchain_macro.py        # MVRV-Z score + exchange flow
├── options_data.py         # Deribit options + composite flow signal
├── cross_asset.py          # DXY, S&P500, Gold, VIX correlations
├── whale_monitor.py        # On-chain + exchange whale detection
├── social_sentiment.py     # Reddit RSS sentiment
├── news_fetcher.py         # Crypto + macro news headlines
├── onchain_data.py         # Blockchain.info + mempool.space
├── self_correction.py      # Trade outcome evaluation + lesson generation
├── weekly_review.py        # Claude Opus weekly deep review
├── coin_researcher.py      # New coin research + scoring
├── backtester.py           # Historical backtesting framework
├── config.py               # All configuration + thresholds
├── postgres_schema.sql     # Database schema (14 tables, applied on startup)
├── migrate_mysql_to_postgres.py  # One-off copy from the old MySQL database
├── requirements.txt        # Python dependencies
├── tests/                  # Unit tests (python -m unittest)
├── deploy/
│   ├── install.sh          # Full deployment script
│   ├── health_check.sh     # System health checker
│   └── update.sh           # Update + restart script
└── .env.example            # Environment template
```

---

## 🤝 Contributing — Collaborators Wanted

**This project is actively looking for collaborators.** Whether you're a trader, a quant, an ML engineer, or a frontend developer, there's meaningful work here — and you'll be building on a real, running system rather than a toy.

### Where help is most valuable

| Area | Examples of good contributions |
|------|-------------------------------|
| 🧠 **Strategy & research** | New signals, better entry/exit logic, ideas to capture trend (the current strategy is defensive — see [Project Status](#-project-status)) |
| 📈 **ML modelling** | Feature engineering, model calibration, honest walk-forward evaluation, reducing overfitting |
| 🛡️ **Risk & execution** | Smarter position sizing, OCO/bracket orders, slippage modelling, live-trading safety |
| 💻 **Dashboard (Next.js)** | New visualizations, UX, mobile polish, accessibility |
| 🧪 **Testing & tooling** | Backtest rigor, unit tests, CI, reproducible experiments |
| 📖 **Docs** | Setup guides, tutorials, architecture write-ups, translations |

### How to get involved

1. ⭐ **Star the repo** and open an [issue](https://github.com/dineshstack/crypto_bot/issues) describing what you'd like to work on (or a bug/idea).
2. 💬 Have a bigger idea or want to pair up? Reach out via [dineshstack.com](https://dineshstack.com) or start a [Discussion](https://github.com/dineshstack/crypto_bot/discussions).
3. 🍴 Fork, branch, and open a Pull Request. See **[CONTRIBUTING.md](CONTRIBUTING.md)** for dev setup, coding style, and the PR checklist.

**New here?** Look for issues labelled `good first issue`. All skill levels welcome — thoughtful questions and doc fixes count too.

Please keep contributions respectful and constructive; by participating you agree to uphold a friendly, harassment-free environment.

---

## 📚 Write-ups

The reasoning behind this codebase is documented in longer form. Start here if you want the *why* rather than the *what*:

| Article | What it covers |
|---|---|
| **[How I Built an AI Crypto Trading Bot with Claude AI](https://dineshstack.com/en/ai-crypto-trading-bot-claude)** | The multi-agent LLM pipeline, the ML ensemble, and how the layers reconcile into a single decision |
| **[How to Deploy an AI Crypto Trading Bot on Your VPS](https://dineshstack.com/en/deploy-ai-crypto-trading-bot-vps)** | Step-by-step deployment: prerequisites, the exact API keys required, and training the ML model on your own box |
| **[How to Contribute to an Open-Source AI Trading Bot](https://dineshstack.com/en/contribute-open-source-ai-trading-bot)** | Where help is most needed — strategy, ML, dashboard, DevOps — and how to get the project running locally |
| **[How to Use Claude AI to Manage a Production Server Safely](https://dineshstack.com/en/how-to-use-claude-ai-to-manage-a-production-server-safely)** | Guardrails and human-in-the-loop sudo. Worth reading before you leave any AI-driven process running unattended |

More on Laravel, Next.js, AI engineering and DevOps at **[dineshstack.com](https://dineshstack.com)**.

---

## ⚠️ Disclaimer

This software is for **educational and research purposes only**. Cryptocurrency trading involves substantial risk of loss. Past performance does not guarantee future results. The authors are not financial advisors. Always do your own research and never trade with money you cannot afford to lose.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

**Keywords:** open source AI crypto trading bot, Claude AI trading bot, LLM trading agent, multi-agent AI trading system, cryptocurrency automated trading, Bitcoin trading bot Python, Ethereum trading bot, Binance.US trading bot, Binance trading bot, algorithmic trading bot open source, machine learning crypto prediction, XGBoost LightGBM cryptocurrency, stacking ensemble trading, sentiment analysis crypto, on-chain analytics, options flow trading, whale monitoring, Kelly criterion position sizing, ATR stop-loss, reinforcement learning trading, market regime detection HMM, backtesting framework Python, Next.js trading dashboard, real-time WebSocket crypto, FastAPI Laravel trading API, Anthropic Claude Fable Opus Haiku, quantitative trading crypto, fear and greed index, MVRV-Z score, funding rate trading, crypto trading bot tutorial, build your own trading bot
