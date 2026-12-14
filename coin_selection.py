"""
Which coins each cycle analyses — allowlist Phase 3.

Every cycle ranks the tradable universe (universe.py) by momentum, read from
Binance daily candles, then analyses:

  - the anchors: config.SYMBOLS (BTC drives the market context, the ML model
    and the grid, so it always runs);
  - every open core position, so a coin the bot holds can always be sold;
  - the top CYCLE_TOP_N coins by rank.

Coins run strongest first, so the best-ranked coin gets the cash first.
A coin with an open spec position is skipped: the sleeve manages it.

When MAX_OPEN_POSITIONS coins are already held, the top-N adds no NEW coins
(a buy would be refused anyway; analysing them only costs Claude calls), and
the cycle's allocation gate refuses a buy that would open one more.

An "open position" is a coin the bot bought (a tracked cost basis in
bot_state) that is still in the core portfolio. Coins you deposit yourself,
and testnet faucet balances, don't count and aren't analysed unless they're
anchors.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import config

logger = logging.getLogger(__name__)

MIN_CANDLES = 8   # a week of daily closes plus today


@dataclass
class Rank:
    symbol: str
    score: int
    change_7d: float      # %
    change_30d: float     # % (over the candles available, up to 30 days)
    above_sma20: bool


@dataclass
class Selection:
    symbols: list[str] = field(default_factory=list)     # in the order they run
    why: dict[str, str] = field(default_factory=dict)    # symbol → "anchor" / "held" / "top 3"
    ranking: list[Rank] = field(default_factory=list)    # every ranked coin, best first
    open_positions: list[str] = field(default_factory=list)
    full: bool = False                                   # at MAX_OPEN_POSITIONS


# ── Ranking ──────────────────────────────────────────────────────────────────

def score(closes: list[float]) -> Rank | None:
    """
    Momentum score 0-100 from daily closes (oldest first, today last), on
    the same scale as coin_screener's: 50 is neutral.
      7-day change  ±20 points (2 per %)
      30-day change ±15 points (0.5 per %)
      above / below the 20-day average  ±5
    """
    closes = [float(c) for c in closes if c]
    if len(closes) < MIN_CANDLES:
        return None
    last = closes[-1]
    ch7 = (last / closes[-8] - 1) * 100
    ch30 = (last / closes[max(0, len(closes) - 31)] - 1) * 100
    window = closes[-20:]
    above = last > sum(window) / len(window)
    s = 50 + max(-20.0, min(20.0, ch7 * 2)) + max(-15.0, min(15.0, ch30 * 0.5))
    s += 5 if above else -5
    return Rank("", max(0, min(100, int(round(s)))), round(ch7, 2), round(ch30, 2), above)


def rank(exchange, symbols: list[str]) -> list[Rank]:
    """Score each symbol from its daily candles; best first. A coin whose
    candles can't be read is left out (logged), not guessed."""
    out = []
    for sym in symbols:
        try:
            candles = exchange.fetch_ohlcv(sym, "1d", limit=31)
            r = score([c[4] for c in candles])
        except Exception as exc:
            logger.warning("Ranking: no daily candles for %s (%s)", sym, exc)
            continue
        if r is None:
            logger.info("Ranking: %s has under %d days of candles — unranked", sym, MIN_CANDLES)
            continue
        r.symbol = sym
        out.append(r)
    out.sort(key=lambda r: (-r.score, -r.change_30d))
    return out


# ── Positions ────────────────────────────────────────────────────────────────

def open_positions(core_port: dict, tracked: list[str]) -> list[str]:
    """Tracked positions still held in the core portfolio (≥ POSITION_DUST_USD,
    or any amount of a coin with no price). A position an exchange stop has
    closed keeps its tracked cost basis until the take-profit check resets
    it, so the balance — not the tracking — decides what's open."""
    out = []
    for sym in tracked:
        h = core_port.get("holdings", {}).get(sym.split("/")[0]) or {}
        if h.get("amount", 0) <= 0:
            continue
        if h.get("usd_value", 0) >= config.POSITION_DUST_USD or not h.get("priced", True):
            out.append(sym)
    return out


def blocks_new_position(symbol: str, positions: list[str]) -> str | None:
    """Why a buy of `symbol` would exceed MAX_OPEN_POSITIONS, or None."""
    if symbol in positions or len(positions) < config.MAX_OPEN_POSITIONS:
        return None
    held = ", ".join(s.split("/")[0] for s in positions)
    return (f"already holding {len(positions)} coins (max {config.MAX_OPEN_POSITIONS}: "
            f"{held})")


# ── Selection ────────────────────────────────────────────────────────────────

def select(ranking: list[Rank], tradable: list[str], anchors: list[str],
           positions: list[str], spec: set[str], top_n: int | None = None) -> Selection:
    """The coins one cycle analyses, strongest first (pure: no I/O)."""
    top_n = config.CYCLE_TOP_N if top_n is None else top_n
    allowed = [s for s in tradable if s not in spec]
    ranked = [r.symbol for r in ranking if r.symbol in allowed]
    full = len(positions) >= config.MAX_OPEN_POSITIONS

    why: dict[str, str] = {}
    for s in anchors:
        if s in allowed:
            why[s] = "anchor"
    for s in positions:
        if s in allowed:
            why.setdefault(s, "held")
    for s in ranked[:top_n]:
        if full and s not in why:
            continue          # no room for a new coin
        why.setdefault(s, f"top {top_n}")

    order = ranked + [s for s in allowed if s not in ranked]   # unranked last
    return Selection(symbols=[s for s in order if s in why], why=why,
                     ranking=[r for r in ranking if r.symbol in allowed],
                     open_positions=list(positions), full=full)


def describe(sel: Selection | None) -> str:
    if sel is None or not sel.symbols:
        return "Analysed each cycle: not chosen yet (first cycle hasn't run)"
    lines = ["Analysed last cycle (strongest first):"]
    scores = {r.symbol: r for r in sel.ranking}
    for s in sel.symbols:
        r = scores.get(s)
        detail = (f"score {r.score}, 7d {r.change_7d:+.1f}%, 30d {r.change_30d:+.1f}%"
                  if r else "unranked")
        lines.append(f"  {s.split('/')[0]}: {sel.why[s]} — {detail}")
    n = len(sel.open_positions)
    lines.append(f"Open positions: {n}/{config.MAX_OPEN_POSITIONS}"
                 + (" — full, no new coins" if sel.full else ""))
    others = [r for r in sel.ranking if r.symbol not in sel.why]
    if others:
        lines.append("Not analysed: " + ", ".join(
            f"{r.symbol.split('/')[0]} ({r.score})" for r in others))
    return "\n".join(lines)
