"""
The tradable universe: which coins the core strategy may trade on its own.

config.UNIVERSE is the allowlist you edit. At startup validate() checks every
coin against the exchange and keeps only those that can actually be traded:

  - a USDT spot pair that is listed and trading;
  - not a stablecoin / fiat / wrapped / leveraged token;
  - the exchange's minimum order fits inside the coin's max trade size
    (else every order would be refused or forced over your limit);
  - enough 24h volume (UNIVERSE_MIN_QUOTE_VOLUME_USD; skipped on testnet,
    whose volumes are synthetic).

A coin that fails is dropped with a reason — it isn't silently traded badly.

Core vs spec: is_core() is the configured list (validated or not), so a
universe coin can never enter the spec sleeve, even on a day Binance's API
made it fail validation. The two can't share a coin: a core sell cancels the
symbol's open orders, which would remove a spec stop.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import config

logger = logging.getLogger(__name__)


@dataclass
class Validation:
    tradable: list[str] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)   # symbol → reason
    validated: bool = False


_state = Validation()


def configured() -> list[str]:
    """UNIVERSE plus SYMBOLS (a SYMBOLS coin missing from UNIVERSE is still core)."""
    return list(dict.fromkeys(config.UNIVERSE + config.SYMBOLS))


def is_core(symbol: str) -> bool:
    return symbol in configured()


def tradable() -> list[str]:
    """Validated coins; before validation has run, the configured list."""
    return list(_state.tradable) if _state.validated else configured()


def dropped() -> dict[str, str]:
    return dict(_state.dropped)


def check(exchange, symbol: str, quote_volume: float | None) -> str | None:
    """Why `symbol` can't be in the universe, or None if it can."""
    import spec_sleeve   # its exclusion rules (stablecoins, wrapped, leveraged)

    base, _, quote = symbol.partition("/")
    if quote != "USDT":
        return "only USDT pairs are supported"
    if base in config.SPEC_EXCLUDED_BASES or spec_sleeve._LEVERAGED.match(base):
        return "stablecoin / fiat / wrapped / leveraged token"
    market = exchange.markets.get(symbol)
    if not market:
        return ("not listed on the testnet (it only lists some pairs)" if config.MODE == "testnet"
                else f"not listed on {config.EXCHANGE_NAME}")
    if not market.get("spot", True) or market.get("active") is False:
        return "listed but not trading"
    limits = market.get("limits") or {}
    min_cost = float((limits.get("cost") or {}).get("min") or 0)
    lim = config.asset_limits(symbol)
    if min_cost > lim["max_trade_usd"]:
        return (f"exchange minimum order ${min_cost:g} is above its max trade "
                f"${lim['max_trade_usd']:g}")
    if config.MODE != "testnet":       # paper uses the real volumes
        qv = float(quote_volume or 0)
        if qv < config.UNIVERSE_MIN_QUOTE_VOLUME_USD:
            return (f"24h volume {_usd(qv)} below "
                    f"{_usd(config.UNIVERSE_MIN_QUOTE_VOLUME_USD)}")
    return None


def _usd(x: float) -> str:
    """$20M, $0.5M, $1.2k — volumes on Binance.US run far below binance.com's."""
    if x >= 1e6:
        return f"${x / 1e6:,.1f}M".replace(".0M", "M")
    return f"${x / 1e3:,.1f}k".replace(".0k", "k") if x >= 1e3 else f"${x:,.0f}"


def validate(exchange) -> Validation:
    """Check every configured coin; remember and return the result."""
    global _state
    exchange.load_markets()
    symbols = configured()
    volumes: dict[str, float] = {}
    if config.MODE != "testnet":
        # only listed pairs: one unlisted coin (TON on Binance.US) fails the
        # whole batch, which used to skip the volume check for every coin
        listed = [s for s in symbols if s in exchange.markets]
        try:
            tickers = exchange.fetch_tickers(listed) if listed else {}
            volumes = {s: float(t.get("quoteVolume") or 0) for s, t in tickers.items()}
        except Exception as exc:
            # don't drop the whole universe because one batched call failed
            logger.warning("Universe volume check unavailable (%s) — skipping it", exc)
            volumes = {s: float("inf") for s in symbols}
    result = Validation(validated=True)
    for sym in symbols:
        try:
            reason = check(exchange, sym, volumes.get(sym))
        except Exception as exc:
            reason = f"check failed: {exc}"
        if reason:
            result.dropped[sym] = reason
        else:
            result.tradable.append(sym)
    _state = result
    logger.info("Universe: %d tradable (%s); dropped %s", len(result.tradable),
                ", ".join(s.split("/")[0] for s in result.tradable), result.dropped or "none")
    return result


def describe(v: Validation | None = None) -> str:
    v = v or _state
    lines = [f"🌐 Universe: {len(v.tradable)} of {len(configured())} coins tradable",
             "  " + (", ".join(s.split("/")[0] for s in v.tradable) or "none")]
    if v.dropped:
        lines.append("Dropped:")
        lines += [f"  {s.split('/')[0]}: {r}" for s, r in v.dropped.items()]
    return "\n".join(lines)


def ws_symbol(symbol: str) -> str:
    """BTC/USDT → btcusdt (Binance stream name)."""
    return config.ASSET_CONFIG.get(symbol, {}).get("ws_symbol") or symbol.replace("/", "").lower()
