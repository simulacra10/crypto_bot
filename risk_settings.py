"""
Human-set risk limits, changeable from Telegram with /risk.

Every setting has a default (config.py), a floor and a ceiling. Telegram can
move it anywhere inside that range; the ceilings live in config.RISK_CEILINGS
so raising one is a deliberate code change, not a chat message (protects
against typos and anyone else who reaches the chat). The circuit breakers can
only be TIGHTENED from chat: their ceiling is the configured value.

Values are clamped on every read, so an override that falls outside a range
later (e.g. a coin's max trade above a newly lowered global max) is cut back
automatically. Overrides persist in bot_state ("risk_settings") and survive
restarts; load() runs at startup.

Units: "usd" settings take dollars; "pct" settings take percent ("25" or
"25%") and are stored as fractions (0.25).
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from typing import Callable

import config

logger = logging.getLogger(__name__)

STATE_KEY = "risk_settings"


@dataclass(frozen=True)
class Setting:
    name: str
    unit: str                       # "usd" | "pct"
    default: Callable[[], float]
    lo: Callable[[], float]
    hi: Callable[[], float]
    help: str
    above_hi: str = "ceiling set in config.RISK_CEILINGS"   # why the cap exists


def _c(name: str) -> Callable[[], float]:
    return lambda: getattr(config, name)


def _ceil(name: str) -> Callable[[], float]:
    return lambda: config.RISK_CEILINGS[name]


GLOBAL: dict[str, Setting] = {s.name: s for s in (
    Setting("max_trade", "usd", _c("MAX_TRADE_USD"), _c("MIN_TRADE_USD"),
            _ceil("max_trade_usd"), "largest single trade, any coin (ML-gate trades: max_gate_trade)"),
    Setting("max_gate_trade", "usd", _c("MAX_GATE_TRADE_USD"), _c("MIN_TRADE_USD"),
            _ceil("max_gate_trade_usd"), "largest ML-signal (3×) trade"),
    Setting("max_crypto", "pct", _c("MAX_TOTAL_CRYPTO_PCT"), lambda: 0.0,
            _ceil("max_crypto_pct"), "total crypto share of the portfolio"),
    # Circuit breakers — tighten-only from chat (ceiling = configured value)
    Setting("daily_loss_halt", "pct", _c("DAILY_LOSS_HALT_PCT"), lambda: 0.005,
            _c("DAILY_LOSS_HALT_PCT"), "halt for the day at this intraday loss",
            above_hi="circuit breakers can only be tightened from chat"),
    Setting("weekly_loss_halt", "pct", _c("WEEKLY_LOSS_HALT_PCT"), lambda: 0.01,
            _c("WEEKLY_LOSS_HALT_PCT"), "halt at this loss since the week's start",
            above_hi="circuit breakers can only be tightened from chat"),
    Setting("drawdown_halt", "pct", _c("DRAWDOWN_HALT_PCT"), lambda: 0.02,
            _c("DRAWDOWN_HALT_PCT"), "halt at this drawdown from the session peak",
            above_hi="circuit breakers can only be tightened from chat"),
    Setting("fear_daily", "usd", _c("FEAR_DAILY_USD"), lambda: 1.0,
            _ceil("fear_daily_usd"), "fear sleeve: BTC bought per day in extreme fear (/fear)"),
)}

# Per coin: "/risk ETH max_trade 8". Defaults come from the coin's config.
COIN: dict[str, Setting] = {s.name: s for s in (
    Setting("max_trade", "usd", lambda: 0.0, _c("MIN_TRADE_USD"),
            lambda: get("max_trade"), "largest trade in this coin",
            above_hi="a coin can't exceed the global max_trade — raise that first"),
    Setting("max_alloc", "pct", lambda: 0.0, lambda: 0.0,
            _ceil("coin_max_alloc_pct"), "this coin's share of the portfolio"),
)}

_lock = threading.Lock()
_overrides: dict[str, float] = {}     # "max_trade" / "ETH.max_trade" → value


def _clamp(s: Setting, v: float) -> float:
    return max(s.lo(), min(s.hi(), v))


def get(name: str) -> float:
    """Effective value of a global setting (override if set, else default)."""
    s = GLOBAL[name]
    with _lock:
        v = _overrides.get(name)
    return _clamp(s, s.default() if v is None else v)


def coin_value(base: str, name: str, configured: float) -> float:
    """A coin's effective limit: its /risk override if set, else `configured`."""
    s = COIN[name]
    with _lock:
        v = _overrides.get(f"{base.upper()}.{name}")
    return _clamp(s, configured if v is None else v)


# ── Sleeve budgets: "$20" (fixed) or "10%" (of the core portfolio) ─────────
# spec: the speculative sleeve (/spec); fear: the fear sleeve (/fear).

SLEEVES = ("spec", "fear")
SPEC_KEYS = ("spec_budget_usd", "spec_budget_pct")
BUDGET_KEYS = tuple(f"{s}_budget_{u}" for s in SLEEVES for u in ("usd", "pct"))


def sleeve_budget(sleeve: str, core_value: float) -> float:
    """
    Effective budget of a sleeve in dollars. A percent budget is measured
    against the core portfolio (so it shrinks after core losses and grows
    after gains); a dollar budget is fixed. Either way it never exceeds
    RISK_CEILINGS[f"{sleeve}_budget_pct"] of the core portfolio. 0 = off.
    """
    with _lock:
        usd = _overrides.get(f"{sleeve}_budget_usd")
        pct = _overrides.get(f"{sleeve}_budget_pct")
    ceiling = config.RISK_CEILINGS[f"{sleeve}_budget_pct"] * max(core_value, 0.0)
    if pct is not None:
        budget = pct * max(core_value, 0.0)
    else:
        budget = usd or 0.0
    return max(0.0, min(budget, ceiling))


def sleeve_budget_label(sleeve: str) -> str:
    with _lock:
        usd = _overrides.get(f"{sleeve}_budget_usd")
        pct = _overrides.get(f"{sleeve}_budget_pct")
    if pct is not None:
        return f"{pct * 100:g}% of portfolio"
    return f"${usd:,.2f}" if usd else "off"


def spec_budget(core_value: float) -> float:
    return sleeve_budget("spec", core_value)


def spec_budget_label() -> str:
    return sleeve_budget_label("spec")


def fear_budget(core_value: float) -> float:
    return sleeve_budget("fear", core_value)


def fear_budget_label() -> str:
    return sleeve_budget_label("fear")


def _sleeve_of(args: list[str]) -> str | None:
    """'spec' for ['spec_budget'], 'fear' for ['fear_budget'], else None."""
    if len(args) == 1 and args[0].endswith("_budget") and args[0][:-7] in SLEEVES:
        return args[0][:-7]
    return None


def _set_sleeve_budget(sleeve: str, raw: str) -> tuple[str, str, str]:
    name = f"{sleeve}_budget"
    text = raw.strip().replace(",", "")
    old = sleeve_budget_label(sleeve)
    try:
        if text.endswith("%"):
            v = float(text[:-1]) / 100.0
            cap = config.RISK_CEILINGS[f"{sleeve}_budget_pct"]
            if not 0 <= v <= cap + 1e-9:
                raise ValueError(f"{name} must be between 0% and {cap * 100:g}% "
                                 f"(ceiling set in config.RISK_CEILINGS)")
            new = {f"{sleeve}_budget_pct": v}
        elif text.startswith("$") or text.endswith("$"):
            v = float(text.strip("$"))
            if v < 0:
                raise ValueError(f"{name} can't be negative")
            new = {f"{sleeve}_budget_usd": v}
        else:
            raise ValueError("say $20 (fixed dollars) or 10% (of the portfolio)")
    except ValueError as exc:
        if "could not convert" in str(exc):
            raise ValueError(f"'{raw}' isn't a number")
        raise
    with _lock:
        for u in ("usd", "pct"):
            _overrides.pop(f"{sleeve}_budget_{u}", None)
        _overrides.update(new)
    _save()
    return name, old, sleeve_budget_label(sleeve)


def _set_spec_budget(raw: str) -> tuple[str, str, str]:
    return _set_sleeve_budget("spec", raw)


# ── Persistence ────────────────────────────────────────────────────────────

def load() -> None:
    """Read overrides from bot_state (call once at startup)."""
    import database as db
    try:
        raw = db.get_state(STATE_KEY)
        data = json.loads(raw) if raw else {}
    except Exception as exc:
        logger.warning("Could not load risk settings — using defaults: %s", exc)
        data = {}
    with _lock:
        _overrides.clear()
        _overrides.update({k: float(v) for k, v in data.items() if _known(k)})
    if _overrides:
        logger.info("Risk settings loaded: %s", _overrides)


def _save() -> None:
    import database as db
    with _lock:
        data = dict(_overrides)
    db.set_state(STATE_KEY, json.dumps(data))


def _known(key: str) -> bool:
    if key in BUDGET_KEYS:
        return True
    if "." in key:
        return key.split(".", 1)[1] in COIN
    return key in GLOBAL


# ── Changing settings ──────────────────────────────────────────────────────

def _parse(s: Setting, raw: str) -> float:
    text = raw.strip().replace("$", "").replace(",", "")
    is_pct = text.endswith("%")
    try:
        v = float(text.rstrip("%"))
    except ValueError:
        raise ValueError(f"'{raw}' isn't a number")
    if s.unit == "pct":
        return v / 100.0            # always percent: "25" and "25%" both mean 25%
    if is_pct:
        raise ValueError(f"{s.name} is in dollars, not percent")
    return v


def fmt(s: Setting, v: float) -> str:
    return f"{v * 100:g}%" if s.unit == "pct" else f"${v:,.2f}"


def _resolve(args: list[str]) -> tuple[str, Setting, str]:
    """('max_trade', ...) or ('ETH', 'max_trade', ...) → (key, setting, label)."""
    if len(args) == 1 and args[0] in GLOBAL:
        return args[0], GLOBAL[args[0]], args[0]
    if len(args) == 2 and args[1] in COIN:
        base = args[0].upper().split("/")[0]
        return f"{base}.{args[1]}", COIN[args[1]], f"{base} {args[1]}"
    raise ValueError("unknown setting — send /risk to see the list")


def _coin_configured(base: str, name: str) -> float:
    lim = {**config.DEFAULT_ASSET_LIMITS, **config.ASSET_CONFIG.get(f"{base}/USDT", {})}
    return lim["max_trade_usd" if name == "max_trade" else "max_alloc_pct"]


def current(key: str) -> float:
    if "." in key:
        base, name = key.split(".", 1)
        return coin_value(base, name, _coin_configured(base, name))
    return get(key)


def set_value(args: list[str], raw: str) -> tuple[str, str, str]:
    """
    Validate and store an override. Out-of-range values are REFUSED (not
    silently clamped) so you always know what took effect.
    Returns (label, old, new) formatted for display.
    """
    sleeve = _sleeve_of(args)
    if sleeve:
        return _set_sleeve_budget(sleeve, raw)
    key, s, label = _resolve(args)
    v = _parse(s, raw)
    lo, hi = s.lo(), s.hi()
    if not (lo - 1e-9 <= v <= hi + 1e-9):
        raise ValueError(f"{label} must be between {fmt(s, lo)} and {fmt(s, hi)}"
                         + (f" ({s.above_hi})" if v > hi else ""))
    old = current(key)
    with _lock:
        _overrides[key] = v
    _save()
    return label, fmt(s, old), fmt(s, current(key))


def reset(args: list[str] | None = None) -> str:
    """Drop one override (or all) back to the configured default."""
    with _lock:
        if not args:
            _overrides.clear()
            label = "all settings"
        elif _sleeve_of(args):
            sleeve = _sleeve_of(args)
            for u in ("usd", "pct"):
                _overrides.pop(f"{sleeve}_budget_{u}", None)
            label = f"{sleeve}_budget"
        else:
            key, _, label = _resolve(args)
            _overrides.pop(key, None)
    _save()
    return label


# ── Display ────────────────────────────────────────────────────────────────

def coins_with_overrides() -> list[str]:
    with _lock:
        return sorted({k.split(".", 1)[0] for k in _overrides if "." in k})


def describe(coins: list[str]) -> str:
    """Plain-text table of every setting: value, default, allowed range."""
    def line(label, s, value, default):
        mark = " *" if abs(value - default) > 1e-9 else ""
        return (f"{label:<18} {fmt(s, value):>9}{mark}   "
                f"range {fmt(s, s.lo())}–{fmt(s, s.hi())}  · {s.help}")

    out = ["Risk settings (* = changed from default)", ""]
    for s in GLOBAL.values():
        out.append(line(s.name, s, get(s.name), _clamp(s, s.default())))
    for base in coins:
        out.append("")
        for s in COIN.values():
            configured = _clamp(s, _coin_configured(base, s.name))
            out.append(line(f"{base} {s.name}", s, current(f"{base}.{s.name}"), configured))
    out.append("")
    for sleeve, what in (("spec", "speculative sleeve (/spec)"),
                         ("fear", "fear sleeve: buys BTC in extreme fear (/fear)")):
        cap = config.RISK_CEILINGS[f"{sleeve}_budget_pct"]
        out.append(f"{sleeve + '_budget':<18} {sleeve_budget_label(sleeve):>9}   "
                   f"$ or %, at most {cap * 100:g}% of the portfolio  · {what}")
    out += ["", "Change:  /risk max_trade 12   ·   /risk ETH max_alloc 20",
            "         /risk spec_budget $20   ·   /risk fear_budget 30%",
            "Reset:   /risk reset max_trade   ·   /risk reset"]
    return "\n".join(out)
