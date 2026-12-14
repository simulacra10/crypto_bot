"""
Fear sleeve — contrarian accumulation of BTC while the market is in extreme fear.

    /fear                           status: F&G, budget, what's held, P&L
    /fear sell                      sell everything the sleeve holds (asks ✅ first)
    /risk fear_budget $60 | 30%     turn it on (/risk reset fear_budget: off)
    /risk fear_daily $5             how much it buys a day

The rule (code, no Claude): at each analysis, if the Crypto Fear & Greed
index is under FEAR_BUY_BELOW and the sleeve hasn't bought today (UTC), buy
fear_daily of FEAR_SYMBOL — or what's left of the budget (or of your
USDT) if that's less, as long as it's above the exchange minimum. Paper
trading buys without asking; live trading asks ✅ for each buy.

No stop-loss and no take-profit, by design: the edge measured since 2018 is
in holding through what comes after the fear (a stop sells at the bottom;
every take-profit tried gave most of the gain back). The budget is the
sleeve's limit: it never has more than that at cost. It sells only when you
say so.

Accounting, as for the spec sleeve (spec_sleeve.core_view): the sleeve's
coins and P&L are taken out of the portfolio the core strategy and its
circuit breakers see, so the bot's stops, take-profit, trims and allocation
caps never touch them, and a fall in them can't halt the main strategy.

State in bot_state["fear_sleeve"]:
    {"positions": {"BTC/USDT": {"qty", "cost", "buys", "opened_at"}},
     "realised_pnl": float, "last_buy_day": "YYYY-MM-DD",
     "last_note_day": "YYYY-MM-DD"}
"""
from __future__ import annotations

import json
import logging
import math
import time

import config

logger = logging.getLogger(__name__)

STATE_KEY = "fear_sleeve"
USDT_MARGIN = 0.50          # left in USDT when a buy is cut to what's free


# ── Ledger ──────────────────────────────────────────────────────────────────

def load() -> dict:
    import database as db
    raw = db.get_state(STATE_KEY)
    state = json.loads(raw) if raw else {}
    state.setdefault("positions", {})
    state.setdefault("realised_pnl", 0.0)
    return state


def save(state: dict) -> None:
    import database as db
    db.set_state(STATE_KEY, json.dumps(state))


def position(state: dict) -> dict | None:
    return state["positions"].get(config.FEAR_SYMBOL)


def record_buy(qty: float, cost: float, day: str | None = None) -> None:
    """Book a buy. day: the UTC day the rule bought for (one buy a day)."""
    state = load()
    pos = state["positions"].get(config.FEAR_SYMBOL)
    if pos:
        pos["qty"] += qty
        pos["cost"] += cost
        pos["buys"] = pos.get("buys", 0) + 1
    else:
        state["positions"][config.FEAR_SYMBOL] = {"qty": qty, "cost": cost, "buys": 1,
                                                  "opened_at": int(time.time())}
    if day:
        state["last_buy_day"] = day
    save(state)


def record_sell(qty_sold: float, proceeds: float) -> float:
    """Book a sell: all of it closes the position, part closes that share
    of the cost. Returns the realised P&L of what was sold."""
    state = load()
    pos = state["positions"].get(config.FEAR_SYMBOL)
    if not pos or qty_sold <= 0:
        return 0.0
    if qty_sold >= pos["qty"] * (1 - 1e-6):
        state["positions"].pop(config.FEAR_SYMBOL)
        cost_sold = pos["cost"]
    else:
        cost_sold = pos["cost"] * qty_sold / pos["qty"]
        pos["qty"] -= qty_sold
        pos["cost"] -= cost_sold
    pnl = proceeds - cost_sold
    state["realised_pnl"] = state.get("realised_pnl", 0.0) + pnl
    save(state)
    return pnl


def mark_day(key: str, day: str) -> None:
    """key "last_buy_day": today's buy was tried (don't try again);
    "last_note_day": you were told today why it can't buy."""
    state = load()
    state[key] = day
    save(state)


def held_qty(state: dict, base: str) -> float:
    """Coins of `base` the sleeve holds (0 for any other coin)."""
    pos = position(state)
    if not pos or config.FEAR_SYMBOL.split("/")[0] != base:
        return 0.0
    return float(pos["qty"])


# ── The rule ────────────────────────────────────────────────────────────────

def open_cost(state: dict) -> float:
    pos = position(state)
    return float(pos["cost"]) if pos else 0.0


def room(budget: float, state: dict) -> float:
    """What the budget still allows: budget − cost of what's held."""
    return max(0.0, budget - open_cost(state))


def plan_buy(state: dict, budget: float, daily: float, fear_greed: int | None,
             today: str, usdt_free: float, min_usd: float) -> tuple[float, str, bool]:
    """
    Today's buy (pure). Returns (usd, why not, tell you): usd > 0 is the
    buy; otherwise `why not` says why, and `tell you` marks the reasons worth
    a message (once a day) — not the routine ones (off, no fear, done today).
    """
    if budget <= 0:
        return 0.0, "the fear sleeve is off (no budget)", False
    if fear_greed is None:
        return 0.0, "Fear & Greed unavailable", False
    if fear_greed >= config.FEAR_BUY_BELOW:
        return 0.0, f"Fear & Greed {fear_greed} — buys under {config.FEAR_BUY_BELOW}", False
    if state.get("last_buy_day") == today:
        return 0.0, "already bought today", False
    left = room(budget, state)
    usd = min(daily, left)
    if usd < min_usd:
        return 0.0, (f"budget used: ${open_cost(state):,.2f} of ${budget:,.2f} is held "
                     f"(raise it: /risk fear_budget)"), True
    spendable = usdt_free - USDT_MARGIN
    if spendable < usd:
        if spendable < min_usd:
            return 0.0, f"not enough USDT (${usdt_free:,.2f} free)", True
        usd = spendable
    return math.floor(usd * 100) / 100, "", False


# ── Display ─────────────────────────────────────────────────────────────────

def describe(state: dict, budget: float, budget_label: str, daily: float,
             fear_greed: int | None, fg_label: str, price: float | None) -> str:
    base = config.FEAR_SYMBOL.split("/")[0]
    fg = f"{fear_greed} ({fg_label})" if fear_greed is not None else "unavailable"
    buying = (fear_greed is not None and fear_greed < config.FEAR_BUY_BELOW and budget > 0)
    lines = [f"😨 Fear sleeve — budget {budget_label}"
             + (f" (${budget:,.2f} now)" if budget and "%" in budget_label else ""),
             f"Fear & Greed today: {fg}  ·  buys under {config.FEAR_BUY_BELOW}",
             f"Rule: ${daily:,.2f} of {base} once a day while it's under "
             f"{config.FEAR_BUY_BELOW}, up to the budget. No stop, no take-profit.",
             ""]
    pos = position(state)
    if pos and pos["qty"] > 0:
        avg = pos["cost"] / pos["qty"]
        lines.append(f"Held: {pos['qty']:.8g} {base} from {pos.get('buys', 0)} buy(s), "
                     f"cost ${pos['cost']:,.2f}, average ${avg:,.2f}")
        if price:
            value = pos["qty"] * price
            pnl = value - pos["cost"]
            lines.append(f"Value ${value:,.2f} @ ${price:,.2f}: "
                         f"{'+' if pnl >= 0 else '−'}${abs(pnl):,.2f} "
                         f"({value / pos['cost'] - 1:+.1%})")
    else:
        lines.append("Held: nothing yet")
    if budget > 0:
        lines.append(f"Room left: ${room(budget, state):,.2f} of ${budget:,.2f}")
    if state.get("realised_pnl"):
        r = state["realised_pnl"]
        lines.append(f"Realised: {'+' if r >= 0 else '−'}${abs(r):,.2f}")
    if state.get("last_buy_day"):
        lines.append(f"Last buy: {state['last_buy_day']} (UTC)")
    lines += ["", ("Buying: yes, at the next analysis if it hasn't today" if buying
                   else "Buying: no" + ("" if budget > 0 else " — off: /risk fear_budget $60")),
              "Sell it all: /fear sell"]
    return "\n".join(lines)
