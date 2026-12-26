"""Paper trading: follow the desk's recommendations with pretend money and see how it would have gone.

- One account per currency (INR stocks and USD stocks don't share cash), each starting with STOCKDESK_PAPER_CASH.
- Fills happen at the last close plus slippage and commission (the same costs as the backtests).
- `apply` executes a recommendation: Buy/Strong Buy -> buy up to its position size; Sell/Strong Sell -> close
  the position (no shorting); Hold -> nothing.
- `update` marks positions to market and closes any position whose stop was hit.
Nothing here touches a real broker.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date

from .config import Settings, settings as default_settings
from .market import latest_close
from .schemas import RATING_DIR
from .store import Store


class PaperError(RuntimeError):
    pass


MAX_AGE_DAYS = 7  # a call older than a week is stale: prices, news and the stop have moved on


def positions(store: Store, currency: str, cfg: Settings | None = None) -> tuple[float, dict[str, dict]]:
    """(cash, {ticker: {qty, cost_basis, stop, run_id}}) from the trade history."""
    cfg = cfg or default_settings
    cash = cfg.paper_cash
    pos: dict[str, dict] = defaultdict(lambda: {"qty": 0.0, "cost_basis": 0.0, "stop": None, "run_id": ""})
    for t in store.trades(currency):
        p = pos[t["ticker"]]
        gross = t["qty"] * t["price"]
        if t["side"] == "BUY":
            cash -= gross + t["cost"]
            p["cost_basis"] += gross + t["cost"]
            p["qty"] += t["qty"]
            p["run_id"] = t["run_id"]
            if t["note"].startswith("stop="):
                p["stop"] = float(t["note"].split("=", 1)[1])
        else:
            cash += gross - t["cost"]
            if p["qty"] > 0:
                p["cost_basis"] *= max(0.0, 1 - t["qty"] / p["qty"])
            p["qty"] -= t["qty"]
    return cash, {k: v for k, v in pos.items() if v["qty"] > 1e-9}


def equity(store: Store, currency: str, cfg: Settings | None = None, prices: dict[str, float] | None = None) -> dict:
    cfg = cfg or default_settings
    cash, pos = positions(store, currency, cfg)
    rows, value = [], cash
    for t, p in pos.items():
        px = (prices or {}).get(t) or latest_close(t, cfg)[1]
        mv = p["qty"] * px
        value += mv
        rows.append({"ticker": t, "qty": p["qty"], "price": px, "value": mv, "cost_basis": p["cost_basis"],
                     "pnl": mv - p["cost_basis"], "pnl_pct": mv / p["cost_basis"] - 1 if p["cost_basis"] else 0.0,
                     "stop": p["stop"]})
    return {"currency": currency, "cash": cash, "equity": value, "return": value / cfg.paper_cash - 1,
            "positions": rows}


def _fill(store: Store, cfg: Settings, currency: str, ticker: str, side: str, qty: float, close: float, day: date,
          run_id: str, note: str = "") -> dict:
    slip = cfg.slippage_bps / 1e4
    price = close * (1 + slip) if side == "BUY" else close * (1 - slip)
    cost = qty * price * cfg.cost_bps / 1e4
    store.add_trade(trade_date=day.isoformat(), currency=currency, ticker=ticker, side=side, qty=qty, price=price,
                    cost=cost, run_id=run_id, note=note)
    return {"side": side, "ticker": ticker, "qty": qty, "price": price, "cost": cost}


def apply(store: Store, rec: dict, cfg: Settings | None = None, close: tuple[date, float] | None = None) -> dict:
    """Execute one recommendation from the ledger in the paper account."""
    cfg = cfg or default_settings
    ticker, currency = rec["ticker"], rec.get("currency") or "USD"
    if rec.get("source") == "replay" or (rec.get("payload") or {}).get("blind"):
        raise PaperError("Replays describe the past; only live recommendations can be paper-traded.")
    day, px = close or latest_close(ticker, cfg)
    age = (day - date.fromisoformat(rec["as_of"])).days
    if age > MAX_AGE_DAYS:
        raise PaperError(f"This call is from {rec['as_of']}, {age} days before the last close ({day}). "
                         f"Run the research again for a current call.")
    cash, pos = positions(store, currency, cfg)
    held = pos.get(ticker, {}).get("qty", 0.0)
    eq = equity(store, currency, cfg, {ticker: px})["equity"]
    direction = RATING_DIR.get(rec["rating"], 0)
    if direction > 0:
        target_value = eq * rec["position_pct"] / 100
        add = max(0.0, target_value - held * px)
        qty = float(int(min(add, cash * 0.999) / (px * (1 + cfg.slippage_bps / 1e4 + cfg.cost_bps / 1e4))))
        if qty <= 0:
            return {"action": "none", "reason": "already at or above the recommended size, or no cash"}
        stop = rec.get("stop_price")
        if stop and px <= stop:
            return {"action": "none", "reason": f"the last close {px:,.2f} is already at or below the stop {stop:,.2f}"}
        fill = _fill(store, cfg, currency, ticker, "BUY", qty, px, day, rec["run_id"], f"stop={stop}" if stop else "")
        return {"action": "bought", **fill}
    if direction < 0 and held > 0:
        return {"action": "sold", **_fill(store, cfg, currency, ticker, "SELL", held, px, day, rec["run_id"], "sell call")}
    if direction < 0:
        return {"action": "none", "reason": f"a {rec['rating']} call, and the account holds no {ticker} to sell"}
    return {"action": "none", "reason": f"a {rec['rating']} call leaves the account unchanged"}


def update(store: Store, cfg: Settings | None = None) -> list[dict]:
    """Close positions whose stop has been hit (at the last close, a conservative fill)."""
    cfg = cfg or default_settings
    actions = []
    for currency in sorted({t["currency"] for t in store.trades()}):
        _, pos = positions(store, currency, cfg)
        for ticker, p in pos.items():
            day, px = latest_close(ticker, cfg)
            if p["stop"] and px <= p["stop"]:
                actions.append(_fill(store, cfg, currency, ticker, "SELL", p["qty"], px, day, p["run_id"], "stop hit"))
    return actions


def currencies(store: Store) -> list[str]:
    return sorted({t["currency"] for t in store.trades()})
