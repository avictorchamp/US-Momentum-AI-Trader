"""Daily breakout + pullback momentum backtest (no look-ahead).

Signals are evaluated at the close and filled at the next session's open.
Stops/targets are checked against the following daily OHLC range. If both are
touched on one bar, the stop is assumed first (conservative).
"""
from __future__ import annotations

import math
import pandas as pd


def _field(raw, symbol, field):
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            if symbol not in raw.columns.get_level_values(0):
                return None
            return raw[symbol][field].astype(float)
        if symbol == raw.columns.name:
            return raw[field].astype(float)
    except Exception:
        return None
    return None


def run_breakout_pullback_backtest(
    raw: pd.DataFrame,
    spy_close: pd.Series,
    symbols: list[str],
    initial_equity: float = 10000.0,
    risk_per_trade: float = 0.005,
    max_positions: int = 5,
    max_position_fraction: float = 0.20,
    min_cash_fraction: float = 0.30,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    max_hold_days: int = 30,
):
    """Return metrics and trade log. Equity units are arbitrary (e.g. THB)."""
    if not isinstance(raw.index, pd.DatetimeIndex):
        raise ValueError("OHLCV data must use a DatetimeIndex")
    raw = raw.sort_index()
    spy = spy_close.reindex(raw.index).ffill()
    if spy.dropna().shape[0] < 260:
        raise ValueError("Insufficient SPY benchmark history")

    data = {}
    missing = []
    for sym in symbols:
        fields = {f: _field(raw, sym, f) for f in ("Open", "High", "Low", "Close", "Volume")}
        if any(v is None for v in fields.values()):
            missing.append(sym)
            continue
        frame = pd.DataFrame(fields).dropna()
        if len(frame) < 260:
            missing.append(sym)
            continue
        data[sym] = frame
    if missing:
        raise ValueError("Full coverage required; missing/short: " + ", ".join(missing))
    if len(data) != len(symbols):
        raise ValueError("Universe coverage mismatch")

    # Align all assets; indicators only use data available as of each close.
    dates = raw.index.intersection(pd.concat([x["Close"].rename(k) for k, x in data.items()], axis=1).dropna(how="all").index)
    if len(dates) < 260:
        raise ValueError("Insufficient aligned history")
    for sym in data:
        data[sym] = data[sym].reindex(dates)

    indicators = {}
    for sym, d in data.items():
        c, h, lo, v = d.Close, d.High, d.Low, d.Volume
        prev = c.shift(1)
        tr = pd.concat([h-lo, (h-prev).abs(), (lo-prev).abs()], axis=1).max(axis=1)
        indicators[sym] = {
            "sma20": c.rolling(20).mean(),
            "sma50": c.rolling(50).mean(),
            "sma200": c.rolling(200).mean(),
            "sma50_prev": c.rolling(50).mean().shift(10),
            "high20_prev": h.shift(1).rolling(20).max(),
            "low20": lo.rolling(20).min(),
            "atr": tr.rolling(14).mean(),
            "volavg": v.rolling(20).mean(),
            "dvol": (c*v).rolling(20).mean(),
            "mom63": c / c.shift(63) - 1,
        }

    fee = fee_bps / 10000.0
    slip = slippage_bps / 10000.0
    cash = float(initial_equity)
    positions = {}
    trades = []
    curve = []
    peak = float(initial_equity)
    max_dd = 0.0
    spy_start = None
    spy_end = None

    def equity_at(i):
        total = cash
        for sym, p in positions.items():
            px = float(data[sym].Close.iloc[i])
            if math.isfinite(px):
                total += p["qty"] * px
        return total

    for i in range(205, len(dates)-1):
        day = dates[i]
        next_day = dates[i+1]

        # Exits: stop first if stop and target both fall within the same daily bar.
        for sym in list(positions):
            p = positions[sym]
            bar = data[sym].iloc[i]
            exit_px = None
            reason = None
            if float(bar.Open) <= p["stop"]:
                exit_px, reason = float(bar.Open), "GAP_STOP"
            elif float(bar.Open) >= p["target"]:
                exit_px, reason = float(bar.Open), "GAP_TARGET"
            elif float(bar.Low) <= p["stop"]:
                exit_px, reason = p["stop"], "STOP"
            elif float(bar.High) >= p["target"]:
                exit_px, reason = p["target"], "TARGET"
            elif i - p["entry_i"] >= max_hold_days:
                exit_px, reason = float(bar.Close), "TIME"
            if exit_px is not None:
                fill = exit_px * (1-slip)
                proceeds = p["qty"] * fill
                exit_fee = proceeds * fee
                cash += proceeds - exit_fee
                pnl = (fill - p["entry_fill"]) * p["qty"] - p["entry_fee"] - exit_fee
                trades.append({
                    "symbol": sym, "setup": p["setup"],
                    "entryDate": str(dates[p["entry_i"]].date()),
                    "exitDate": str(day.date()), "entry": round(p["entry_fill"], 4),
                    "exit": round(fill, 4), "stop": round(p["stop"], 4),
                    "target": round(p["target"], 4), "qty": round(p["qty"], 6),
                    "pnl": round(pnl, 2), "returnPct": round((fill/p["entry_fill"]-1)*100, 2),
                    "reason": reason,
                })
                del positions[sym]

        # New signals are ranked by 3-month excess momentum; orders fill next open.
        candidates = []
        spy_mom = float(spy.iloc[i] / spy.iloc[i-63] - 1) if pd.notna(spy.iloc[i]) and pd.notna(spy.iloc[i-63]) else 0.0
        for sym, d in data.items():
            if sym in positions:
                continue
            ind = indicators[sym]
            vals = {k: float(s.iloc[i]) if pd.notna(s.iloc[i]) else float("nan") for k, s in ind.items()}
            close, high, low, vol = [float(d[x].iloc[i]) for x in ("Close","High","Low","Volume")]
            if not all(math.isfinite(vals[k]) for k in ("sma20","sma50","sma200","sma50_prev","high20_prev","atr","volavg","dvol","mom63")):
                continue
            if close <= 5 or vals["dvol"] < 10_000_000 or vals["sma50"] <= vals["sma50_prev"]:
                continue
            if not (close > vals["sma50"] > vals["sma200"]):
                continue
            if vals["mom63"] <= spy_mom:
                continue
            vr = vol / vals["volavg"] if vals["volavg"] > 0 else 0
            breakout = close > vals["high20_prev"] and vr >= 1.2
            pullback = (
                low <= vals["sma20"] * 1.015
                and close > vals["sma20"]
                and close > float(d.Close.iloc[i-1])
                and vr >= 0.8
            )
            if not (breakout or pullback):
                continue
            setup = "BREAKOUT" if breakout else "PULLBACK"
            # Risk distance is ATR based; target is 4R. Avoid targets based on future highs.
            stop_dist = max(1.5 * vals["atr"], close * 0.02)
            if stop_dist >= close * 0.12:
                continue
            candidates.append((vals["mom63"]-spy_mom, sym, setup, stop_dist))

        candidates.sort(reverse=True)
        eq = equity_at(i)
        for score, sym, setup, stop_dist in candidates:
            if len(positions) >= max_positions:
                break
            if sym in positions:
                continue
            # Sizing at next day's open, constrained by risk, 20% per name, and 70% invested.
            op = float(data[sym].Open.iloc[i+1])
            if not math.isfinite(op) or op <= 0:
                continue
            fill = op * (1+slip)
            risk_cash = eq * risk_per_trade
            qty_risk = risk_cash / stop_dist
            qty_cap = eq * max_position_fraction / fill
            invested = sum(p["qty"] * float(data[s].Close.iloc[i]) for s, p in positions.items())
            cash_cap = max(0.0, eq * (1-min_cash_fraction) - invested) / fill
            qty = min(qty_risk, qty_cap, cash_cap)
            if qty <= 0:
                continue
            cost = qty * fill
            entry_fee = cost * fee
            if cost + entry_fee > cash:
                qty = cash / (fill * (1+fee))
                cost = qty * fill
                entry_fee = cost * fee
            if qty <= 0:
                continue
            cash -= cost + entry_fee
            stop = fill - stop_dist
            target = fill + 4.0 * stop_dist
            positions[sym] = {
                "qty": qty, "entry_fill": fill, "entry_fee": entry_fee,
                "stop": stop, "target": target, "entry_i": i+1, "setup": setup,
            }

        eq = equity_at(i+1)
        peak = max(peak, eq)
        max_dd = min(max_dd, (eq/peak-1)*100)
        curve.append({"date": str(next_day.date()), "equity": round(eq,2)})
        if spy_start is None:
            spy_start = float(spy.iloc[i])
        spy_end = float(spy.iloc[i+1])

    # Liquidate any open positions at final close for realized comparable performance.
    final_day = dates[-1]
    for sym, p in list(positions.items()):
        px = float(data[sym].Close.iloc[-1]) * (1-slip)
        proceeds = p["qty"] * px
        exit_fee = proceeds * fee
        cash += proceeds - exit_fee
        pnl = (px-p["entry_fill"])*p["qty"] - p["entry_fee"] - exit_fee
        trades.append({
            "symbol":sym,"setup":p["setup"],"entryDate":str(dates[p["entry_i"]].date()),
            "exitDate":str(final_day.date()),"entry":round(p["entry_fill"],4),
            "exit":round(px,4),"stop":round(p["stop"],4),"target":round(p["target"],4),
            "qty":round(p["qty"],6),"pnl":round(pnl,2),
            "returnPct":round((px/p["entry_fill"]-1)*100,2),"reason":"END_OF_TEST",
        })
    final_equity = cash
    total_return = (final_equity/initial_equity-1)*100
    years = max((len(curve)/252), 1/252)
    wins = sum(1 for t in trades if t["pnl"] > 0)
    gross_win = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gross_loss = abs(sum(t["pnl"] for t in trades if t["pnl"] < 0))
    return {
        "status":"ok", "strategy":"Daily 20-day breakout + 20-day SMA pullback; 3-month excess momentum filter",
        "universe":symbols, "universeSize":len(symbols), "dataSymbolsCount":len(data),
        "periodStart":curve[0]["date"] if curve else None, "periodEnd":str(final_day.date()),
        "tradingDays":len(curve), "initialEquity":initial_equity,
        "finalEquity":round(final_equity,2), "totalReturnPct":round(total_return,2),
        "cagrPct":round(((final_equity/initial_equity)**(1/years)-1)*100,2) if final_equity>0 else None,
        "spyReturnPct":round((spy_end/spy_start-1)*100,2) if spy_start and spy_end else None,
        "maxDrawdownPct":round(max_dd,2), "tradeCount":len(trades),
        "winRatePct":round(wins/len(trades)*100,2) if trades else 0,
        "profitFactor":round(gross_win/gross_loss,2) if gross_loss else (None if not gross_win else "infinite"),
        "avgTradePnl":round(sum(t["pnl"] for t in trades)/len(trades),2) if trades else 0,
        "riskPerTradePct":risk_per_trade*100, "maxPositions":max_positions,
        "maxPositionPct":max_position_fraction*100, "cashReservePct":min_cash_fraction*100,
        "targetR":4, "feeBpsPerSide":fee_bps, "slippageBpsPerSide":slippage_bps,
        "fillRule":"signal at close, next open fill; gap-aware stops; stop-first if stop and target touched same day",
        "trades":trades, "equityCurve":curve,
    }
