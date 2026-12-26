"""Plotly charts for reports and the app. One quiet palette; red/green only where direction is the point."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import indicators as ind

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
BLUE, ORANGE, PURPLE = "#2563eb", "#d97706", "#7c3aed"
UP, DOWN = "#059669", "#dc2626"


def _layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=15, color=INK)), height=height,
                      margin=dict(l=50, r=20, t=50, b=30), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=INK),
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", font=dict(size=11)),
                      hovermode="x unified")
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def price_chart(df: pd.DataFrame, title: str, stop: float | None = None, target: float | None = None,
                days: int = 400) -> go.Figure:
    close = df["Close"]
    full = pd.DataFrame({"sma50": ind.sma(close, 50), "sma200": ind.sma(close, 200)})
    bb = ind.bollinger(close)
    r = ind.rsi(close)
    d = df.tail(days)
    idx = d.index
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.62, 0.18, 0.2], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=idx, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name="Price",
                                 increasing_line_color=UP, decreasing_line_color=DOWN, showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=idx, y=bb["upper"].loc[idx], line=dict(color=GRID, width=1), name="Bollinger",
                             hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=idx, y=bb["lower"].loc[idx], line=dict(color=GRID, width=1), fill="tonexty",
                             fillcolor="rgba(229,231,235,0.35)", showlegend=False, hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=idx, y=full["sma50"].loc[idx], line=dict(color=BLUE, width=1.6), name="50-day"), 1, 1)
    fig.add_trace(go.Scatter(x=idx, y=full["sma200"].loc[idx], line=dict(color=ORANGE, width=1.6), name="200-day"), 1, 1)
    for level, label, color in ((stop, "stop", DOWN), (target, "target", UP)):
        if level:
            fig.add_hline(y=level, line=dict(color=color, width=1, dash="dash"), annotation_text=label,
                          annotation_font_color=color, row=1, col=1)
    vol_colors = [UP if c >= o else DOWN for o, c in zip(d["Open"], d["Close"])]
    fig.add_trace(go.Bar(x=idx, y=d["Volume"], marker_color=vol_colors, opacity=0.5, name="Volume",
                         showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=idx, y=r.loc[idx], line=dict(color=PURPLE, width=1.4), name="RSI(14)"), 3, 1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line=dict(color=MUTED, width=1, dash="dot"), row=3, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1, title_text="RSI")
    fig.update_xaxes(rangeslider_visible=False)
    return _layout(fig, title, 620)


def drawdown_chart(df: pd.DataFrame, bench: pd.Series | None, title: str = "Drawdown from peak") -> go.Figure:
    fig = go.Figure()
    dd = ind.drawdown(df["Close"]) * 100
    fig.add_trace(go.Scatter(x=dd.index, y=dd, fill="tozeroy", line=dict(color=DOWN, width=1),
                             fillcolor="rgba(220,38,38,0.15)", name="Stock"))
    if bench is not None and len(bench):
        bd = ind.drawdown(bench.loc[dd.index[0]:]) * 100
        fig.add_trace(go.Scatter(x=bd.index, y=bd, line=dict(color=MUTED, width=1.2), name="Index"))
    fig.update_yaxes(ticksuffix="%")
    return _layout(fig, title, 300)


def components_chart(components: dict, title: str = "Quant model components (-1 bearish .. +1 bullish)") -> go.Figure:
    items = [(k, v) for k, v in components.items() if v is not None]
    fig = go.Figure(go.Bar(x=[v for _, v in items], y=[k for k, _ in items], orientation="h",
                           marker_color=[UP if v >= 0 else DOWN for _, v in items],
                           text=[f"{v:+.2f}" for _, v in items], textposition="outside"))
    fig.update_xaxes(range=[-1.15, 1.15], zeroline=True, zerolinecolor=MUTED)
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, 320)


def debate_chart(turns: list[dict]) -> go.Figure:
    fig = go.Figure()
    for side, color in (("bull", UP), ("bear", DOWN)):
        pts = sorted((t["round"], t["confidence"]) for t in turns if t["side"] == side)
        if pts:
            fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers",
                                     line=dict(color=color, width=2), marker=dict(size=9), name=side.title()))
    fig.update_xaxes(title_text="Round", dtick=1)
    fig.update_yaxes(range=[0, 100], title_text="Confidence")
    return _layout(fig, "Debate: each side's confidence by round", 280)


def equity_chart(curves: dict[str, pd.Series], title: str) -> go.Figure:
    fig = go.Figure()
    palette = [BLUE, MUTED, ORANGE, PURPLE, UP]
    for i, (name, s) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(x=s.index, y=s, name=name, line=dict(color=palette[i % len(palette)],
                                                                      width=2 if i == 0 else 1.4)))
    fig.update_yaxes(title_text="Growth of 1")
    return _layout(fig, title, 380)


def scorecard_chart(rows: list[dict]) -> go.Figure:
    done = [r for r in rows if r.get("excess") is not None]
    fig = go.Figure()
    for label, sign, color in (("Buy-side calls", 1, UP), ("Sell-side calls", -1, DOWN), ("Holds", 0, MUTED)):
        pts = [r for r in done if (r["direction"] > 0) == (sign > 0) and (r["direction"] < 0) == (sign < 0)]
        if pts:
            fig.add_trace(go.Scatter(x=[r["as_of"] for r in pts], y=[r["excess"] * 100 for r in pts], mode="markers",
                                     marker=dict(color=color, size=10), name=label,
                                     text=[f"{r['ticker']} {r['rating']}" for r in pts]))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    fig.update_yaxes(ticksuffix="%", title_text="Return vs index over the horizon")
    return _layout(fig, "Past recommendations: excess return vs the index", 340)
