"""The four specialist analysts. Each sees only the evidence for its area and returns a stance, a score and
claims that cite facts. One model call each (light model on the Gemini free tier); they run in parallel."""

from __future__ import annotations

from ..llm import LLM
from ..schemas import AnalystOut, NewsOut, SentimentOut, TechnicalOut
from .common import EVIDENCE_RULES

ROLES = {
    "news": {
        "title": "News Analyst",
        "schema": NewsOut,
        "categories": ("profile", "news"),
        "docs": "news",
        "brief": "You cover company news and events. Identify what actually happened recently (orders, results, "
                 "guidance, management changes, regulation, litigation, deals), which catalysts are coming, and "
                 "whether the news flow is improving or deteriorating. Separate company-specific news from market "
                 "noise. Ignore headlines that aren't about this company.",
    },
    "fundamentals": {
        "title": "Fundamentals Analyst",
        "schema": AnalystOut,
        "categories": ("profile", "fundamental", "valuation"),
        "docs": "fundamentals",
        "brief": "You cover the business and its financials: growth, margins and their direction, returns on "
                 "capital, balance-sheet strength, cash conversion and earnings quality, and valuation. Use the "
                 "filing and annual-report passages to explain WHY the numbers moved (management's reasons, "
                 "guidance). Say whether the valuation looks demanding or undemanding for the growth and quality "
                 "on offer, without comparing to peers you have no data for.",
    },
    "technical": {
        "title": "Technical Analyst",
        "schema": TechnicalOut,
        "categories": ("technical",),
        "docs": None,
        "brief": "You cover price action: trend (moving averages, crossovers, ADX), momentum (returns, RSI, MACD), "
                 "volatility, volume confirmation, relative strength against the index, and key support and "
                 "resistance. Describe the setup and what would confirm or invalidate it.\n"
                 "You may also ask for up to 3 custom indicators, written in the sandbox language: series open, "
                 "high, low, close, volume; functions sma(x,n), ema(x,n), rsi(x,n), std(x,n), max(x,n), min(x,n), "
                 "sum(x,n), shift(x,n), pct(x,n), zscore(x,n), vol(x,n), log(x), abs(x), sqrt(x); operators "
                 "+ - * / ** and comparisons. Example: close / sma(close, 100) - 1. Their values are computed "
                 "after you answer and become facts C1-C3 for the bull/bear debate (you can't cite them yourself).",
    },
    "sentiment": {
        "title": "Sentiment Analyst",
        "schema": SentimentOut,
        "categories": ("news", "sentiment"),
        "docs": None,
        "brief": "You cover sentiment and positioning: the tone of the news flow, sell-side analyst ratings and "
                 "price targets, short interest and ownership where available, and what price momentum and "
                 "volume say about investor mood. Score EVERY headline from -1 (very negative for the stock) "
                 "to 1 (very positive) in `headline_scores`, and mark headlines that aren't really about this "
                 "company as not relevant. Note when sentiment looks crowded (everyone already bullish or "
                 "bearish), which is a contrarian warning.",
    },
}

EXTRA_FACTS = {"sentiment": ("technical",)}  # sentiment also sees returns and volume


def system_prompt(role: str) -> str:
    r = ROLES[role]
    return (f"You are the {r['title']} on an equity research desk.\n{r['brief']}\n\n{EVIDENCE_RULES}\n\n"
            "Score: -5 very bearish to +5 very bullish, from your area only. Confidence 0-100 reflects how much "
            "and how good the evidence is (few or stale data points = low confidence).")


def run(llm: LLM, role: str, company: str, evidence: str):
    r = ROLES[role]
    prompt = (f"Company: {company}\n\nEVIDENCE\n{evidence}\n\n"
              f"Write your {r['title']} report.")
    return llm.structured(system=system_prompt(role), prompt=prompt, schema=r["schema"], effort="medium",
                          max_tokens=6000)
