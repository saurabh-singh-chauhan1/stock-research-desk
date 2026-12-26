"""Data models.

Two kinds live here:
- LLM output schemas (`*Out`, `Claim`, ...): what each agent must return. Kept free of numeric constraints because
  Gemini's structured output ignores some of them; code clamps values afterwards.
- Evidence and results (`Fact`, `VerifiedClaim`, `Recommendation`, ...): built and checked in code.

Every claim an agent makes cites fact ids. Facts are numbers computed in code (prices, ratios, risk), news
headlines and passages retrieved from filings, so a claim can always be traced to its source.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Rating = Literal["Strong Buy", "Buy", "Hold", "Sell", "Strong Sell"]
RATINGS: tuple[str, ...] = ("Strong Sell", "Sell", "Hold", "Buy", "Strong Buy")
RATING_DIR: dict[str, int] = {"Strong Buy": 2, "Buy": 1, "Hold": 0, "Sell": -1, "Strong Sell": -2}
Stance = Literal["bullish", "neutral", "bearish"]


def rating_from_score(score: float) -> str:
    """Quant score (-100..100) -> rating. Same thresholds everywhere (desk, backtests, briefings)."""
    if score >= 40:
        return "Strong Buy"
    if score >= 15:
        return "Buy"
    if score > -15:
        return "Hold"
    if score > -40:
        return "Sell"
    return "Strong Sell"


# --------------------------------------------------------------------------- evidence
class Fact(BaseModel):
    """One piece of evidence. `display` is how the number is shown; `text` holds a headline or a filing passage."""

    id: str
    category: str  # profile | technical | fundamental | valuation | news | sentiment | risk | quant | doc | custom
    label: str
    display: str = ""
    value: float | None = None
    text: str = ""
    source: str = ""
    date: str = ""

    def render(self, max_text: int = 700) -> str:
        line = f"[{self.id}] {self.label}"
        if self.display:
            line += f": {self.display}"
        meta = ", ".join(x for x in (self.source, self.date) if x)
        if meta:
            line += f" ({meta})"
        if self.text:
            body = self.text if len(self.text) <= max_text else self.text[:max_text].rsplit(" ", 1)[0] + " ..."
            line += f"\n    {body}"
        return line


class Claim(BaseModel):
    text: str = Field(description="One specific point. Copy numbers exactly as they appear in the cited facts; "
                                  "never compute or estimate new numbers.")
    fact_ids: list[str] = Field(description="Ids of the facts that support this point, e.g. ['T3', 'F2', 'D4'].")


class VerifiedClaim(BaseModel):
    """A claim after the code check: cited ids exist and every number in it appears in a cited fact."""

    id: str
    text: str
    fact_ids: list[str]
    status: Literal["grounded", "unsupported", "bad_number"]
    problems: list[str] = []

    @property
    def ok(self) -> bool:
        return self.status == "grounded"


# --------------------------------------------------------------------------- analysts
class AnalystOut(BaseModel):
    stance: Stance
    score: int = Field(description="-5 (very bearish) to +5 (very bullish) from your area only")
    confidence: int = Field(description="0-100: how sure you are, given the quality and amount of evidence")
    summary: str = Field(description="2-3 sentences for a portfolio manager")
    points: list[Claim] = Field(description="3-6 most important findings, each citing facts")
    risks: list[Claim] = Field(description="1-3 risks or weaknesses you see in your area, each citing facts")
    watch: list[str] = Field(description="1-3 things to monitor that would change your view")


class CustomIndicator(BaseModel):
    name: str = Field(description="Short name, e.g. 'Price vs 100-day average'")
    expression: str = Field(description="Indicator DSL expression, e.g. 'close / sma(close, 100) - 1'")
    why: str


class TechnicalOut(AnalystOut):
    custom_indicators: list[CustomIndicator] = Field(
        description="0-3 extra indicators to compute in the sandbox (they become facts C1..C3 for the debate)")


class Catalyst(BaseModel):
    event: str
    impact: Literal["positive", "negative", "mixed"]
    fact_ids: list[str]


class NewsOut(AnalystOut):
    catalysts: list[Catalyst] = Field(description="Upcoming or recent events that could move the stock")


class HeadlineScore(BaseModel):
    id: str = Field(description="The headline's fact id, e.g. N3")
    score: float = Field(description="-1 (very negative for the stock) to 1 (very positive); 0 neutral")
    relevant: bool = Field(description="False if the headline is not really about this company")


class SentimentOut(AnalystOut):
    headline_scores: list[HeadlineScore]


class AnalystReport(BaseModel):
    role: str
    stance: Stance
    score: int
    confidence: int
    summary: str
    points: list[VerifiedClaim]
    risks: list[VerifiedClaim]
    watch: list[str] = []
    extras: dict = {}  # catalysts, headline scores, custom indicators


# --------------------------------------------------------------------------- debate
class Rebuttal(BaseModel):
    target: str = Field(description="The opponent's argument id you answer, e.g. 'BEAR1.2'")
    text: str = Field(description="Your answer. Same rule: numbers only from the cited facts")
    fact_ids: list[str]


class DebateOut(BaseModel):
    arguments: list[Claim] = Field(description="2-4 arguments for your side (new ones, or sharpened old ones)")
    rebuttals: list[Rebuttal] = Field(description="Answers to the opponent's strongest arguments (none in round 1)")
    concessions: list[str] = Field(description="Ids of opponent arguments you accept as valid")
    confidence: int = Field(description="0-100: how convinced you are that your side is right, after this round")
    closing: str = Field(description="One-sentence summary of your case")


class DebateTurn(BaseModel):
    side: Literal["bull", "bear"]
    round: int
    arguments: list[VerifiedClaim]
    rebuttals: list[VerifiedClaim]  # VerifiedClaim.id is the target argument id prefixed with 're:'
    concessions: list[str]
    confidence: int
    closing: str


# --------------------------------------------------------------------------- risk
class RiskOut(BaseModel):
    summary: str = Field(description="2-3 sentences on how risky this stock is right now")
    disclosures: list[Claim] = Field(description="3-6 specific risks of owning this stock, each citing facts")
    scenario: str = Field(description="What a bad quarter could look like, using the computed downside numbers")
    monitor: list[str] = Field(description="2-4 signals that should trigger a review of the position")


class RiskAssessment(BaseModel):
    metrics: dict
    max_position_pct: float
    stop_price: float | None
    veto: bool
    veto_reasons: list[str]
    flags: list[str]
    sizing_notes: list[str]
    summary: str = ""
    disclosures: list[VerifiedClaim] = []
    scenario: str = ""
    monitor: list[str] = []


# --------------------------------------------------------------------------- portfolio manager
class PMOut(BaseModel):
    rating: Rating
    conviction: int = Field(description="1 (low) to 5 (high)")
    horizon_days: int = Field(description="Holding horizon in trading days (21 = 1 month, 63 = 3 months)")
    thesis: str = Field(description="The investment thesis in 3-5 sentences")
    reasons: list[Claim] = Field(description="3-5 decisive reasons, each citing facts")
    risk_disclosures: list[Claim] = Field(description="At least 3 explicit risks an investor must understand")
    change_my_mind: list[str] = Field(description="2-3 developments that would reverse this recommendation")
    target_price: float | None = Field(description="Price target for the horizon, or null if you won't give one")
    position_pct: float = Field(description="Suggested position size, % of portfolio (0 for Hold/Sell)")
    quant_override_reason: str = Field(description="If your rating disagrees with the quant model's rating, why; "
                                                   "else empty")
    plain_summary: str = Field(description="4-6 sentences for a beginner investor, no jargon")


class Recommendation(BaseModel):
    run_id: str
    ticker: str
    name: str
    as_of: str
    blind: bool
    rating: str
    pm_rating: str  # what the PM asked for, before the risk limits were applied
    conviction: int
    horizon_days: int
    price: float
    currency: str
    target_price: float | None
    stop_price: float | None
    position_pct: float
    quant_score: float
    quant_rating: str
    thesis: str
    reasons: list[VerifiedClaim]
    risk_disclosures: list[VerifiedClaim]
    change_my_mind: list[str]
    quant_override_reason: str
    plain_summary: str
    enforcement: list[str]  # what code changed or flagged in the PM's answer
    grounding: dict  # per agent: grounded / total claims
    disclaimer: str
