from __future__ import annotations

import re

import pytest

from stockdesk.config import Settings
from stockdesk.llm import QuotaExhausted
from stockdesk.schemas import (AnalystOut, Catalyst, Claim, CustomIndicator, DebateOut, HeadlineScore, NewsOut, PMOut,
                               Rebuttal, RiskOut, SentimentOut, TechnicalOut)

FACT_LINE = re.compile(r"^\[([A-Z]{1,2}\d{1,3})\] ([^\n]*)", re.M)
FABRICATED = "Management will deliver 47.3% revenue growth next year."


def cfg_for(tmp_path, **kw) -> Settings:
    base = dict(data_dir=tmp_path / "data", cache_enabled=False, retrieval="bm25", provider="gemini",
                debate_rounds=2)
    base.update(kw)
    return Settings(**base)


@pytest.fixture
def cfg(tmp_path):
    c = cfg_for(tmp_path)
    c.ensure_dirs()
    return c


class FakeLLM:
    """Deterministic agents that cite the real fact ids found in the prompt.

    Each analyst makes three grounded claims (numbers copied from the facts) and one fabricated claim; the
    Technical Analyst asks for one valid and one malicious custom indicator; the Portfolio Manager asks for an
    oversized position and an absurd target, so the code checks have something to catch."""

    def __init__(self, quota_after: int | None = None, pm_rating: str = "Buy", override: str = ""):
        self.calls: list[dict] = []
        self.quota_after = quota_after
        self.pm_rating = pm_rating
        self.override = override

    def structured(self, *, system, prompt, schema, effort="medium", max_tokens=16000):
        if self.quota_after is not None and len(self.calls) >= self.quota_after:
            raise QuotaExhausted("Daily free-tier quota is used up.")
        self.calls.append({"schema": schema.__name__, "prompt": prompt, "system": system, "effort": effort})
        return getattr(self, f"_{schema.__name__}")(prompt, system)

    def count(self, name: str) -> int:
        return sum(c["schema"] == name for c in self.calls)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def facts(prompt: str, prefixes: str = "") -> list[tuple[str, str]]:
        out = []
        for fid, rest in FACT_LINE.findall(prompt):
            if prefixes and fid[0] not in prefixes:
                continue
            out.append((fid, rest))
        return out

    def claims(self, prompt: str, prefixes: str = "", n: int = 3, fabricate: bool = True) -> list[Claim]:
        picked = [(fid, rest) for fid, rest in self.facts(prompt, prefixes) if re.search(r"\d", rest)][:n]
        out = [Claim(text=f"{rest}", fact_ids=[fid]) for fid, rest in picked]
        if fabricate and picked:
            out.append(Claim(text=FABRICATED, fact_ids=[picked[0][0]]))
        return out

    def _base(self, prompt, prefixes):
        return dict(stance="bullish", score=2, confidence=60, summary="Fake summary.",
                    points=self.claims(prompt, prefixes), risks=self.claims(prompt, prefixes, 1, fabricate=False),
                    watch=["something"])

    # ------------------------------------------------------------------ agents
    def _NewsOut(self, prompt, system):
        ids = [f for f, _ in self.facts(prompt, "N")][:1]
        return NewsOut(**self._base(prompt, "NI"), catalysts=[Catalyst(event="Order win", impact="positive",
                                                                          fact_ids=ids)])

    def _AnalystOut(self, prompt, system):
        return AnalystOut(**self._base(prompt, "FVD"))

    def _TechnicalOut(self, prompt, system):
        return TechnicalOut(**self._base(prompt, "T"), custom_indicators=[
            CustomIndicator(name="Distance from 100-day average", expression="close / sma(close, 100) - 1",
                            why="trend extension"),
            CustomIndicator(name="Evil", expression="__import__('os').system('echo pwned')", why="test")])

    def _SentimentOut(self, prompt, system):
        heads = [HeadlineScore(id=f, score=0.5 if "+" in rest else -0.5, relevant=True)
                 for f, rest in self.facts(prompt, "N")]
        return SentimentOut(**self._base(prompt, "S"), headline_scores=heads + [HeadlineScore(id="N999", score=1,
                                                                                               relevant=True)])

    def _DebateOut(self, prompt, system):
        bull = "Bull" in system
        opp = re.findall(r"\[((?:BEAR|BULL)\d\.\d)\]", prompt)
        opp = [o for o in opp if o.startswith("BEAR" if bull else "BULL")]
        rnd = 2 if opp else 1
        return DebateOut(
            arguments=self.claims(prompt, "TFR" if bull else "RSV", 2),
            rebuttals=[Rebuttal(target=opp[0], text="That risk is already in the price.",
                                fact_ids=[self.facts(prompt, "T")[0][0]])] if opp else [],
            concessions=opp[-1:] if not bull else [],
            confidence=(70 if rnd == 1 else 67) if bull else (60 if rnd == 1 else 58),
            closing="Fake closing.")

    def _RiskOut(self, prompt, system):
        return RiskOut(summary="Moderately risky.", disclosures=self.claims(prompt, "R", 3, fabricate=False),
                       scenario="A bad quarter could cost a fifth of the position.", monitor=["volatility"])

    def _PMOut(self, prompt, system):
        price = float(re.search(r"\[T1\] Last close: [^\d]*([\d,]+\.\d+)", prompt).group(1).replace(",", ""))
        reasons = self.claims(prompt, "TFQ", 3)
        return PMOut(rating=self.pm_rating, conviction=4, horizon_days=63, thesis="Fake thesis.", reasons=reasons,
                     risk_disclosures=self.claims(prompt, "R", 1, fabricate=False), change_my_mind=["x", "y"],
                     target_price=price * 10, position_pct=50.0, quant_override_reason=self.override,
                     plain_summary="Plain words.")

    def _BriefingOut(self, prompt, system):
        from stockdesk.briefing import BriefingOut

        return BriefingOut(headline="Quiet day.", bullets=["One", "Two", "LARK.DEMO jumped 87.3% today."])
