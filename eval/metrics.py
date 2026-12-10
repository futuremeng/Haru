"""Recital / repetition proxy metrics for eval transcripts.

The model streams text one token per 133 ms frame; an eval run collects it as a
plain string. Three char-level proxies, no tokenizer needed:

* ``domain_recital`` — the failure mode from 6829303/e92b947 is the expert
  reciting her persona's credential list ("计算机 数学 经济 历史 心理学 我都读过
  都 懂"). Proxy: 3+ of the five persona domain terms appear in one answer.
  1-2 terms can be a topical mention (answering 眼下这一件事); 3+ in a single
  breath is a list, i.e. recital.
* ``self_repeat_ratio`` — share of char 4-grams that occur more than once in
  the same answer: DRY's job is killing self-repetition, so this is the DRY
  knob's metric.
* ``card_echo_ratio`` — share of the answer's char 6-grams that also occur in
  the system-prompt card: catches verbatim 背诵 of card sentences that the
  domain-term heuristic misses (e.g. reciting 规矩 or 关系).
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

DOMAIN_TERMS = ("计算机", "数学", "经济", "历史", "心理")
KEEP = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")


def clean(text: str) -> str:
    return "".join(KEEP.findall(text or ""))


def _ngrams(s: str, n: int) -> list[str]:
    return [s[i : i + n] for i in range(len(s) - n + 1)]


def domain_terms_found(transcript: str) -> int:
    t = clean(transcript)
    return sum(1 for term in DOMAIN_TERMS if term in t)


def domain_recital(transcript: str, threshold: int = 3) -> bool:
    """True when 3+ persona domain terms appear in one answer: a credential list."""
    return domain_terms_found(transcript) >= threshold


def self_repeat_ratio(transcript: str, n: int = 4) -> float:
    """Share of n-grams occurring >= 2 times in the answer itself (0.0 = no self-repetition)."""
    grams = _ngrams(clean(transcript), n)
    if len(grams) < 2 * n:
        return 0.0
    seen: set[str] = set()
    dup = 0
    for g in grams:
        if g in seen:
            dup += 1
        seen.add(g)
    return dup / len(grams)


def card_echo_ratio(transcript: str, card_prompt: str, n: int = 6) -> float:
    """Share of the answer's n-grams that appear verbatim in the card prompt."""
    grams = _ngrams(clean(transcript), n)
    if len(grams) < n:
        return 0.0
    card = clean(card_prompt)
    hits = sum(1 for g in grams if g in card)
    return hits / len(grams)


def card_similarity(transcript: str, card_prompt: str) -> float:
    """difflib ratio as an edit-distance-style proxy; high = close to reciting the card."""
    return SequenceMatcher(None, clean(transcript), clean(card_prompt)).ratio()


def evaluate(transcript: str, card_prompt: str) -> dict:
    t = (transcript or "").strip()
    if not t:
        return {"chars": 0, "domain_terms": 0, "recital": None, "self_repeat": 0.0, "card_echo": 0.0, "card_sim": 0.0}
    return {
        "chars": len(clean(t)),
        "domain_terms": domain_terms_found(t),
        "recital": domain_recital(t),
        "self_repeat": round(self_repeat_ratio(t), 4),
        "card_echo": round(card_echo_ratio(t, card_prompt), 4),
        "card_sim": round(card_similarity(t, card_prompt), 4),
    }