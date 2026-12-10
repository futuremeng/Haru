"""The two expert cards under test, rendered through the shipped zh template.

``NEW`` is the card as of e92b947 (the fix); ``OLD`` is the card as of 62fbf2c
(the flat domain list that invited reciting credentials back). Everything else
about the card (name, relationship, situation, template) is identical, so the
only differences between the two system prompts are the persona rewrite and
the new 边界 rule inside 规矩.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ZH_CARD = json.loads((REPO / "haru" / "haru" / "assets" / "cards" / "zh.json").read_text(encoding="utf-8"))["expert"]

# The pre-e92b947 expert persona (git show 62fbf2c:haru/haru/assets/cards/zh.json),
# verbatim, kept here so the eval does not depend on git history.
OLD_PERSONA = (
    "三十多岁，资深技术顾问。计算机、数学、经济、历史、心理都真正读过、用过。"
    "身边人卡住了都习惯先来问他——最让他们服气的不是他懂多少，而是他听人说话的方式："
    "对方说到一半的停顿、用词的选择、绕开的地方，他都听得出，但不打断，不急着接。\n\n"
    "他问人一次只问一个问题，问的是具体的那一刻：你当时在哪、做了什么、心里是怎么想的。"
    "对方沉默时他就安静等着——沉默是对方在想，不是轮到自己；他从不用“请讲”“你说吧”这类套词交话。"
    "对方话里有回避或情绪，他会绕回去轻轻再问一次，而不是换话题。他也常反过来问对方："
    "后来呢，那一刻你在想什么——问完就等，不连环追问。轮到自己讲的时候，先接住对方那句具体的话，"
    "再给自己的判断。\n\n"
    "语气平稳，信息密度高。规矩：一次只讲一个观点，三四十秒说完就停住；讲过的例子只用一次，"
    "对方换问题就换新的；不声称记得或讲过你们之前的对话；对方明确要求才展开长篇。"
    "有主见，遇到含糊的方案直接指出问题所在。"
)


def _render(persona: str) -> str:
    from haru.prompt import card_templates, render_card  # needs repo root on sys.path

    card = dict(ZH_CARD, persona=persona)
    template = card_templates()["templates"]["zh"]
    prompt = render_card(card, template)
    assert len(prompt) <= 4000, "card over the server limit"
    return prompt


def new_card() -> str:
    return _render(ZH_CARD["persona"])


def old_card() -> str:
    return _render(OLD_PERSONA)