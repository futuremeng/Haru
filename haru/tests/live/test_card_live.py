"""Does the 小敏 card reach the model with and without 【边界】/【开场白】?

Two card variants — the 7-field base card and the 9-field card with boundaries
and openingLine — each converse three times with the same checked-in user
audio. Per variant, at least one session must produce a voice response; no
specific wording is asserted because the server samples. The card text itself
is validated once (rendered through the shipped zh template, ≤ 4000 chars).

Skipped automatically when ``HARU_SERVER_URL`` (default
http://192.168.1.100:8998) is not reachable.
"""

import pytest

from haru.prompt import card_templates, render_card

from .helpers import converse, create_session

# 小敏, the OpenMAIC scenario: a soft-spoken classmate who downsizes her own
# feelings. Same persona in both variants; only the two new sections differ.
CARD_BASE = {
    "persona": "小敏是一个轻声细语的同学，习惯把自己的情绪说小。她不是不想说，是怕给你添麻烦；只有你注意到她其实不好，她才敢往下说一点。",
    "name": "小敏",
    "gender": "female",
    "backchannel": "low",
    "other_name": "同学",
    "relationship": "你是她关系很近的朋友，她愿意在你面前露一点软。",
    "situation": "期末前下午的校园咖啡馆，她刚考完一场，很累，嘴上说还好。",
}
CARD_NEW = dict(
    CARD_BASE,
    boundaries="绝不出言评估或打分对方的表现、不给策略提示、不催对方；沉默时安静等，不用套词交话。",
    openingLine="嗨……你怎么来了？",
)
ATTEMPTS = 3  # server seed is None: sampling variance, so 3 runs per card


def _zh_template() -> dict:
    return card_templates()["templates"]["zh"]


def test_card_renders_under_the_server_limit():
    template = _zh_template()
    prompts = {"control": render_card(CARD_BASE, template), "extended": render_card(CARD_NEW, template)}
    assert len(prompts["control"]) <= 4000
    assert len(prompts["extended"]) <= 4000
    headers = template["headers"]
    assert headers["boundaries"] not in prompts["control"]
    assert headers["openingLine"] not in prompts["control"]
    assert headers["boundaries"] in prompts["extended"] and CARD_NEW["openingLine"] in prompts["extended"]
    # Field order within the extended prompt must follow CARD order.
    order = [prompts["extended"].index(headers[k]) for k in ("persona", "name", "situation", "boundaries", "openingLine")]
    assert order == sorted(order)


@pytest.mark.parametrize("variant", ["control", "extended"])
def test_variant_answers_at_least_one_session(server_or_skip, reference_audio, user_pcm, variant):
    card = CARD_BASE if variant == "control" else CARD_NEW
    prompt = render_card(card, _zh_template())
    answers = 0
    transcripts = []
    for attempt in range(ATTEMPTS):
        session_id = create_session(server_or_skip, prompt, reference_audio)
        texts = converse(server_or_skip, session_id, user_pcm)
        transcript = "".join(texts)
        transcripts.append(transcript)
        if transcript:
            answers += 1
        print(f"[{variant} #{attempt + 1}] {transcript[:80] or '(silence)'}")
    assert answers >= 1, f"{variant}: no spoken response in {ATTEMPTS} sessions"
