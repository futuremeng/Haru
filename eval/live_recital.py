"""对照评测（活服务）：许洁卡 × guidance 的 2x2，在跑着的 Haru 服务上各生成 N 次。

    .venv/bin/python eval/live_recital.py [--server http://192.168.1.100:8998] [--attempts 3]

每个条件 = {old, new} 卡 × {1.5, 1.7} guidance，system_prompt 与 guidance_scale
都由客户端逐 session 传入，因此这是受控对照；DRY 是服务端全局参数，这里不可调，
两个条件共享同一个 DRY 值，不影响 2x2 的组间比较。用户语音是 eval/prompts/p*.wav
三条身份/背景类提问，条件内轮转。结果写 eval/results/live_<时间戳>.json。

注意：服务端跑什么代码由部署决定（本脚本只控制卡与 guidance）；开跑前会检查
/api/config 的 expert 卡是否含新卡标志，用来记录服务端版本。
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "haru"))

import metrics
from cards_eval import new_card, old_card
from tests.live.helpers import (
    converse,
    create_session,
    decode_wav_pcm,
    server_is_up,
    upload_reference,
)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
CONDITIONS = [("old", 1.5), ("old", 1.7), ("new", 1.5), ("new", 1.7)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server", default="http://192.168.1.100:8998")
    parser.add_argument("--attempts", type=int, default=3, help="sessions per condition")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if not server_is_up(args.server):
        sys.exit(f"server not reachable at {args.server}")
    with urllib.request.urlopen(args.server + "/api/config", timeout=10) as r:
        config = json.loads(r.read())
    expert = next(p for p in config["card_presets"]["zh"] if p["id"] == "expert")
    server_new_card = "涉猎都很深" in expert["card"]["persona"]

    reference_id = upload_reference(args.server, (Path(__file__).resolve().parent.parent / "haru" / "tests" / "live" / "reference_voice.wav").read_bytes())
    utterances = {p.stem: decode_wav_pcm(p.read_bytes()) for p in sorted(PROMPTS_DIR.glob("p?.wav"))}

    cards = {"old": old_card(), "new": new_card()}
    results: list[dict] = []
    for card_name, guidance in CONDITIONS:
        for attempt in range(args.attempts):
            prompt_name = f"p{attempt % len(utterances) + 1}"
            card = cards[card_name]
            session_id = create_session(args.server, card, reference_id, guidance_scale=guidance)
            started = time.time()
            texts = converse(args.server, session_id, utterances[prompt_name], idle_seconds=8.0)
            transcript = "".join(texts)
            row = {
                "condition": f"card={card_name}",
                "guidance": guidance,
                "attempt": attempt,
                "prompt": prompt_name,
                "transcript": transcript,
                "wall_s": round(time.time() - started, 1),
                **metrics.evaluate(transcript, card),
            }
            results.append(row)
            print(
                f"[{row['condition']} g={guidance} {prompt_name} #{attempt}] "
                f"recital={row['recital']} echo={row['card_echo']} sim={row['card_sim']} :: {transcript[:60]}",
                flush=True,
            )

    out = args.out or REPO / "eval" / "results" / f"live_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"server": args.server, "server_expert_card_is_new": server_new_card, "conditions": CONDITIONS, "rows": results},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"wrote {out}")
    summarize(results)


def summarize(rows: list[dict]) -> None:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["condition"], row["guidance"]), []).append(row)
    print("\n== summary ==")
    for key, group in sorted(groups.items()):
        answered = [r for r in group if r["chars"] > 0]
        recitals = sum(1 for r in answered if r["recital"])
        echo = sum(r["card_echo"] for r in answered) / max(1, len(answered))
        print(f"{key[0]} g={key[1]}: answered {len(answered)}/{len(group)}, recital {recitals}/{len(answered)}, mean card_echo {echo:.3f}")


if __name__ == "__main__":
    main()