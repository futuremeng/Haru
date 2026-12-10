"""对照评测（本地全控）：卡 / guidance / DRY 逐次生成独立设定。

    .venv/bin/python eval/local_recital.py [--device mps] [--seeds 101 102]

活服务上 DRY 是全局参数不可逐 session 调，这个脚本直接驱动 DuplexSession，
把三个变量全部捏在手里：

  old        旧卡 + guidance 1.5 + DRY 0.8   —— 退化当时的完整旧行为
  new        新卡 + guidance 1.7 + DRY 0.8   —— 两笔提交后的 session 默认
  new_dry1   新卡 + guidance 1.7 + DRY 1.0   —— start_haru.sh 的部署默认
  no_dry     新卡 + guidance 1.7 + DRY 关    —— DRY 贡献的消融
  cardfix    新卡 + guidance 1.5 + DRY 0.8   —— 单独隔离卡片改动的效果

同 seed 跨条件是配对样本（361ab57 的 per-session seed 让生成可复现）。
用户语音 eval/prompts/p*.wav（身份/背景类提问），模型说完后追加静音帧，
连续 40 帧无文本或连续 40 帧 pad/EOP 即停。结果写 eval/results/local_<时间戳>.json。
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "haru"))

import metrics
from cards_eval import new_card, old_card
from haru.audio import prepare_reference
from haru.sampling import DryConfig
from haru.session import DuplexConfig, DuplexSession
from tests.live.helpers import decode_wav_pcm

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
REFERENCE = REPO / "haru" / "tests" / "live" / "reference_voice.wav"
TAIL_IDLE_FRAMES = 40  # stop when this many frames produce no text after speech ends
TAIL_SILENT_FRAMES = 40  # ...or when the text stream has been pad/EOP this long
MAX_TAIL_FRAMES = 300  # 40 s ceiling

CONDITIONS = {
    "old": {"persona": "old", "guidance": 1.5, "dry": 0.8},
    "new": {"persona": "new", "guidance": 1.7, "dry": 0.8},
    "new_dry1": {"persona": "new", "guidance": 1.7, "dry": 1.0},
    "no_dry": {"persona": "new", "guidance": 1.7, "dry": 0.0},
    "cardfix": {"persona": "new", "guidance": 1.5, "dry": 0.8},
}


def generate(model, system_prompt: str, reference, user_pcm: np.ndarray, condition: dict, seed: int) -> dict:
    config = DuplexConfig(
        guidance_scale=condition["guidance"],
        dry=None if condition["dry"] == 0 else DryConfig(multiplier=condition["dry"]),
        seed=seed,
        max_frames=27_000,
    )
    session = DuplexSession(model, system_prompt, reference, config)
    frame_samples = model.config.frame_samples
    texts: list[str] = []
    started = time.time()
    frame = session.start()
    texts.append(frame.text)
    silent_streak = 0
    frame_samples_count = 1

    def advance(audio: np.ndarray):
        nonlocal frame, silent_streak, frame_samples_count
        frame = session.step(audio)
        frame_samples_count += 1
        texts.append(frame.text)
        silent_streak = 0 if frame.text else silent_streak + 1
        return frame.token in (model.config.pad_token_id, model.config.eop_token_id)

    count = max(1, -(-len(user_pcm) // frame_samples))
    user = np.pad(user_pcm, (0, count * frame_samples - len(user_pcm)))
    for i in range(count - 1):
        advance(user[i * frame_samples : (i + 1) * frame_samples])
    # Tail: the model is still answering. Silence in, drain text.
    silence = np.zeros(frame_samples, dtype=np.float32)
    while frame_samples_count < count + MAX_TAIL_FRAMES:
        quiet = advance(silence)
        if silent_streak >= TAIL_IDLE_FRAMES or (quiet and silent_streak >= min(TAIL_SILENT_FRAMES, TAIL_IDLE_FRAMES)):
            break
    wall = time.time() - started
    return {"transcript": "".join(texts), "frames": frame_samples_count, "wall_s": round(wall, 1)}


def local_snapshot() -> str | None:
    """The already-downloaded checkpoint directory, if the HF cache has one."""
    import glob
    import os

    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub" / "models--higurashi-ai--Haru-4B" / "snapshots"
    for directory in sorted(glob.glob(str(root / "*"))):
        if (Path(directory) / "config.json").is_file():
            return directory
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default=None, help="torch device (default: cuda if present, else cpu)")
    parser.add_argument("--model", default=None, help="checkpoint dir or repo (default: the local HF cache copy)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from haru.models import load_model

    source = args.model or local_snapshot() or "higurashi-ai/Haru-4B"
    model = load_model(source, device=args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu"))
    reference = prepare_reference(decode_wav_pcm(REFERENCE.read_bytes()))
    utterances = {p.stem: decode_wav_pcm(p.read_bytes()) for p in sorted(PROMPTS_DIR.glob("p?.wav"))}
    cards = {"old": old_card(), "new": new_card()}

    results: list[dict] = []
    for name in args.conditions:
        condition = CONDITIONS[name]
        card = cards[condition["persona"]]
        for prompt_name in sorted(utterances):
            for seed in args.seeds:
                out = generate(model, card, reference, utterances[prompt_name], condition, seed)
                row = {
                    "condition": name,
                    "guidance": condition["guidance"],
                    "dry": condition["dry"],
                    "persona": condition["persona"],
                    "prompt": prompt_name,
                    "seed": seed,
                    **out,
                    **metrics.evaluate(out["transcript"], card),
                }
                results.append(row)
                print(
                    f"[{name} {prompt_name} seed={seed}] recital={row['recital']} self_rep={row['self_repeat']} "
                    f"echo={row['card_echo']} ({row['frames']} frames, {row['wall_s']}s) :: {row['transcript'][:60]}",
                    flush=True,
                )
                latest = REPO / "eval" / "results" / "local_latest.json"
                latest.parent.mkdir(parents=True, exist_ok=True)
                latest.write_text(json.dumps({"rows": results}, ensure_ascii=False, indent=1), encoding="utf-8")

    out = args.out or REPO / "eval" / "results" / f"local_{datetime.datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"conditions": {k: CONDITIONS[k] for k in args.conditions}, "seeds": args.seeds, "rows": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()