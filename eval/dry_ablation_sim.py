"""DRY 消融的 token 级仿真：0.8 与 1.0 的 multiplier 差在哪一档复读上。

    .venv/bin/python eval/dry_ablation_sim.py

不需要模型：直接喂 haru.sampling 的纯函数。两个实验：

1. 罚分表 —— 同一 self-repeat 历史下 multiplier 0.8 与 1.0 对「续写复读」的
   下一 token 罚分。DRY 的公式是 multiplier * base^(match_length - 1)，
   看两档在哪段长度上产生实质差别。
2. 贪心对照 —— 假设模型在「接自己刚说过的话」(logit 3.0) 和「换新内容」
   (logit 2.0) 之间采样,惩罚只加在复读候选上;问:从哪个复读长度起,
   1.0 能把选择翻转到新内容而 0.8 不能。这就是 6829303 说的
   「她自己说过的话不再说第二遍」的量化边界。

结论写进 eval/README.md 的静态验证一节。
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "haru"))

from haru.sampling import DryConfig, DryState, dry_penalties

BASE = 1.75


def penalty_table() -> None:
    print("match_len  penalty@0.8  penalty@1.0")
    for length in (1, 2, 3, 5, 8):
        hist = list(range(10)) + list(range(10, 10 + length)) + list(range(10, 10 + length))
        # history ends with a repeat of the `length` tokens before it: history[j..] == history[n-length..]
        hist = list(range(20, 20 + length)) + list(range(20, 20 + length))
        p08 = max(dry_penalties(hist, DryConfig(multiplier=0.8)).values(), default=0.0)
        p10 = max(dry_penalties(hist, DryConfig(multiplier=1.0)).values(), default=0.0)
        print(f"{length:>9}  {p08:>10.2f}  {p10:>10.2f}")


def greedy_flip() -> None:
    """At which self-repeat length does 1.0 flip greedy decoding to fresh content?"""
    repeat_logit, fresh_logit = 3.0, 2.1
    print(f"\nrepeat logit {repeat_logit} vs fresh logit {fresh_logit}; flip when penalty > {repeat_logit - fresh_logit:.2f}")
    for multiplier in (0.8, 1.0):
        config = DryConfig(multiplier=multiplier)
        flip = next(
            (n for n in range(1, 33) if dry_penalties(list(range(n)) * 2, config) and min(
                dry_penalties(list(range(n)) * 2, config).values()
            ) > repeat_logit - fresh_logit),
            None,
        )
        print(f"  multiplier {multiplier}: first self-repeat length that flips the choice: {flip}")


def state_walk() -> None:
    """DryState end-to-end on a reciting loop: the penalised token each step."""
    sentence = [11, 12, 13, 14, 15]  # pretend tokens of 计算机 数学 经济 历史 心理学
    config = DryConfig(multiplier=1.0)
    state = DryState(config, exempt=set())
    for rep in range(3):
        for token in sentence:
            state.update(token)
    print("\nafter 3 recites of a 5-token span, penalties:", {t: round(p, 2) for t, p in state.penalties.items()})


if __name__ == "__main__":
    penalty_table()
    greedy_flip()
    state_walk()