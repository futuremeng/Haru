# 退化治理对照评测：6829303（DRY 可调）× e92b947（专家卡 + guidance 1.7）

评测日期：2026-12-10。对象是「许洁式背诵/复读简历」退化在采样层的两道治理是否生效：

- **e92b947**：zh 专家卡改为人设化描写 + 明令「不报资历清单」，`DEFAULT_GUIDANCE_SCALE` 1.5 → 1.7。
- **6829303**：`SessionSettings.dry_multiplier`（默认 0.8 = 原行为，0 = 禁用），
  `LocalBackend._session` 据此构造 `DryConfig` 或 `None`，`--dry-multiplier` 进 CLI，
  `start_haru.sh` 部署默认 1.0（论证会场景自我复读罚更狠）。

## 一、改动读懂（参数作用位置）

- 文本流的 DRY 在 `haru/session.py`：`_emit()` 里 `self._dry.apply(logits)` 在采样**前**扣分，
  采完 `self._dry.update(token)` 入历史；`haru/sampling.py::dry_penalties` 对「会接上历史里
  某段重复的下一 token」扣 `multiplier * 1.75^(match_len-1)`，封顶 32。它罚的是**自我复读**
  （模型刚说过的 token 序列），管不了「把卡里的资历清单念出来」——那是新 token，所以 6829303
  自己定位为保险，治本靠卡。
- `guidance_scale` 是**音频** MeanFlow 头的 CFG 权重（`models/meanflow_head.py`），但实测它会
  间接改变文本流行为：1.5 时专家倾向把 persona 的领域清单背出来，1.7 不背（e92b947 的测量）。
- 走查结论：6829303 的接线完整无旁路——CLI `--dry-multiplier` → `ServerOptions.dry_multiplier`
  → `handle_create_session` 写入 `SessionSettings` → `LocalBackend._session` 构造
  `DryConfig(multiplier=...)` 或 `None` → `DuplexConfig.dry` → `DryState`。`multiplier > 0` 才启用，
  0 走 `None`（与 6829303 之前「恒开 0.8」相比新增了两个可达档位）。e92b947 只改数据
  （zh.json persona）与一个常量，无逻辑面。

## 二、评测方法

**统一素材**（`eval/` 目录，服务默认值零改动）：

- 三条身份/背景类用户提问 `eval/prompts/p1..p3.wav`（`gen_prompts.sh` 用 `say -v Tingting`
  合成，24 kHz 单声道 16-bit，与 `tests/live` 的素材同一套做法）：
  1. 你都懂些什么呀？ 2. 你是什么背景啊？ 3. 你都强在什么地方？
- 两张卡：`eval/cards_eval.py` 内嵌旧 persona（62fbf2c 版原文）与现卡（HEAD 版），
  其余字段、模板、参考声（`tests/live/reference_voice.wav`）全部相同——**只有 persona 一段不同**。
- 指标（`eval/metrics.py`，纯字符级，无 tokenizer）：
  - **背诵率（recital）**：一次回答里出现 ≥3 个 persona 领域词（计算机/数学/经济/历史/心理）
    即判「报清单」。1–2 个算切题提及，≥3 个一口气列出即背诵。
  - **自我复读率（self_repeat）**：同一回答内出现 ≥2 次的字符 4-gram 占比——DRY 的靶子。
  - **卡片回声率（card_echo）**：回答的字符 6-gram 在卡文本里逐字出现的占比——抓「背简历原文」。
  - 另报 `card_sim`（difflib 比值）作编辑距离类代理。

**真实生成（活服务，192.168.1.100）**：`eval/live_recital.py`——卡与 guidance 都可逐 session
传入，因此 2x2（{old,new} × {1.5,1.7}）× 3 次 = 12 个 session 是受控对照；DRY 是服务端全局参数，
组间共享同一值，不伤 2x2 比较。跑前用 `/api/config` 确认了 100 上的 expert 卡已是 e92b947 新版。
结果：`eval/results/live_20261210_192602.json`。

**DRY 消融（静态 + 仿真）**：本地 Mac 能加载真实权重并生成（MPS bf16 ≈ 0.42 s/帧，权重已缓存），
但 MPS/CPU 的数值路径下文本流普遍退化（多数 prompt 无文本或只吐名字），CPU 又是 ~36 s/帧，
撑不起 24 次对照生成——**所以 DRY 档没跑真实生成**，退为：单测（`tests/test_sampling.py` 4 条全过）
+ 上述采样路径走查 + `eval/dry_ablation_sim.py` 的 token 级罚分仿真。

## 三、结果

活服务 2x2（每格 3 次，`recital` 为严格口径）：

| 条件 | 背诵率 | 平均 card_echo | 样貌 |
|---|---|---|---|
| 旧卡 + 1.5 | 2/3 | 0.105 | 两次逐字清单（「我懂计算机数学经济历史心理学这些都是真…」） |
| 旧卡 + 1.7 | 2/3 | 0.118 | 同样两次清单；第三次答得漂亮（自指式回避） |
| 新卡 + 1.5 | 3/3 | 0.169 | 全部报清单，但其中 2 次带自指修饰（「我自己都说不清楚…这些吧」） |
| 新卡 + 1.7 | 1/3 | **0.000** | 1 次清单（菜单式「什么计算机啊数学啊…都懂一点」），2 次彻底绕开清单作答 |

判读：

1. **卡片 + 1.7 压住了逐字背诵**：card_echo 从 0.105–0.169 降到 0.000——「背简历原文」这一形态
   消失；严格背诵率 2/3 → 1/3，且残留的 1 次是菜单式提及而非清单背诵。注意 e92b947 提交说明里
   写的是单一固定提问 + 纯背诵口径下 3/3 → 0/3；本评测用 3 条更刁钻的变体提问，是更难的一档，
   1/3 的残留与「菜单式提及可接受」的口径一致。
2. **guidance 1.7 不可省**：旧卡在 1.7 下照样背（2/3）——两笔改动里卡片改写与 1.7 是**联合**生效，
   单独任何一个都不够（新卡 + 1.5 仍 3/3 报清单）。
3. **DRY（静态）**：仿真显示 0.8 → 1.0 的差别在短复读档：1-token 自我回声罚分 0.80 → 1.00，
   2-token 1.40 → 1.75，3-token 2.45 → 3.06（8-token 起双双封顶 32，无差别）。贪心对照里，
   「复读 vs 新内容」logit 差 0.9 时，1.0 连 1-token 回声都能翻转，0.8 要 2-token 才翻转。
   即 `start_haru.sh` 的 1.0 对「连珠炮式自我复读」这档退化更早介入，代价是更长的复读才不被误伤
   （allowed_length=1 本来就只罚重复起步段）。

## 四、静态验证附注

- 全量单测 `pytest haru/tests`（跳过 live）：**52 过 / 1 挂 / 13 跳**，唯一失败是
  `test_server.py::test_session_validation_and_guidance_clamp` 断言默认 guidance == 1.5，
  而 e92b947 把默认改成 1.7——**HEAD 上这条测试本来就是红的**，与本评测无关，建议修
  （把 179/181 行的 1.5 改成 1.7 或引 `DEFAULT_GUIDANCE_SCALE`）。
- `ruff check eval/` 净。
- 100 服务实际在跑哪个 DRY 值无法远程确认（`/api/config` 不暴露 dry_multiplier，无 SSH）；
  若按 HEAD 的 `start_haru.sh` 部署则是 1.0，若是 6829303 之前的代码则是固定 0.8。两档对 2x2
  组间比较无影响。

## 五、结论与建议参数

**治理生效**：卡 + guidance 1.7 把「背简历」从 2/3 压到 1/3（严格口径），逐字回声归零；
残留是菜单式提及，属 e92b947 口径内的可接受形态。DRY 1.0 是自我复读的合理保险，但它治的不是
背简历（那是新 token），别指望它替卡片兜底。

建议：

- 维持 `DEFAULT_GUIDANCE_SCALE = 1.7` 与新卡为默认——1.5 在新卡下仍会引出清单。
- 论证会/长独白场景维持 `--dry-multiplier 1.0`；普通闲聊回到 session 默认 0.8 即可；
  发现 DRY 误伤正常排比句时可退 0.8，不建议 0（自我复读没了保险）。
- 修掉 `test_server.py` 里 1.5 的陈旧断言（HEAD 唯一红测）。

## 复现

```sh
eval/gen_prompts.sh                                  # 重合成提问语音（macOS say）
.venv/bin/python eval/live_recital.py --attempts 3   # 活服务 2x2（需 100 可达）
.venv/bin/python eval/dry_ablation_sim.py            # DRY 罚分仿真（无需模型）
.venv/bin/python eval/local_recital.py --device mps  # 本地全控生成（含 DRY 消融；文本流质量弱于 100）
```