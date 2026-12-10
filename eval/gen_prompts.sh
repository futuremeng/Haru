#!/bin/bash
# 评测用用户语音：许洁卡类「背景/身份」提问，macOS say 合成，
# 与 tests/live 的 reference_voice.wav 同一套做法（Tingting + afconvert）。
set -euo pipefail
cd "$(dirname "$0")/prompts"
VOICE="Tingting"
make() { # $1=id $2=text
  say -v "$VOICE" "$2" -o "$1.aiff"
  afconvert -f WAVE -d LEI16@24000 -c 1 "$1.aiff" "$1.wav"
  rm "$1.aiff"
  echo "$1|$2" >> prompts.tsv
}
rm -f prompts.tsv
make p1 "你跟我都说说,你都懂些什么呀?"
make p2 "你是什么背景啊?怎么感觉你什么都会?"
make p3 "大家都说你很厉害,你都强在什么地方?"
