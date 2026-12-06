#!/usr/bin/env bash
# Haru-122B for OBS: full-duplex voice conversation routed into a virtual sink.
#
#   ./start_haru_obs.sh --voice voice.wav --card-file card.txt
#
# In OBS: add an "Audio Input Capture" source and pick  Monitor of HaruAI_Output
# (the daemon creates the null sink "haru_out" and makes it the default sink).
# Subtitles land in /tmp/haru_subtitle.txt — an OBS Text (GDI+) source can read it.
#
# Needs both GPUs to themselves: stop haru-llama-server first if it is running.
set -euo pipefail
cd /tmp  # not the repo root: ./haru_llama would shadow the installed package

export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec python /mnt/data/services/Haru/haru_obs.py "$@"