#!/usr/bin/env bash
# Start the Haru-122B-A10B web demo (llama.cpp GGUF backend) on this machine.
# - both RTX 3090s, experts of 18 layers spread evenly over all layers on GPU
#   (needs the local bridge.cpp change; rebuild with: python -m haru_llama.build)
# - conda's libstdc++ is too old for the built library: preload the system one
set -euo pipefail
cd /tmp  # not the repo root: ./haru_llama would shadow the installed package

export CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6

exec haru-llama-server --host 0.0.0.0 --gpu-expert-layers 18 "$@"