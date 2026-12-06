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

# - 4 threads for the CPU experts: measured sweet spot on this 24-physical-core
#   13900K. 32 threads thrash it (E-cores + HT oversubscription) and stall
#   llama.cpp decode up to 1.5 s per 133 ms frame; 16/20 threads jitter a little;
#   4 threads are fastest (~84 ms/frame, 1.6x realtime) because the CPU experts
#   are memory-bandwidth bound anyway. 1-2 threads are too slow (>130 ms).
# - 0.6 text temperature: 0.7 let the model lock onto and reuse its own examples
exec haru-llama-server --host 0.0.0.0 --gpu-expert-layers 18 --threads 4 --temperature 0.6 "$@"