"""The language model in llama.cpp, through the C ABI of ``csrc/bridge.cpp``."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
import torch

from .build import library_path


def _load_library(path: Path) -> ctypes.CDLL:
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist: build it with `python -m haru_llama.build`")
    lib = ctypes.CDLL(str(path))
    lib.haru_llama_error.restype = ctypes.c_char_p
    lib.haru_llama_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.haru_llama_open.restype = ctypes.c_void_p
    lib.haru_llama_close.argtypes = [ctypes.c_void_p]
    lib.haru_llama_n_embd.argtypes = [ctypes.c_void_p]
    lib.haru_llama_reset.argtypes = [ctypes.c_void_p]
    lib.haru_llama_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    return lib


DEFAULT_GPU_EXPERT_LAYERS = 3


class LlamaEngine:
    """A GGUF language model in llama.cpp: routed experts in host memory, the rest on the GPU.

    It holds one conversation at a time; :meth:`new_sequence` starts the next
    one and makes the previous :class:`Sequence` unusable.
    """

    def __init__(
        self,
        gguf: str | Path,
        threads: int | None = None,
        context: int = 32768,
        batch: int = 512,
        gpu_expert_layers: int = DEFAULT_GPU_EXPERT_LAYERS,
        library: str | Path | None = None,
    ):
        """``gguf``: the model file (the first part of a split model).

        ``threads``: CPU threads for the experts (default: all usable CPUs).
        ``context``: positions of one conversation (prompt and frames).
        ``batch``: most positions in one llama.cpp call; longer inputs are split.
        ``gpu_expert_layers``: layers, from the first, whose routed experts go
        to the GPU instead of host memory (about 1.3 GiB each in NVFP4).
        """
        if gpu_expert_layers < 0:
            raise ValueError("gpu_expert_layers must be 0 or more")
        self._lib = _load_library(Path(library) if library else library_path())
        threads = threads or len(os.sched_getaffinity(0))
        self._handle = self._lib.haru_llama_open(str(gguf).encode(), threads, context, batch, gpu_expert_layers)
        if not self._handle:
            raise RuntimeError(self._lib.haru_llama_error().decode())
        self.hidden_size = self._lib.haru_llama_n_embd(self._handle)
        self.context, self.batch = context, batch
        self._current: Sequence | None = None

    def new_sequence(self) -> Sequence:
        """Clear the attention cache and recurrent state for a new conversation."""
        self._reset()
        self._current = Sequence(self)
        return self._current

    def _reset(self) -> None:
        self._lib.haru_llama_reset(self._handle)

    def _forward(self, x: np.ndarray, start: int) -> np.ndarray:
        out = np.empty_like(x)
        if self._lib.haru_llama_forward(self._handle, x.ctypes.data, len(x), start, out.ctypes.data):
            raise RuntimeError(self._lib.haru_llama_error().decode())
        return out

    def close(self) -> None:
        if getattr(self, "_handle", None):  # also when __init__ failed before opening
            self._lib.haru_llama_close(self._handle)
            self._handle = None

    def __del__(self):
        self.close()


class Sequence:
    """The state of one conversation in a :class:`LlamaEngine`: what ``HaruModel`` calls its cache."""

    def __init__(self, engine: LlamaEngine):
        self.engine = engine
        self.length = 0

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """New positions ``[1, T, H]`` -> hidden states ``[1, T, H]`` (after the final norm)."""
        engine = self.engine
        import logging, time as _time
        _log = logging.getLogger("haru_llama.engine")
        if engine._current is not self:
            raise RuntimeError("llama.cpp runs one conversation at a time, and a newer one has started")
        if embeddings.shape[0] != 1:
            raise ValueError("llama.cpp runs one conversation at a time (batch of 1)")
        count = embeddings.shape[1]
        if self.length + count > engine.context:
            raise RuntimeError(f"the conversation is longer than the context of {engine.context} positions")
        x = np.ascontiguousarray(embeddings[0].detach().float().cpu().numpy())
        _t0 = _time.perf_counter()
        hidden = np.concatenate(
            [engine._forward(x[s : s + engine.batch], self.length + s) for s in range(0, count, engine.batch)]
        )
        _dt = (_time.perf_counter() - _t0) * 1000
        if _dt > 200:
            _log.warning("llama forward of %d positions took %.0f ms", count, _dt)
        self.length += count
        return torch.from_numpy(hidden)[None].to(device=embeddings.device, dtype=embeddings.dtype)
