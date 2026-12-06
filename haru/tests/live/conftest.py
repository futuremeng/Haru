"""Live fixtures: one reference voice and one user turn, checked in as WAV.

Generated once on macOS (``say -v Tingting`` + ``afconvert``), 24 kHz mono
16-bit, so any machine with numpy can read them without an audio backend.
"""

from pathlib import Path

import numpy as np
import pytest

from .helpers import SERVER_URL, decode_wav_pcm, server_is_up, upload_reference

ASSETS = Path(__file__).parent
_SERVER_UP = server_is_up()


@pytest.fixture(scope="session", autouse=True)
def server_or_skip() -> str:
    """Probe once per test session; skip the whole live module when unreachable."""
    if not _SERVER_UP:
        pytest.skip(f"Haru server not reachable at {SERVER_URL}")
    return SERVER_URL


@pytest.fixture(scope="session")
def reference_audio(server_or_skip: str) -> str:
    """Upload the checked-in reference voice once and return its server id."""
    return upload_reference(server_or_skip, (ASSETS / "reference_voice.wav").read_bytes())


@pytest.fixture(scope="session")
def user_pcm() -> np.ndarray:
    """The checked-in user turn as float32 mono 24 kHz samples."""
    pcm = decode_wav_pcm((ASSETS / "user_turn.wav").read_bytes())
    assert pcm.size > 0
    return pcm
