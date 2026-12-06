"""Wire-level helpers for the live card tests: just a running server, no model import."""

from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.request
import wave

import numpy as np
import sphn
from websockets.sync.client import connect

# Protocol constants copied from haru.server (importing it would pull in torch):
# 3200 samples per 24 kHz frame; kind bytes 0x00 handshake, 0x01 Ogg/Opus, 0x02 text.
FRAME_SAMPLES = 3200
KIND_HANDSHAKE, KIND_AUDIO, KIND_TEXT = 0x00, 0x01, 0x02

SAMPLE_RATE = 24_000
FRAME = FRAME_SAMPLES  # 133 ms — the browser-like uplink pacing
DEFAULT_SERVER_URL = "http://192.168.1.100:8998"  # reachable from Mac and 100
SERVER_URL = os.environ.get("HARU_SERVER_URL", DEFAULT_SERVER_URL).rstrip("/")
UPLINK_PACING_S = 0.133  # send one frame per this wall-clock interval
SILENT_TAIL_S = 8.0  # keep the duplex clock alive so the model can finish speaking


def decode_wav_pcm(body: bytes) -> np.ndarray:
    """Raw bytes of a 24 kHz mono 16-bit WAV as float32 samples."""
    with wave.open(io.BytesIO(body), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == SAMPLE_RATE
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def server_is_up(url: str = SERVER_URL, timeout: float = 3.0) -> bool:
    try:
        with urllib.request.urlopen(url + "/api/ready", timeout=timeout) as r:
            return r.status == 200 and json.loads(r.read()).get("ready") is True
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return False


def post_json(url: str, path: str, body: bytes, content_type: str) -> dict:
    request = urllib.request.Request(url + path, data=body, headers={"Content-Type": content_type}, method="POST")
    with urllib.request.urlopen(request, timeout=30) as r:
        return json.loads(r.read())


def upload_reference(url: str, wav_bytes: bytes) -> str:
    return post_json(url, "/api/reference_audio", wav_bytes, "audio/wav")["id"]


def create_session(url: str, system_prompt: str, reference_audio_id: str, guidance_scale: float = 1.5) -> str:
    body = json.dumps({"system_prompt": system_prompt, "reference_audio_id": reference_audio_id, "guidance_scale": guidance_scale}).encode()
    return post_json(url, "/api/session", body, "application/json")["id"]


def converse(url: str, session_id: str, user_pcm: np.ndarray, idle_seconds: float = 6.0) -> list[str]:
    """One duplex conversation: uplink the user turn, then the 8 s silence tail,
    then drain whatever text the model streamed. Returns the transcript pieces.
    """
    writer = sphn.OpusStreamWriter(SAMPLE_RATE)
    texts: list[str] = []
    ws_url = url.replace("http://", "ws://").replace("https://", "wss://")
    with connect(f"{ws_url}/api/chat?session_id={session_id}", max_size=None) as conn:
        while True:  # wait for the server's 0x00 handshake before any uplink
            msg = conn.recv(timeout=120)
            if msg and msg[0] == KIND_HANDSHAKE:
                break
        for i in range(0, len(user_pcm), FRAME):  # the utterance, 133 ms per frame
            frame = user_pcm[i : i + FRAME]
            if len(frame) < FRAME:
                frame = np.pad(frame, (0, FRAME - len(frame)))
            _send_audio(conn, writer, frame)
            time.sleep(UPLINK_PACING_S)
        for _ in range(int(SILENT_TAIL_S * 1000 // 133)):  # 8 s of silent uplink tail
            _send_audio(conn, writer, np.zeros(FRAME, dtype=np.float32))
            time.sleep(UPLINK_PACING_S)
        idle = 0.0
        while idle < idle_seconds:  # keep reading until the model stops streaming
            try:
                msg = conn.recv(timeout=1.0)
            except TimeoutError:
                idle += 1.0
                continue
            if not msg:
                break
            kind, payload = msg[0], bytes(msg[1:])
            if kind == KIND_TEXT:
                t = payload.decode("utf-8", "replace").strip()
                if t:
                    texts.append(t)
                    idle = 0.0
            elif kind == KIND_HANDSHAKE:
                break
        return texts


def _send_audio(conn, writer, frame: np.ndarray) -> None:
    pages = writer.append_pcm(frame)
    payload = pages if isinstance(pages, bytes) else b"".join(pages)
    if payload:
        conn.send(bytes([KIND_AUDIO]) + payload)
