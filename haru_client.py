#!/usr/bin/env python3
"""Haru Client — cross-platform desktop client for a remote Haru server.

Talks to a Haru full-duplex speech model over WebSocket, captures the local
microphone and plays the model's voice through the local speakers (and an
optional virtual sound card so OBS / streaming apps can capture it).

    python haru_client.py --server http://192.168.1.100:8998

Requirements (install on the client machine):
    pip install websockets sounddevice numpy sphn aiohttp
    # macOS:  brew install portaudio ffmpeg
    # Windows: no extra system packages needed
    # Virtual sound card (optional, for OBS capture):
    #   macOS:  brew install blackhole-2ch  (or download from https://existential.audio/blackhole/)
    #   Windows: install VB-Cable from https://vb-audio.com/Cable/
    # The client offers to install one automatically when no virtual
    # output device is detected (or via the "Set up virtual output..." button).
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import ttk, filedialog, messagebox
from urllib.request import Request, urlopen

import numpy as np

# ---------------------------------------------------------------------------
# Protocol constants (must match haru/server.py)
# ---------------------------------------------------------------------------
KIND_HANDSHAKE = 0x00
KIND_AUDIO = 0x01
KIND_TEXT = 0x02
KIND_PING = 0x06

SAMPLE_RATE = 24000
FRAME_SAMPLES = 3200          # 133 ms at 24 kHz
FRAME_BYTES = FRAME_SAMPLES * 2   # s16le mono
PLAYOUT_PREBUFFER_FRAMES = 6  # ~800 ms queued before output starts; the server's
                              # output rate is pinned to the mic frame rate (~1.0x),
                              # so this buffer is the only absorber of step spikes
                              # (worst ~200 ms) plus Wi-Fi jitter
PLAYOUT_HOLD_CHUNKS = 4       # pad a short underrun this many callbacks before zero-filling
PLAYOUT_HOLD_SAMPLES = 960    # 40 ms tail looped per held callback; looping the whole
                              # 133 ms frame instead reads as a loud stutter
STATS_EVERY_CALLBACKS = 15    # periodic playout stats line (~2 s at 133 ms/callback)

# Card fields in prompt order; gender/backchannel values map through the template's labels
PROMPT_FIELDS = ["persona", "name", "gender", "backchannel", "other_name", "relationship", "situation", "boundaries", "openingLine"]


def render_card_prompt(card: dict, template: dict) -> str:
    """Render a persona card into the system prompt, as the web client does."""
    parts = [template.get("lead", "")]
    for field in PROMPT_FIELDS:
        value = (card.get(field) or "").strip()
        if field in ("gender", "backchannel"):
            value = (template.get(field) or {}).get(value, "")
        if value:
            parts.append(template.get("headers", {}).get(field, f"[{field}]"))
            parts.append(value)
    return "\n".join(parts)

# Virtual sound card setup (for OBS capture)
# Official installer pkg (same URL Homebrew's blackhole-2ch cask uses)
BLACKHOLE_PKG_URL = "https://existential.audio/downloads/BlackHole2ch-0.7.1.pkg"
VBCABLE_URL = "https://vb-audio.com/Cable/"
VIRTUAL_OUTPUT_KEYWORDS = ("blackhole", "vb-cable", "cable", "virtual")


def log(msg: str):
    print(f"[haru-client] {msg}", flush=True)


def stats(msg: str):
    """Append a playout-stats line to /tmp/haru_client_stats.log for offline analysis."""
    try:
        with open("/tmp/haru_client_stats.log", "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Opus codec wrapper (sphn)
# ---------------------------------------------------------------------------
class OpusDecoder:
    """Accumulates Ogg/Opus pages and decodes to s16le PCM."""

    def __init__(self):
        import sphn
        self._reader = sphn.OpusStreamReader(SAMPLE_RATE)

    def decode(self, pages: bytes) -> bytes | None:
        """Decode ogg/opus pages to s16le mono PCM bytes. Returns None if incomplete."""
        try:
            pcm_float = self._reader.append_bytes(pages)
            if pcm_float is not None and pcm_float.shape[-1] > 0:
                # float32 mono -> s16le bytes
                return (np.clip(pcm_float.reshape(-1), -1.0, 1.0) * 32767).astype("<i2").tobytes()
        except Exception as e:
            log(f"opus decode error: {e}")
        return None


class OpusEncoder:
    """Encodes s16le PCM to Ogg/Opus pages."""

    def __init__(self):
        import sphn
        self._writer = sphn.OpusStreamWriter(SAMPLE_RATE)

    def encode(self, pcm_bytes: bytes) -> bytes | None:
        """Encode s16le mono PCM bytes to ogg/opus pages. Returns None if incomplete."""
        try:
            # Convert s16le bytes to float32 numpy array
            pcm = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
            pages = self._writer.append_pcm(pcm)
            if pages:
                return pages
        except Exception as e:
            log(f"opus encode error: {e}")
        return None


# ---------------------------------------------------------------------------
# Audio I/O
# ---------------------------------------------------------------------------
class AudioEngine:
    """Microphone capture + speaker playback via sounddevice (PortAudio)."""

    def __init__(self):
        import sounddevice as sd
        self.sd = sd
        self.mic_queue: queue.Queue[bytes] = queue.Queue()
        self.playout_queue: queue.Queue[bytes] = queue.Queue()
        self._running = False
        self._mic_stream = None
        self._play_stream = None
        self._out_device = None
        self._play_started = False
        self._last_chunk = b""
        self._underrun_chunks = 0
        self._carry = b""  # leftover PCM past the current callback's block
        self._arrivals = 0
        self._arrival_gaps: list[float] = []
        self._last_arrival: float | None = None
        self._underruns = 0
        self._holds = 0
        self._cb_count = 0

    def start(self, mic_device: str | int | None = None, out_device: str | int | None = None):
        self._running = True
        self._out_device = out_device
        # A previous start()/session may still hold streams; closing them here
        # keeps orphaned CoreAudio IO threads from firing into freed callbacks.
        self._close_streams()

        def mic_callback(indata, frames, time_info, status):
            if status:
                log(f"mic status: {status}")
            if self._running:
                pcm = (np.clip(indata[:, 0], -1.0, 1.0) * 32767).astype("<i2").tobytes()
                self.mic_queue.put(pcm)

        self._mic_stream = self.sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=FRAME_SAMPLES, device=mic_device,
            callback=mic_callback,
        )
        self._mic_stream.start()
        log(f"audio started: mic={mic_device or 'default'}; output starts after prebuffer")

    def feed_playout(self, pcm: bytes):
        """Queue decoded server audio; start output once enough is buffered."""
        now = time.perf_counter()
        if self._last_arrival is not None:
            self._arrival_gaps.append(now - self._last_arrival)
            if len(self._arrival_gaps) > 45:
                del self._arrival_gaps[: len(self._arrival_gaps) - 45]
        self._last_arrival = now
        self._arrivals += 1
        self.playout_queue.put(pcm)
        if self._running and not self._play_started and self.playout_queue.qsize() >= PLAYOUT_PREBUFFER_FRAMES:
            self._play_started = True
            self._start_playout()

    def _start_playout(self):
        if self._play_stream is not None:
            return
        self._play_stream = self.sd.OutputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=FRAME_SAMPLES, device=self._out_device,
            callback=self._play_callback,
        )
        self._play_stream.start()
        log(f"playout started after {PLAYOUT_PREBUFFER_FRAMES}-frame prebuffer")

    def _play_callback(self, outdata, frames, time_info, status):
        if status:
            log(f"playout status: {status}")
        need = frames * 2
        # Decoded chunks are not block-aligned: sphn emits 2880/3840-sample
        # pieces (opus frames are 20 ms multiples, a 133 ms frame is not), so
        # keep any surplus for the next callback instead of dropping it —
        # dropping it discarded ~1/3 of the audio whenever the server ran
        # faster than realtime and delivered chunks in bursts.
        data = self._carry
        self._carry = b""
        got = 0
        while len(data) < need:
            try:
                chunk = self.playout_queue.get_nowait()
                data += chunk
                self._last_chunk = chunk
                got += 1
            except queue.Empty:
                break
        if got:
            self._underrun_chunks = 0
        if len(data) > need:
            self._carry = data[need:]
            data = data[:need]
        needed = need - len(data)
        self._cb_count += 1
        if needed > 0:
            self._underruns += 1
        if needed > 0 and self._last_chunk and self._underrun_chunks < PLAYOUT_HOLD_CHUNKS:
            # Short underruns: loop a short tail instead of punching silence or
            # repeating a whole 133 ms frame (which reads as a loud stutter)
            self._underrun_chunks += 1
            self._holds += 1
            tail = self._last_chunk[-PLAYOUT_HOLD_SAMPLES * 2:]
            while needed > 0:
                use = min(needed, len(tail))
                data += tail[:use]
                needed -= use
        elif needed > 0:
            data += b"\x00" * needed
        if self._cb_count % STATS_EVERY_CALLBACKS == 0:
            gaps = [g * 1000 for g in self._arrival_gaps]
            gap_txt = f" gap_ms avg={sum(gaps) / len(gaps):.0f} max={max(gaps):.0f}" if gaps else ""
            stats(f"depth={self.playout_queue.qsize()} arrivals={self._arrivals} "
                  f"underrun_callbacks={self._underruns} holds={self._holds}{gap_txt}")
        outdata[:] = np.frombuffer(data[:need], dtype="<i2").reshape(-1, 1).astype("float32") / 32768.0

    def _close_streams(self):
        """Stop+close any live streams and drop stale playout audio.

        sounddevice's stream object owns the libffi callback closure; a stream
        torn down while its CoreAudio IO thread still dispatches faults there,
        so always stop+close and clear the reference in one place.
        """
        for attr in ("_mic_stream", "_play_stream"):
            stream = getattr(self, attr)
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._play_started = False
        self._last_chunk = b""
        self._underrun_chunks = 0
        self._carry = b""
        self._arrivals = 0
        self._arrival_gaps = []
        self._last_arrival = None
        self._underruns = 0
        self._holds = 0
        self._cb_count = 0
        while True:  # drop stale audio from a previous session
            try:
                self.playout_queue.get_nowait()
            except queue.Empty:
                break

    def stop(self):
        self._running = False
        self._close_streams()

    def list_devices(self) -> list[dict]:
        devices = []
        for i, d in enumerate(self.sd.query_devices()):
            devices.append({
                "index": i,
                "name": d["name"],
                "max_input_channels": d["max_input_channels"],
                "max_output_channels": d["max_output_channels"],
                "default_samplerate": d.get("default_samplerate", 0),
            })
        return devices


# ---------------------------------------------------------------------------
# WebSocket client (runs in its own asyncio loop in a background thread)
# ---------------------------------------------------------------------------
class HaruConnection:
    """Manages the WebSocket connection to a Haru server."""

    def __init__(self, server_url: str, on_text=None, on_connected=None, on_disconnected=None):
        self.server_url = server_url.rstrip("/")
        self.on_text = on_text
        self.on_connected = on_connected
        self.on_disconnected = on_disconnected
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ws = None
        self._running = False
        self._ready = threading.Event()

    def start(self, session_id: str, system_prompt: str, reference_audio: bytes | None = None,
              mic_index: int | None = None, language: str = "en", guidance_scale: float | None = None):
        """Start the connection in a background thread."""
        self._thread = threading.Thread(
            target=self._run_loop, args=(session_id, system_prompt, reference_audio, mic_index, language, guidance_scale), daemon=True)
        self._thread.start()
        self._ready.wait(timeout=10)

    def _run_loop(self, session_id: str, system_prompt: str, reference_audio: bytes | None,
                  mic_index: int | None, language: str = "en", guidance_scale: float | None = None):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(
                self._connect_and_run(session_id, system_prompt, reference_audio, mic_index, language, guidance_scale))
        except Exception as e:
            log(f"connection error: {e}")
        finally:
            self._running = False
            self._ready.set()
            if self.on_disconnected:
                self.on_disconnected()

    async def _connect_and_run(self, session_id: str, system_prompt: str, reference_audio: bytes | None,
                               mic_index: int | None = None, language: str = "en", guidance_scale: float | None = None):
        import websockets
        import aiohttp

        async with aiohttp.ClientSession() as http:
            # Upload reference audio first (raw body POST, not multipart)
            ref_id = None
            if reference_audio:
                try:
                    async with http.post(
                        f"{self.server_url}/api/reference_audio",
                        data=reference_audio,
                        headers={"Content-Type": "audio/wav"},
                    ) as resp:
                        data = await resp.json()
                        ref_id = data.get("id")
                        log(f"reference audio uploaded: {ref_id[:8] if ref_id else 'failed'}")
                except Exception as e:
                    log(f"reference upload failed: {e}")

            # The server requires some reference voice; use its built-in default
            # when the user picked none, or record a clip from the microphone.
            if ref_id is None:
                default_id = await self._default_reference_id(http, language)
                if default_id:
                    ref_id = default_id
                    log(f"using server default voice: {default_id}")
                elif mic_index is not None:
                    log("recording 6 s reference from the microphone...")
                    try:
                        wav = await asyncio.to_thread(self._record_reference)
                        async with http.post(
                            f"{self.server_url}/api/reference_audio",
                            data=wav,
                            headers={"Content-Type": "audio/wav"},
                        ) as resp:
                            data = await resp.json()
                            ref_id = data.get("id")
                            log(f"recorded reference uploaded: {ref_id[:8] if ref_id else 'failed'}")
                    except Exception as e:
                        log(f"reference recording failed: {e}")

            # Create the session
            payload = {"system_prompt": system_prompt}
            if ref_id:
                payload["reference_audio_id"] = ref_id
            if guidance_scale is not None:
                payload["guidance_scale"] = guidance_scale
            try:
                async with http.post(f"{self.server_url}/api/session", json=payload) as resp:
                    data = await resp.json()
                    if "id" not in data:
                        detail = data.get("error") if isinstance(data, dict) else str(data)
                        raise RuntimeError(f"session creation failed (HTTP {resp.status}): {detail}")
                    session_id = data["id"]
                    log(f"session created: {session_id[:8]}")
            except Exception as e:
                log(f"failed to create session: {e}")
                raise

        url = f"{self.server_url.replace('http', 'ws')}/api/chat?session_id={session_id}"
        # The aiohttp server never answers protocol-level pings, so the
        # library's default keepalive would close a healthy connection at
        # ~40 s with a 1011 "keepalive ping timeout". Liveness is already
        # covered: our mic frames reset the server's 15 s receive timeout.
        async with websockets.connect(url, max_size=10 * 1024 * 1024,
                                      ping_interval=None) as ws:
            self._ws = ws
            self._running = True
            self._ready.set()
            log(f"connected to {url}")
            if self.on_connected:
                self.on_connected()

            try:
                async for message in ws:
                    if not self._running:
                        break
                    if isinstance(message, bytes) and len(message) > 0:
                        kind = message[0]
                        payload = message[1:]
                        if kind == KIND_HANDSHAKE:
                            log("server handshake received")
                        elif kind == KIND_AUDIO:
                            # Ogg/Opus pages — decode and queue for playback
                            # The caller (GUI) will pull from playout_queue via AudioEngine
                            pcm = self._decode_opus(payload)
                            if pcm and hasattr(self, '_playout_callback'):
                                self._playout_callback(pcm)
                        elif kind == KIND_TEXT:
                            text = payload.decode("utf-8", errors="replace")
                            if self.on_text and text:
                                self.on_text(text)
                        # KIND_PING: ignore (server sends periodically)
            except websockets.exceptions.ConnectionClosed:
                log("connection closed by server")
            finally:
                self._ws = None

    async def _default_reference_id(self, http, language: str = "en") -> str | None:
        """The server's built-in default voice id for ``language``, else any voice it ships."""
        try:
            async with http.get(f"{self.server_url}/api/config") as resp:
                cfg = await resp.json()
            refs = cfg.get("default_references") or {}
            if language in refs:
                return refs[language].get("id")
            lang = cfg.get("default_language") or ""
            if lang in refs:
                return refs[lang].get("id")
            for value in refs.values():
                return value.get("id")
        except Exception as e:
            log(f"default-voice probe failed: {e}")
        return None

    def _record_reference(self, seconds: float = 6.0) -> bytes:
        """Record mono s16le 24 kHz WAV from the microphone, as a voice-clone reference."""
        import sounddevice as sd
        import wave

        chunks: list[np.ndarray] = []

        def callback(indata, _frames, _time, _status):
            chunks.append(indata.copy())

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback):
            time.sleep(seconds)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(b"".join(c.tobytes() for c in chunks))
        return buf.getvalue()

    def _decode_opus(self, pages: bytes) -> bytes | None:
        if not hasattr(self, '_decoder'):
            self._decoder = OpusDecoder()
        return self._decoder.decode(pages)

    async def send_audio_async(self, pcm_bytes: bytes):
        """Send s16le PCM (will be opus-encoded) over the WebSocket."""
        if self._ws and self._running:
            pages = self._encode_opus(pcm_bytes)
            if pages:
                await self._ws.send(bytes([KIND_AUDIO]) + pages)

    def _encode_opus(self, pcm_bytes: bytes) -> bytes | None:
        if not hasattr(self, '_encoder'):
            self._encoder = OpusEncoder()
        return self._encoder.encode(pcm_bytes)

    def send_audio(self, pcm_bytes: bytes):
        """Thread-safe wrapper to send audio from the GUI thread."""
        if self._loop and self._running:
            asyncio.run_coroutine_threadsafe(self.send_audio_async(pcm_bytes), self._loop)

    def stop(self):
        self._running = False
        if self._ws:
            try:
                asyncio.run_coroutine_threadsafe(self._ws.close(), self._loop)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
class HaruApp:
    def __init__(self, root: tk.Tk, server_url: str):
        self.root = root
        self.root.title("Haru Client")
        self.root.geometry("650x550")
        self.server_url = server_url

        self.audio = AudioEngine()
        self.connection: HaruConnection | None = None
        self.connected = False

        # Language: default 中文; the server catalog refines this once fetched
        self.language = "zh"
        self._card_templates: dict = {}
        self._card_presets: dict = {}
        self._lang_labels: dict = {}
        self._preset_entries: list = []

        self._build_ui()
        self.root.after(100, lambda: threading.Thread(target=self._fetch_config, daemon=True).start())

    def _build_ui(self):
        # Server info
        frame_server = ttk.LabelFrame(self.root, text="Server")
        frame_server.pack(fill="x", padx=10, pady=5)
        ttk.Label(frame_server, text=f"URL: {self.server_url}").pack(side="left", padx=5)
        self.status_label = ttk.Label(frame_server, text="Disconnected", foreground="red")
        self.status_label.pack(side="right", padx=5)

        # Settings
        frame_settings = ttk.LabelFrame(self.root, text="Settings")
        frame_settings.pack(fill="x", padx=10, pady=5)

        ttk.Label(frame_settings, text="System prompt:").grid(row=0, column=0, sticky="w", padx=5)
        self.prompt_text = tk.Text(frame_settings, height=3, width=60)
        self.prompt_text.grid(row=3, column=0, columnspan=2, padx=5, pady=2)
        self.prompt_text.insert("1.0", "You are a helpful assistant.")

        self.lang_var = tk.StringVar()
        self.lang_combo = ttk.Combobox(frame_settings, textvariable=self.lang_var, width=16, state="readonly")
        self.lang_combo.grid(row=0, column=1, padx=5, pady=2, sticky="e")
        self.lang_combo.bind("<<ComboboxSelected>>", self._on_language_change)

        ttk.Label(frame_settings, text="Prompt preset:").grid(row=1, column=0, sticky="w", padx=5)
        self.preset_var = tk.StringVar()
        self.preset_combo = ttk.Combobox(frame_settings, textvariable=self.preset_var, width=30, state="readonly")
        self.preset_combo.grid(row=1, column=1, padx=5, pady=2, sticky="e")
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_change)

        ttk.Label(frame_settings, text="Guidance (voice adherence):").grid(row=2, column=0, sticky="w", padx=5)
        frame_guid = ttk.Frame(frame_settings)
        frame_guid.grid(row=2, column=1, padx=5, pady=2, sticky="e")
        self.guidance_var = tk.DoubleVar(value=1.7)
        ttk.Scale(frame_guid, from_=1.0, to=2.0, variable=self.guidance_var,
                  orient="horizontal", length=140, command=self._on_guidance_change).pack(side="left")
        self.guidance_label = ttk.Label(frame_guid, text="1.7", width=4)
        self.guidance_label.pack(side="left", padx=5)

        ttk.Label(frame_settings, text="Reference audio (voice clone, optional):").grid(row=4, column=0, sticky="w", padx=5, pady=(5, 0))
        frame_ref = ttk.Frame(frame_settings)
        frame_ref.grid(row=5, column=0, columnspan=2, padx=5, pady=2)
        self.ref_path = tk.StringVar()
        ttk.Entry(frame_ref, textvariable=self.ref_path, width=45).pack(side="left")
        ttk.Button(frame_ref, text="Browse...", command=self._browse_reference).pack(side="left", padx=5)

        # Audio devices
        frame_audio = ttk.LabelFrame(self.root, text="Audio Devices")
        frame_audio.pack(fill="x", padx=10, pady=5)

        ttk.Label(frame_audio, text="Microphone:").grid(row=0, column=0, sticky="w", padx=5)
        self.mic_var = tk.StringVar()
        self.mic_combo = ttk.Combobox(frame_audio, textvariable=self.mic_var, width=50, state="readonly")
        self.mic_combo.grid(row=0, column=1, padx=5, pady=2)

        ttk.Label(frame_audio, text="Output (speakers / virtual card):").grid(row=1, column=0, sticky="w", padx=5)
        self.out_var = tk.StringVar()
        self.out_combo = ttk.Combobox(frame_audio, textvariable=self.out_var, width=50, state="readonly")
        self.out_combo.grid(row=1, column=1, padx=5, pady=2)

        # Virtual sound card hint
        hint_text = "💡 For OBS capture: install BlackHole (macOS) or VB-Cable (Windows), then select it as Output."
        ttk.Label(frame_audio, text=hint_text, foreground="gray", font=("TkDefaultFont", 8)).grid(
            row=2, column=0, columnspan=2, sticky="w", padx=5
        )
        ttk.Button(frame_audio, text="Set up virtual output...", command=self._setup_virtual_output).grid(
            row=3, column=0, columnspan=2, sticky="w", padx=5, pady=(0, 4)
        )

        self._refresh_devices()
        # Offer to install a virtual sound card if none is present
        self.root.after(300, self._offer_virtual_output)

        # Controls
        frame_controls = ttk.Frame(self.root)
        frame_controls.pack(fill="x", padx=10, pady=5)

        self.connect_btn = ttk.Button(frame_controls, text="Connect", command=self._toggle_connection)
        self.connect_btn.pack(side="left", padx=5)

        ttk.Button(frame_controls, text="New session", command=self._new_session).pack(side="left", padx=5)

        ttk.Button(frame_controls, text="Refresh Devices", command=self._refresh_devices).pack(side="left", padx=5)

        # Transcript
        frame_transcript = ttk.LabelFrame(self.root, text="Transcript")
        frame_transcript.pack(fill="both", expand=True, padx=10, pady=5)
        self.transcript_text = tk.Text(frame_transcript, height=12, state="disabled", wrap="word")
        scrollbar = ttk.Scrollbar(frame_transcript, command=self.transcript_text.yview)
        self.transcript_text.configure(yscrollcommand=scrollbar.set)
        self.transcript_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _fetch_config(self):
        """Pull the server's language/preset catalog so prompts can be rendered per language."""
        try:
            with urlopen(f"{self.server_url}/api/config", timeout=10) as resp:
                cfg = json.loads(resp.read())
        except Exception as e:
            log(f"server config unavailable: {e}")
            return
        langs = cfg.get("languages") or []
        codes = [entry["code"] for entry in langs]
        if not codes:
            return
        labels = {entry["code"]: entry.get("label", entry["code"]) for entry in langs}
        pick = "zh" if "zh" in codes else (
            cfg.get("default_language") if cfg.get("default_language") in codes else codes[0])
        log(f"server languages: {', '.join(codes)}; default prompt language: {pick}")

        def apply():
            self._card_templates = cfg.get("card_templates") or {}
            self._card_presets = cfg.get("card_presets") or {}
            self._lang_labels = labels
            self.lang_combo["values"] = [f"{c}: {labels[c]}" for c in codes]
            self.language = pick
            self.lang_var.set(f"{pick}: {labels[pick]}")
            untouched = self.prompt_text.get("1.0", "end").strip() in ("", "You are a helpful assistant.")
            self._refresh_presets(pick, render=untouched)
        self.root.after(0, apply)

    def _preset_label(self, entry: dict) -> str:
        """Dropdown label for a preset: its id plus a taste of the persona."""
        pid = str(entry.get("id") or "preset")
        persona = str((entry.get("card") or {}).get("persona") or "")
        excerpt = persona.split("\n")[0].split("。")[0].strip()[:24]
        return f"{pid} — {excerpt}…" if excerpt else pid

    def _refresh_presets(self, lang: str, render: bool = True):
        """Repopulate the preset dropdown for ``lang`` and select its first entry."""
        presets = self._card_presets.get(lang) or []
        self._preset_entries = presets
        self.preset_combo["values"] = [self._preset_label(p) for p in presets] or ["No presets"]
        if presets:
            self.preset_combo.current(0)
            if render:
                self._render_prompt(lang, 0)
        else:
            self.preset_var.set("")

    def _render_prompt(self, lang: str, preset_index: int = 0) -> bool:
        """Overwrite the prompt box with persona-card preset ``preset_index`` for ``lang``."""
        template = self._card_templates.get(lang)
        presets = self._card_presets.get(lang) or []
        if not template or not presets or preset_index >= len(presets):
            return False
        entry = presets[preset_index]
        text = render_card_prompt(entry.get("card") or {}, template)
        self.prompt_text.delete("1.0", "end")
        self.prompt_text.insert("1.0", text)
        log(f"prompt rendered from the {lang} persona preset '{entry.get('id', preset_index)}'")
        return True

    def _on_language_change(self, _event=None):
        code = self.lang_var.get().split(":", 1)[0].strip()
        if not code or code == self.language:
            return
        self.language = code
        self._refresh_presets(code)
        self._restart_if_live()

    def _on_guidance_change(self, value):
        self.guidance_label.config(text=f"{float(value):.1f}")

    def _on_preset_change(self, _event=None):
        idx = self.preset_combo.current()
        if 0 <= idx < len(self._preset_entries):
            if self._render_prompt(self.language, idx):
                self._restart_if_live()

    def _refresh_devices(self):
        devices = self.audio.list_devices()
        mics = [f"{d['index']}: {d['name']}" for d in devices if d["max_input_channels"] > 0]
        outs = [f"{d['index']}: {d['name']}" for d in devices if d["max_output_channels"] > 0]
        self.mic_combo["values"] = mics or ["No microphone found"]
        self.out_combo["values"] = outs or ["No output device found"]
        if mics:
            self.mic_var.set(mics[0])
        if outs:
            # Prefer virtual cards if available
            virtual = [o for o in outs if any(kw in o.lower() for kw in ["blackhole", "vb-cable", "cable", "virtual"])]
            self.out_var.set(virtual[0] if virtual else outs[0])

    def _has_virtual_output(self) -> bool:
        return any(
            d["max_output_channels"] > 0
            and any(kw in d["name"].lower() for kw in VIRTUAL_OUTPUT_KEYWORDS)
            for d in self.audio.list_devices()
        )

    def _offer_virtual_output(self):
        """Ask (once, at startup) whether to install a virtual sound card."""
        if self._has_virtual_output():
            return
        if sys.platform == "darwin":
            if messagebox.askyesno(
                "Virtual sound card",
                "No virtual sound card found.\n\n"
                "For OBS capture, install BlackHole 2ch (free, ~2 MB).\n"
                "Install it now?",
            ):
                self._setup_virtual_output()
        elif sys.platform == "win32":
            if messagebox.askyesno(
                "Virtual sound card",
                "No virtual sound card found.\n\n"
                "For OBS capture, install VB-Cable (free).\n"
                "Open the download page?",
            ):
                webbrowser.open(VBCABLE_URL)
                messagebox.showinfo(
                    "VB-Cable",
                    "Run VBCABLE_Setup.exe as administrator,\n"
                    "then click 'Refresh Devices' here.",
                )
        else:
            messagebox.showinfo(
                "Virtual sound card",
                "On Linux, create a null sink, e.g.:\n"
                "pactl load-module module-null-sink sink_name=haru_out\n"
                "Then select it as Output.",
            )

    def _setup_virtual_output(self):
        """Install or open a virtual sound card for the current platform."""
        if sys.platform != "darwin":
            self._offer_virtual_output()
            return
        dest = os.path.join(tempfile.gettempdir(), "BlackHole2ch.pkg")

        def download_and_open():
            try:
                # existential.audio rejects urllib's default User-Agent (HTTP 406)
                req = Request(BLACKHOLE_PKG_URL, headers={"User-Agent": "HaruClient/1.0"})
                with urlopen(req) as resp, open(dest, "wb") as fh:
                    shutil.copyfileobj(resp, fh)
            except Exception as exc:
                msg = (
                    f"Could not download BlackHole 2ch:\n{exc}\n\n"
                    "Download manually from https://existential.audio/blackhole/"
                )
                self.root.after(0, lambda: messagebox.showerror("Download failed", msg))
                return

            def finish():
                subprocess.run(["open", dest])
                messagebox.showinfo(
                    "BlackHole Installer",
                    "The installer window should have opened.\n"
                    "Click through it (you'll be asked for your password),\n"
                    "then click 'Refresh Devices' here.",
                )
                self._refresh_devices()
            self.root.after(0, finish)

        threading.Thread(target=download_and_open, daemon=True).start()

    def _browse_reference(self):
        path = filedialog.askopenfilename(
            title="Select reference audio",
            filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg"), ("All files", "*.*")],
        )
        if path:
            self.ref_path.set(path)

    def _toggle_connection(self):
        if not self.connected:
            self._connect()
        else:
            self._disconnect()

    def _restart_if_live(self):
        """The system prompt, language and guidance are sent once when a session
        is created, so changing them in the UI must restart a live session to
        take effect. An idle UI keeps the new text for the next Connect."""
        if self.connected or self.connection is not None:
            self._new_session()

    def _new_session(self):
        """Drop the current session (if any) and start a fresh one with the
        settings currently shown in the UI."""
        if self.connected or self.connection is not None:
            self._disconnect()
        self._connect()

    def _connect(self):
        if self.connected or self.connection is not None:
            log("connect ignored: session already live")
            return
        try:
            # Parse device index from combo
            mic_str = self.mic_var.get()
            out_str = self.out_var.get()
            mic_idx = int(mic_str.split(":")[0]) if ":" in mic_str else None
            out_idx = int(out_str.split(":")[0]) if ":" in out_str else None

            devices = self.audio.list_devices()
            mic_name = devices[mic_idx]["name"] if mic_idx is not None and mic_idx < len(devices) else None
            out_name = devices[out_idx]["name"] if out_idx is not None and out_idx < len(devices) else None

            # Start audio
            self.audio.start(mic_device=mic_name, out_device=out_name)

            # Connect WebSocket
            import uuid
            session_id = str(uuid.uuid4())
            prompt = self.prompt_text.get("1.0", "end").strip()

            ref_audio = None
            if self.ref_path.get() and Path(self.ref_path.get()).exists():
                ref_audio = Path(self.ref_path.get()).read_bytes()

            conn = HaruConnection(
                self.server_url,
                on_text=self._on_text,
                on_connected=self._on_connected,
                on_disconnected=lambda: self._on_disconnected(conn),
            )
            self.connection = conn

            # Hook up playout: decoded audio goes through the prebuffered jitter queue
            conn._playout_callback = lambda pcm: self.audio.feed_playout(pcm)

            conn.start(session_id, prompt, ref_audio, mic_index=mic_idx, language=self.language,
                       guidance_scale=self.guidance_var.get())

            # Set the flag before starting the sender thread: _mic_sender loops
            # on `while self.connected`, so a thread that starts while it is
            # still False would exit immediately — the server would then close
            # the session after 15 s of apparent silence.
            self.connected = True
            self.connect_btn.config(text="Disconnect")

            # Start sending mic audio in a background thread
            threading.Thread(target=self._mic_sender, daemon=True).start()

        except Exception as e:
            messagebox.showerror("Connection Error", str(e))
            log(f"connection failed: {e}")

    def _disconnect(self):
        conn = self.connection
        self.connection = None
        self.connected = False
        self.connect_btn.config(text="Connect")
        self.status_label.config(text="Disconnected", foreground="red")
        if conn:
            conn.stop()
            thread = conn._thread
            if thread and thread.is_alive():
                # Let the ws loop finish decoding before tearing audio down,
                # so no in-flight feed races the stream close.
                thread.join(timeout=2.0)
        self.audio.stop()

    def _on_connected(self):
        self.root.after(0, lambda: self.status_label.config(text="Connected", foreground="green"))

    def _on_disconnected(self, conn=None):
        if conn is not None and self.connection is not conn:
            return  # a newer connection already superseded this one
        self.connection = None
        self.connected = False
        self.root.after(0, lambda: self.status_label.config(text="Disconnected", foreground="red"))
        self.root.after(0, lambda: self.connect_btn.config(text="Connect"))
        self.connected = False

    def _on_text(self, text: str):
        def update():
            self.transcript_text.configure(state="normal")
            self.transcript_text.insert("end", text)
            self.transcript_text.see("end")
            self.transcript_text.configure(state="disabled")
        self.root.after(0, update)

    def _mic_sender(self):
        """Read from mic queue and send over WebSocket (opus-encoded)."""
        while self.connected:
            try:
                pcm = self.audio.mic_queue.get(timeout=0.1)
                if self.connection:
                    self.connection.send_audio(pcm)
            except queue.Empty:
                continue
            except Exception as e:
                log(f"mic sender error: {e}")
                break


# ---------------------------------------------------------------------------
def main():
    import faulthandler
    faulthandler.enable()  # dump Python-level stacks on a fatal signal
    parser = argparse.ArgumentParser(description="Haru Client — connect to a remote Haru server")
    parser.add_argument("--server", default="http://localhost:8998", help="Haru server URL (default: http://localhost:8998)")
    args = parser.parse_args()

    root = tk.Tk()
    app = HaruApp(root, args.server)
    root.mainloop()


if __name__ == "__main__":
    main()