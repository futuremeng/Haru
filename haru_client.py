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
"""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import struct
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog, messagebox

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


def log(msg: str):
    print(f"[haru-client] {msg}", flush=True)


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

    def start(self, mic_device: str | int | None = None, out_device: str | int | None = None):
        self._running = True

        def mic_callback(indata, frames, time_info, status):
            if status:
                log(f"mic status: {status}")
            if self._running:
                pcm = (np.clip(indata[:, 0], -1.0, 1.0) * 32767).astype("<i2").tobytes()
                self.mic_queue.put(pcm)

        def play_callback(outdata, frames, time_info, status):
            if status:
                log(f"playout status: {status}")
            data = b""
            while len(data) < frames * 2:
                try:
                    chunk = self.playout_queue.get_nowait()
                    data += chunk
                except queue.Empty:
                    break
            needed = frames * 2 - len(data)
            if needed > 0:
                data += b"\x00" * needed
            outdata[:] = np.frombuffer(data[:frames * 2], dtype="<i2").reshape(-1, 1).astype("float32") / 32768.0

        self._mic_stream = self.sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=FRAME_SAMPLES, device=mic_device,
            callback=mic_callback,
        )
        self._play_stream = self.sd.OutputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=FRAME_SAMPLES, device=out_device,
            callback=play_callback,
        )
        self._mic_stream.start()
        self._play_stream.start()
        log(f"audio started: mic={mic_device or 'default'}, out={out_device or 'default'}")

    def stop(self):
        self._running = False
        if self._mic_stream:
            try:
                self._mic_stream.stop()
                self._mic_stream.close()
            except Exception:
                pass
        if self._play_stream:
            try:
                self._play_stream.stop()
                self._play_stream.close()
            except Exception:
                pass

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

    def start(self, session_id: str, system_prompt: str, reference_audio: bytes | None = None):
        """Start the connection in a background thread."""
        self._thread = threading.Thread(target=self._run_loop, args=(session_id, system_prompt, reference_audio), daemon=True)
        self._thread.start()
        self._ready.wait(timeout=10)

    def _run_loop(self, session_id: str, system_prompt: str, reference_audio: bytes | None):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._connect_and_run(session_id, system_prompt, reference_audio))
        except Exception as e:
            log(f"connection error: {e}")
        finally:
            self._running = False
            self._ready.set()
            if self.on_disconnected:
                self.on_disconnected()

    async def _connect_and_run(self, session_id: str, system_prompt: str, reference_audio: bytes | None):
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

            # Create the session
            payload = {"system_prompt": system_prompt}
            if ref_id:
                payload["reference_audio_id"] = ref_id
            try:
                async with http.post(f"{self.server_url}/api/session", json=payload) as resp:
                    data = await resp.json()
                    session_id = data.get("id", session_id)
                    log(f"session created: {session_id[:8]}")
            except Exception as e:
                log(f"failed to create session: {e}")
                raise

        url = f"{self.server_url.replace('http', 'ws')}/api/chat?session_id={session_id}"
        async with websockets.connect(url, max_size=10 * 1024 * 1024) as ws:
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

        self._build_ui()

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
        self.prompt_text.grid(row=1, column=0, columnspan=2, padx=5, pady=2)
        self.prompt_text.insert("1.0", "You are a helpful assistant.")

        ttk.Label(frame_settings, text="Reference audio (voice clone, optional):").grid(row=2, column=0, sticky="w", padx=5, pady=(5, 0))
        frame_ref = ttk.Frame(frame_settings)
        frame_ref.grid(row=3, column=0, columnspan=2, padx=5, pady=2)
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

        self._refresh_devices()

        # Controls
        frame_controls = ttk.Frame(self.root)
        frame_controls.pack(fill="x", padx=10, pady=5)

        self.connect_btn = ttk.Button(frame_controls, text="Connect", command=self._toggle_connection)
        self.connect_btn.pack(side="left", padx=5)

        ttk.Button(frame_controls, text="Refresh Devices", command=self._refresh_devices).pack(side="left", padx=5)

        # Transcript
        frame_transcript = ttk.LabelFrame(self.root, text="Transcript")
        frame_transcript.pack(fill="both", expand=True, padx=10, pady=5)
        self.transcript_text = tk.Text(frame_transcript, height=12, state="disabled", wrap="word")
        scrollbar = ttk.Scrollbar(frame_transcript, command=self.transcript_text.yview)
        self.transcript_text.configure(yscrollcommand=scrollbar.set)
        self.transcript_text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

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

    def _connect(self):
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

            self.connection = HaruConnection(
                self.server_url,
                on_text=self._on_text,
                on_connected=self._on_connected,
                on_disconnected=self._on_disconnected,
            )

            # Hook up playout: decoded audio goes to the AudioEngine queue
            self.connection._playout_callback = lambda pcm: self.audio.playout_queue.put(pcm)

            self.connection.start(session_id, prompt, ref_audio)

            # Start sending mic audio in a background thread
            threading.Thread(target=self._mic_sender, daemon=True).start()

            self.connect_btn.config(text="Disconnect")
            self.connected = True

        except Exception as e:
            messagebox.showerror("Connection Error", str(e))
            log(f"connection failed: {e}")

    def _disconnect(self):
        if self.connection:
            self.connection.stop()
            self.connection = None
        self.audio.stop()
        self.connect_btn.config(text="Connect")
        self.connected = False
        self.status_label.config(text="Disconnected", foreground="red")

    def _on_connected(self):
        self.root.after(0, lambda: self.status_label.config(text="Connected", foreground="green"))

    def _on_disconnected(self):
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
    parser = argparse.ArgumentParser(description="Haru Client — connect to a remote Haru server")
    parser.add_argument("--server", default="http://localhost:8998", help="Haru server URL (default: http://localhost:8998)")
    args = parser.parse_args()

    root = tk.Tk()
    app = HaruApp(root, args.server)
    root.mainloop()


if __name__ == "__main__":
    main()