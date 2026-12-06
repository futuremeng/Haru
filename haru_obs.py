#!/usr/bin/env python3
"""Haru-122B OBS bridge: a full-duplex conversation as an OBS-ready pipeline.

    mic (Pulse/PipeWire default source)
      -> this daemon (model in-process, haru_llama GGUF backend)
      -> virtual sink "haru_out"  (created automatically if missing)
      -> OBS "Audio Input Capture": Monitor of HaruAI_Output

Subtitles: the rolling transcript is written atomically to --subtitle-file;
an OBS Text (GDI+) source can read it, or `tail -f` it. The model's voice is
also mirrored to a raw s16le file (--output-wav) for debugging.

Alternatives when PulseAudio/PipeWire is not available:
    --simulate-mic user.wav          loop a wav as the microphone (testing)
    --input-cmd "ffmpeg ..."         raw s16le mono 24k on stdout as mic input

The model runs in this process; stop haru-llama-server first, both GPUs are
otherwise full.

    python haru_obs.py --voice voice.wav --card-file card.txt
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000
SINK_NAME = "haru_out"


def ensure_null_sink(make_default: bool = True) -> bool:
    """Create the PipeWire/PulseAudio null sink "haru_out" if it is missing.

    With ``make_default`` it also becomes the system default sink, so a plain
    ``ffmpeg -f alsa default`` playback lands on it and OBS can capture its
    monitor (``haru_out.monitor``) as an audio source. Remember to switch the
    default back when done if you want your own speakers to keep working.
    """
    try:
        import pulsectl
    except ImportError:
        return False
    with pulsectl.Pulse("haru-obs-setup") as pulse:
        sink = next((s for s in pulse.sink_list() if s.name == SINK_NAME), None)
        if sink is None:
            try:
                pulse.module_load(
                    "module-null-sink",
                    [f"sink_name={SINK_NAME}", "sink_properties=device.description=HaruAI_Output"],
                )
                import time as _t
                _t.sleep(0.5)
                sink = next((s for s in pulse.sink_list() if s.name == SINK_NAME), None)
            except Exception as exc:  # pragma: no cover
                print(f"[haru-obs] could not create null sink: {exc}", file=sys.stderr)
                return False
        if sink is not None and make_default:
            try:
                pulse.sink_default_set(sink.name)
            except Exception as exc:  # pragma: no cover
                print(f"[haru-obs] could not set default sink: {exc}", file=sys.stderr)
        return sink is not None


# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="haru-obs", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--voice", type=Path, help="reference clip of the model's voice (3-180 s)")
    p.add_argument("--card", default="", help="character card text (system prompt)")
    p.add_argument("--card-file", type=Path, help="read the character card from a file")
    p.add_argument("--guidance-scale", type=float, default=1.5)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=25)
    p.add_argument("--speak-first", action="store_true", help="the model opens the conversation")
    p.add_argument("--input-source", default=None, help="Pulse source name for the mic (default: system default)")
    p.add_argument("--simulate-mic", type=Path, help="loop this wav as the microphone instead of a real input")
    p.add_argument("--input-cmd", default=None, help='command producing raw s16le mono 24k on stdout as mic (overrides pulse)')
    p.add_argument("--no-pulse-output", action="store_true", help="do not play to the null sink (file/subtitles only)")
    p.add_argument("--output-wav", type=Path, default=Path("/tmp/haru_out.pcm"),
                   help="mirror of the model's voice as raw s16le mono 24 kHz")
    p.add_argument("--subtitle-file", type=Path, default=Path("/tmp/haru_subtitle.txt"))
    p.add_argument("--transcript", type=Path, help="append one JSON line per frame here as well")
    p.add_argument("--max-minutes", type=float, default=60.0)
    p.add_argument("--threads", type=int, help="CPU threads for the experts (default: all)")
    p.add_argument("--codec-backend", choices=("torch", "triton", "auto"), default="torch",
                   help="triton was measured ~5x slower than torch on this Ampere machine; keep torch")
    p.add_argument("--gpu-expert-layers", type=int, default=18,
                   help="layers whose routed experts go to the GPU (default: 18, needs both GPUs)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from haru.audio import load_audio, prepare_reference
    from haru.session import DuplexConfig, DuplexSession
    from haru_llama.model import load_model

    print("[haru-obs] loading model ...", flush=True)
    t0 = time.time()
    model = load_model(threads=args.threads, gpu_expert_layers=args.gpu_expert_layers)
    frame_samples = int(model.config.frame_samples)
    print(f"[haru-obs] loaded in {time.time() - t0:.1f} s; frame = {frame_samples} samples "
          f"({frame_samples / SAMPLE_RATE * 1000:.0f} ms)", flush=True)

    card = args.card
    if args.card_file:
        card = args.card_file.read_text(encoding="utf-8").strip()
    reference = prepare_reference(load_audio(args.voice)) if args.voice else None

    config = DuplexConfig(
        guidance_scale=args.guidance_scale,
        temperature=args.temperature,
        top_k=args.top_k,
        speak_first=args.speak_first,
        max_frames=int(args.max_minutes * 60 * SAMPLE_RATE // frame_samples),
        codec_backend=args.codec_backend,
    )
    session = DuplexSession(model, card, reference, config)

    stop = threading.Event()

    def handle_signal(signum, _frame):
        stop.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    # --- output: pulse null sink + raw pcm mirror ----------------------------
    out_path = args.output_wav
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    out_fd = open(out_path, "wb", buffering=0)

    # Output to the null sink via an ffmpeg child (libpulse-simple is not
    # usable against pipewire-pulse here); ffmpeg's ALSA "default" follows the
    # system default sink, which ensure_null_sink() points at haru_out.
    out_proc = None
    if not args.no_pulse_output and ensure_null_sink():
        try:
            out_proc = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error",
                 "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0",
                 "-f", "alsa", "default"],
                stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
            # fail fast if ffmpeg cannot start playback (e.g. no ALSA device)
            time.sleep(0.5)
            if out_proc.poll() is not None:
                raise RuntimeError(f"ffmpeg exited early with code {out_proc.returncode}")
            print(f"[haru-obs] playing to sink '{SINK_NAME}' — in OBS add an "
                  f"'Audio Input Capture' source: Monitor of HaruAI_Output", flush=True)
        except Exception as exc:
            print(f"[haru-obs] playback unavailable ({exc}); file output only", flush=True)
            out_proc = None

    # --- subtitles ------------------------------------------------------------
    subtitle_path = args.subtitle_file
    recent: list[str] = []

    def write_subtitle(text: str) -> None:
        recent.append(text)
        body = "".join(recent)[-600:].strip()
        tmp = subtitle_path.with_suffix(".tmp")
        tmp.write_text(body, encoding="utf-8")
        os.replace(tmp, subtitle_path)

    # --- input ------------------------------------------------------------------
    mic_proc = None
    if args.simulate_mic:
        user = load_audio(args.simulate_mic)
        count = max(1, -(-len(user) // frame_samples))
        user = np.pad(user, (0, count * frame_samples - len(user)))

        def mic_frames():
            for i in range(count):
                if stop.is_set():
                    return
                yield user[i * frame_samples:(i + 1) * frame_samples]
            silence = np.zeros(frame_samples, dtype=np.float32)
            while not stop.is_set():
                yield silence
    elif args.input_cmd:
        def mic_frames():
            nonlocal mic_proc
            mic_proc = subprocess.Popen(args.input_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            chunk = frame_samples * 2
            try:
                while not stop.is_set():
                    data = mic_proc.stdout.read(chunk)
                    if len(data) < chunk:
                        break
                    yield np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
            finally:
                mic_proc.terminate()
    else:
        # Capture through ffmpeg's ALSA "default" (the system default source).
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error",
               "-f", "alsa"]
        if args.input_source:
            cmd += ["-cd", args.input_source]
        cmd += ["-i", "default", "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "pipe:1"]

        def mic_frames():
            nonlocal mic_proc
            mic_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            chunk = frame_samples * 2
            try:
                while not stop.is_set():
                    data = mic_proc.stdout.read(chunk)
                    if len(data) < chunk:
                        break
                    yield np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
            finally:
                mic_proc.terminate()

    # --- main loop ----------------------------------------------------------------
    transcript = args.transcript.open("a", encoding="utf-8") if args.transcript else None
    frame_iter = mic_frames()
    first = session.start()
    index = 0
    last_t = time.time()
    t_start = time.time()
    print("[haru-obs] running. Ctrl-C to stop.", flush=True)

    def emit(frame) -> None:
        nonlocal index, last_t
        pcm = (np.clip(frame.audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        out_fd.write(pcm)
        if out_proc is not None and out_proc.stdin is not None:
            try:
                out_proc.stdin.write(pcm)
            except (BrokenPipeError, OSError):
                pass
        if frame.text:
            write_subtitle(frame.text)
        if transcript is not None and frame.text:
            transcript.write(json.dumps(
                {"frame": frame.index, "time": round(time.time() - t_start, 3), "text": frame.text},
                ensure_ascii=False) + "\n")
            transcript.flush()
        index += 1
        if index % 20 == 0:
            now = time.time()
            rate = (now - last_t) / 20 * 1000
            last_t = now
            print(f"[haru-obs] frame {index}: {rate:.0f} ms/frame (avg {(now - t_start) / index * 1000:.0f} ms)", flush=True)

    try:
        emit(first)
        for user_frame in frame_iter:
            if stop.is_set():
                break
            emit(session.step(user_frame))
    except KeyboardInterrupt:
        pass
    finally:
        if transcript is not None:
            transcript.close()
        out_fd.close()
        print(f"[haru-obs] stopped after {index} frames", flush=True)


if __name__ == "__main__":
    if Path.cwd().joinpath("haru_llama").is_dir() and Path.cwd().joinpath("pyproject.toml").exists():
        os.chdir(tempfile.gettempdir())
    main()