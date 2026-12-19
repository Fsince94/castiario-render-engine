#!/usr/bin/env python3
"""Headless CPU zero-shot voice cloning pipeline (Qwen3-TTS & Fish Audio S2 Pro).

Designed to run inside GitHub Actions (standard 4 vCPU / 16 GB RAM runners,
$0/month) with private payloads transferred strictly through Cloudflare R2.

Supported engines::

    qwen3-0.6b   Qwen/Qwen3-TTS-12Hz-0.6B-Base (Apache 2.0, CPU PyTorch)
    qwen3-1.7b   Qwen/Qwen3-TTS-12Hz-1.7B-Base (Apache 2.0, CPU PyTorch)
    fish-s2-pro  Fish Audio S2 Pro via native C++ s2.cpp + Q4_K_M GGUF
                 (Fish Audio Research License — non-commercial)

Expected input layout::

    <voice-dir>/
      dialogue.json      {"module": "...", "lines": [{"id": "L01", "scene": "...", "text": "...", "pause_ms": 260}]}
      ref.wav            Clean 3-10 s studio speaker reference audio
      ref.txt            Exact verbatim transcript of ref.wav

Outputs written to ``<out-dir>``::

    voiceover.mp3        48 kHz stereo 192k master voiceover
    timeline.json        Sample-exact line timestamps drop-in compatible with RAEA/HyperFrames
    lines/<id>.mp3       Individual normalized line clips
    qa-report.json       Sanitized PASS/FAIL report (duration, line count, silence check)
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ENGINE_QWEN_06B = "qwen3-0.6b"
ENGINE_QWEN_17B = "qwen3-1.7b"
ENGINE_FISH_S2 = "fish-s2-pro"
ENGINE_ZONOS3_MINI = "zonos3-mini"
ENGINE_AUDIO8 = "audio8-realistic-air"
ENGINE_VOXCPM2 = "voxcpm2"
VALID_ENGINES = (
    ENGINE_QWEN_06B,
    ENGINE_QWEN_17B,
    ENGINE_FISH_S2,
    ENGINE_ZONOS3_MINI,
    ENGINE_AUDIO8,
    ENGINE_VOXCPM2,
)

ENGINE_DEFAULT_MODELS: dict[str, str] = {
    ENGINE_QWEN_06B: "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    ENGINE_QWEN_17B: "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
    ENGINE_FISH_S2: "rodrigomt/s2-pro-gguf/s2-pro-q4_k_m.gguf",
    ENGINE_ZONOS3_MINI: "Zyphra/ZONOS3-Mini-hf",
    ENGINE_AUDIO8: "Edge0/Audio8-TTS-Realistic-Air",
    ENGINE_VOXCPM2: "openbmb/VoxCPM2",
}
ENGINE_LABELS: dict[str, str] = {
    ENGINE_QWEN_06B: "Qwen3-TTS 0.6B",
    ENGINE_QWEN_17B: "Qwen3-TTS 1.7B",
    ENGINE_FISH_S2: "Fish Audio S2 Pro (s2.cpp Q4_K_M)",
    ENGINE_ZONOS3_MINI: "ZONOS3-Mini (Zyphra, Apache 2.0)",
    ENGINE_AUDIO8: "Audio8-TTS Realistic Air (Apache 2.0)",
    ENGINE_VOXCPM2: "VoxCPM2 (OpenBMB, Apache 2.0)",
}

ZONOS3_LANGUAGE_ALIASES: dict[str, str] = {
    "spanish": "es",
    "es": "es",
    "es-mx": "es",
    "es-es": "es",
    "english": "en_us",
    "en": "en_us",
    "en-us": "en_us",
    "en-gb": "en_gb",
    "french": "fr_fr",
    "fr": "fr_fr",
    "fr-fr": "fr_fr",
    "german": "de",
    "de": "de",
    "italian": "it",
    "it": "it",
    "portuguese": "pt_br",
    "pt": "pt_br",
    "pt-br": "pt_br",
}


def zonos3_language_code(language: str) -> str:
    """Map generic/BCP-47 language names to ZONOS3-Mini request codes (e.g. Spanish -> es)."""
    norm = (language or "es").strip().lower().replace("_", "-")
    if norm in ZONOS3_LANGUAGE_ALIASES:
        return ZONOS3_LANGUAGE_ALIASES[norm]
    return norm.replace("-", "_")

DEFAULT_ENGINE = ENGINE_QWEN_06B
DEFAULT_MODEL_ID = ENGINE_DEFAULT_MODELS[ENGINE_QWEN_06B]
DEFAULT_LANGUAGE = "Spanish"
TARGET_SR = 48000
TARGET_CHANNELS = 2
TARGET_BITRATE = "192k"
DEFAULT_PAUSE_MS = 260
S2_VOICE_PROFILE_ID = "castiario-ref"
S2_SERVER_STARTUP_TIMEOUT_S = 180.0
S2_LINE_HTTP_TIMEOUT_S = 1800.0


class VoiceCloneError(RuntimeError):
    """Raised when voice synthesis or audio post-processing fails."""


def resolve_engine_and_model(engine: str = DEFAULT_ENGINE, model_id: str = "") -> tuple[str, str]:
    """Normalize (tts_engine, model_id) with backward compatibility for legacy model-only callers."""
    clean_engine = (engine or DEFAULT_ENGINE).strip()
    clean_model = (model_id or "").strip()
    if clean_engine not in VALID_ENGINES:
        raise VoiceCloneError(
            f"unsupported tts engine {clean_engine!r}; expected one of {', '.join(VALID_ENGINES)}"
        )
    if not clean_model:
        clean_model = ENGINE_DEFAULT_MODELS[clean_engine]
    elif clean_engine == ENGINE_QWEN_06B and "1.7B" in clean_model:
        clean_engine = ENGINE_QWEN_17B
    return clean_engine, clean_model


def probe_duration_s(media_path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(proc.stdout.strip())


def run_ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise VoiceCloneError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()}")


def normalize_line_to_pcm_wav(raw_wav: Path, clean_wav: Path, mp3_out: Path) -> float:
    """Normalize speech loudness (-16 LUFS), trim trailing dead air, write 48 kHz stereo WAV + MP3."""
    af = (
        "highpass=f=70,"
        "silenceremove=start_periods=1:start_silence=0.05:start_threshold=-48dB,"
        "areverse,"
        "silenceremove=start_periods=1:start_silence=0.08:start_threshold=-48dB,"
        "areverse,"
        "loudnorm=I=-16:TP=-1.5:LRA=9"
    )
    run_ffmpeg([
        "-i", str(raw_wav),
        "-af", af,
        "-ar", str(TARGET_SR),
        "-ac", str(TARGET_CHANNELS),
        "-c:a", "pcm_s16le",
        str(clean_wav),
    ])
    dur = probe_duration_s(clean_wav)
    if dur < 0.25:
        raise VoiceCloneError(f"synthesized line {raw_wav.name} too short ({dur:.2f}s)")
    run_ffmpeg([
        "-i", str(clean_wav),
        "-ar", str(TARGET_SR),
        "-ac", str(TARGET_CHANNELS),
        "-c:a", "libmp3lame",
        "-b:a", TARGET_BITRATE,
        str(mp3_out),
    ])
    return dur


def make_silence_wav(duration_ms: int, dest: Path) -> None:
    dur_s = max(0.01, duration_ms / 1000.0)
    run_ffmpeg([
        "-f", "lavfi",
        "-i", f"anullsrc=r={TARGET_SR}:cl=stereo",
        "-t", f"{dur_s:.6f}",
        "-ar", str(TARGET_SR),
        "-ac", str(TARGET_CHANNELS),
        "-c:a", "pcm_s16le",
        str(dest),
    ])


def _encode_multipart_form(
    fields: dict[str, str],
    files: list[tuple[str, str, str, bytes]] | None = None,
) -> tuple[bytes, str]:
    """Encode text fields and binary file parts as multipart/form-data."""
    boundary = f"----CastiarioVoice{uuid.uuid4().hex}"
    body = bytearray()
    for name, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(f"{value}\r\n".encode("utf-8"))
    for field_name, filename, content_type, data in files or []:
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
        )
        body.extend(data)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def send_telegram_audio(
    audio_path: Path,
    title: str,
    caption: str,
    bot_token: str,
    chat_id: str,
    performer: str = "Castiario Voice Clone (Qwen3-TTS)",
) -> None:
    """Upload the cloned voiceover MP3 directly to Telegram via sendAudio."""
    if not bot_token or not chat_id:
        print("TELEGRAM SKIP: missing credentials")
        return
    body, content_type = _encode_multipart_form(
        fields={
            "chat_id": chat_id,
            "title": title[:128],
            "performer": performer[:128],
            "caption": caption[:1024],
        },
        files=[("audio", audio_path.name, "audio/mpeg", audio_path.read_bytes())],
    )
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{bot_token}/sendAudio",
        data=body,
        headers={
            "Content-Type": content_type,
            "User-Agent": "castiario-render-engine/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            if not payload.get("ok"):
                raise VoiceCloneError("Telegram sendAudio returned ok=false")
            print(f"TELEGRAM AUDIO OK (message_id={payload.get('result', {}).get('message_id')})")
    except urllib.error.URLError as exc:
        raise VoiceCloneError(f"Telegram sendAudio failed: {type(exc).__name__}") from None


def _build_s2_env(s2_bin: Path) -> dict[str, str]:
    env = os.environ.copy()
    lib_dir = str(s2_bin.parent)
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{existing}" if existing else lib_dir
    return env


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_tcp_port(
    host: str,
    port: int,
    proc: subprocess.Popen[str],
    timeout_s: float = S2_SERVER_STARTUP_TIMEOUT_S,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            stderr_tail = ""
            if proc.stderr is not None:
                stderr_tail = proc.stderr.read().strip()[-400:]
            raise VoiceCloneError(
                f"s2.cpp server exited early ({rc}): {stderr_tail or 'no stderr'}"
            )
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.25)
    raise VoiceCloneError(f"s2.cpp server did not listen on {host}:{port} within {timeout_s:.0f}s")


def _s2_cli_synthesize(
    *,
    s2_bin: Path,
    s2_model: Path,
    s2_tokenizer: Path,
    ref_wav: Path,
    ref_text: str,
    voices_dir: Path,
    threads: int,
    text: str,
    raw_wav: Path,
    ci_quiet: bool,
    save_voice: bool,
) -> None:
    cmd = [
        str(s2_bin),
        "--model", str(s2_model),
        "--tokenizer", str(s2_tokenizer),
        "--threads", str(threads),
        "--prompt-audio", str(ref_wav),
        "--prompt-text", ref_text,
        "--voice", S2_VOICE_PROFILE_ID,
        "--voice-dir", str(voices_dir),
        "--text", text,
        "--output", str(raw_wav),
        "--log-level", "warn" if ci_quiet else "info",
    ]
    if save_voice:
        cmd.append("--save-voice")
    proc = subprocess.run(
        cmd,
        env=_build_s2_env(s2_bin),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-400:]
        raise VoiceCloneError(f"s2.cpp CLI failed ({proc.returncode}): {err}")
    if not raw_wav.is_file() or raw_wav.stat().st_size < 44:
        raise VoiceCloneError(f"s2.cpp CLI did not produce a valid WAV at {raw_wav.name}")


def _s2_server_generate(
    *,
    port: int,
    text: str,
    threads: int,
    voices_dir: Path,
    use_saved_voice: bool,
    ref_wav: Path,
    ref_text: str,
    raw_wav: Path,
) -> None:
    fields: dict[str, str] = {
        "text": text,
        "params": json.dumps({"n_threads": threads}),
    }
    files: list[tuple[str, str, str, bytes]] = []
    if use_saved_voice:
        fields["voice"] = S2_VOICE_PROFILE_ID
        fields["voice_dir"] = str(voices_dir)
    else:
        fields["reference_text"] = ref_text
        files.append(("reference", ref_wav.name, "audio/wav", ref_wav.read_bytes()))

    body, content_type = _encode_multipart_form(fields=fields, files=files)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate",
        data=body,
        headers={
            "Content-Type": content_type,
            "User-Agent": "castiario-render-engine/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=S2_LINE_HTTP_TIMEOUT_S) as resp:
            wav_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").strip()[:300]
        raise VoiceCloneError(f"s2.cpp /generate HTTP {exc.code}: {detail}") from None
    except urllib.error.URLError as exc:
        raise VoiceCloneError(f"s2.cpp /generate failed: {type(exc).__name__}") from None

    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF":
        raise VoiceCloneError(f"s2.cpp /generate returned invalid WAV payload ({len(wav_bytes)} B)")
    raw_wav.write_bytes(wav_bytes)


def _make_qwen_synthesizer(
    *,
    model_id: str,
    language: str,
    ref_wav: Path,
    ref_text: str,
    threads: int,
    line_count: int,
) -> tuple[Callable[[int, str, str, Path], None], Callable[[], None]]:
    # Lazy import so --help, fish-s2-pro, and unit tests run without torch installed.
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

    torch.set_num_threads(threads)
    t0 = time.monotonic()
    print(f"LOAD   engine=qwen3 model={model_id} device=cpu threads={threads} lines={line_count}")

    model = Qwen3TTSModel.from_pretrained(
        model_id,
        device_map="cpu",
        dtype=torch.float32,
    )
    prompt_items = model.create_voice_clone_prompt(
        ref_audio=str(ref_wav),
        ref_text=ref_text,
    )
    load_s = time.monotonic() - t0
    print(f"READY  model + speaker prompt prepared in {load_s:.1f}s")

    def synth_line(_idx: int, _line_id: str, text: str, raw_wav: Path) -> None:
        wavs, sr = model.generate_voice_clone(
            text=text,
            language=language,
            voice_clone_prompt=prompt_items,
        )
        sf.write(str(raw_wav), wavs[0], sr)

    return synth_line, (lambda: None)


def _make_zonos3_synthesizer(
    *,
    model_id: str,
    language: str,
    ref_wav: Path,
    ref_text: str,
    threads: int,
    line_count: int,
) -> tuple[Callable[[int, str, str, Path], None], Callable[[], None]]:
    # Lazy imports so --help, other engines, and unit tests run without torch/transformers installed.
    del ref_text  # The Transformers checkpoint clones clips through the speaker embedding.
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModel  # type: ignore[import-not-found]

    torch.set_num_threads(threads)
    t0 = time.monotonic()
    print(f"LOAD   engine=zonos3 model={model_id} device=cpu threads={threads} lines={line_count}")
    model = AutoModel.from_pretrained(
        model_id,
        trust_remote_code=True,
        dtype=torch.float32,
    )
    model = model.to("cpu").eval()
    ref_waveform, ref_sr = sf.read(str(ref_wav), dtype="float32", always_2d=True)
    speaker_embedding = model.embed_speaker(ref_waveform.T, int(ref_sr))
    lang_code = zonos3_language_code(language)
    print(
        f"READY  model + speaker embedding prepared in {time.monotonic() - t0:.1f}s "
        f"language={lang_code}"
    )

    def synth_line(idx: int, _line_id: str, text: str, raw_wav: Path) -> None:
        out = model.generate(
            text,
            language=lang_code,
            speaker_embedding=speaker_embedding,
            seed=1 + idx,
        )
        waveform = out.waveform.detach().to("cpu", dtype=torch.float32).numpy()
        sf.write(str(raw_wav), waveform, int(out.sampling_rate))

    def cleanup() -> None:
        nonlocal model, speaker_embedding
        del model
        del speaker_embedding

    return synth_line, cleanup


def _make_audio8_synthesizer(
    *,
    model_id: str,
    ref_wav: Path,
    ref_text: str,
    threads: int,
    line_count: int,
) -> tuple[Callable[[int, str, str, Path], None], Callable[[], None]]:
    # Lazy imports so --help, other engines, and unit tests run without torch/transformers installed.
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModel, AutoProcessor  # type: ignore[import-not-found]

    torch.set_num_threads(threads)
    t0 = time.monotonic()
    print(f"LOAD   engine=audio8 model={model_id} device=cpu threads={threads} lines={line_count}")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_id,
        trust_remote_code=True,
        dtype=torch.float32,
    )
    model = model.eval().to("cpu")
    ref_path = str(ref_wav)
    print(f"READY  model + processor prepared in {time.monotonic() - t0:.1f}s")

    def synth_line(_idx: int, _line_id: str, text: str, raw_wav: Path) -> None:
        inputs = processor(
            text=[text],
            reference_audio=[ref_path],
            reference_text=[ref_text],
            return_tensors="pt",
        )
        inputs = {name: value.to("cpu") for name, value in inputs.items()}
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.8,
                top_p=0.95,
                top_k=50,
                do_sample=True,
                return_dict_in_generate=True,
            )
            waveforms, waveform_lengths = model.decode_audio(output.codes)
        audio = waveforms[0, : int(waveform_lengths[0])].float().cpu().numpy()
        sf.write(str(raw_wav), audio, int(model.config.codec_sample_rate))

    def cleanup() -> None:
        nonlocal model, processor
        del model
        del processor

    return synth_line, cleanup


def _make_voxcpm2_synthesizer(
    *,
    model_id: str,
    ref_wav: Path,
    ref_text: str,
    threads: int,
    line_count: int,
) -> tuple[Callable[[int, str, str, Path], None], Callable[[], None]]:
    # Lazy imports so --help, other engines, and unit tests run without torch/voxcpm installed.
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from voxcpm import VoxCPM  # type: ignore[import-not-found]

    torch.set_num_threads(threads)
    t0 = time.monotonic()
    print(f"LOAD   engine=voxcpm2 model={model_id} device=cpu threads={threads} lines={line_count}")
    local_dir = os.environ.get("VOXCPM2_LOCAL_DIR", "").strip()
    source = local_dir if local_dir and (Path(local_dir) / "model.safetensors").is_file() else model_id
    model = VoxCPM.from_pretrained(
        source,
        load_denoiser=False,
        optimize=False,
        device="cpu",
    )
    sample_rate = int(model.tts_model.sample_rate)
    ref_path = str(ref_wav)
    print(f"READY  model prepared in {time.monotonic() - t0:.1f}s sample_rate={sample_rate}")

    def synth_line(idx: int, _line_id: str, text: str, raw_wav: Path) -> None:
        wav = model.generate(
            text=text,
            prompt_wav_path=ref_path,
            prompt_text=ref_text,
            reference_wav_path=ref_path,
            cfg_value=2.0,
            inference_timesteps=10,
            seed=1 + idx,
        )
        sf.write(str(raw_wav), wav, sample_rate)

    def cleanup() -> None:
        nonlocal model
        del model

    return synth_line, cleanup


def _make_fish_s2_synthesizer(
    *,
    s2_bin: Path | None,
    s2_model: Path | None,
    s2_tokenizer: Path | None,
    ref_wav: Path,
    ref_text: str,
    tmp: Path,
    threads: int,
    line_count: int,
    ci_quiet: bool,
) -> tuple[Callable[[int, str, str, Path], None], Callable[[], None]]:
    if s2_bin is None or not s2_bin.is_file():
        raise VoiceCloneError("fish-s2-pro requires an existing --s2-bin executable")
    if s2_model is None or not s2_model.is_file():
        raise VoiceCloneError("fish-s2-pro requires an existing --s2-model GGUF file")
    tokenizer_path = s2_tokenizer if s2_tokenizer is not None else (s2_bin.parent / "tokenizer.json")
    if not tokenizer_path.is_file():
        raise VoiceCloneError("fish-s2-pro requires an existing --s2-tokenizer tokenizer.json")

    voices_dir = tmp / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    saved_voice_file = voices_dir / f"{S2_VOICE_PROFILE_ID}.s2voice"

    print(
        f"LOAD   engine=fish-s2-pro model={s2_model.name} device=cpu "
        f"threads={threads} lines={line_count}"
    )

    state: dict[str, Any] = {"proc": None, "port": None}

    def ensure_server() -> int:
        if state["proc"] is not None:
            return int(state["port"])
        port = _find_free_port()
        t_srv = time.monotonic()
        cmd = [
            str(s2_bin),
            "--model", str(s2_model),
            "--tokenizer", str(tokenizer_path),
            "--threads", str(threads),
            "--voice-dir", str(voices_dir),
            "--log-level", "warn" if ci_quiet else "info",
            "--server",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        proc = subprocess.Popen(
            cmd,
            env=_build_s2_env(s2_bin),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        state["proc"] = proc
        state["port"] = port
        _wait_for_tcp_port("127.0.0.1", port, proc)
        print(f"READY  s2.cpp warm server listening on 127.0.0.1:{port} in {time.monotonic() - t_srv:.1f}s")
        return port

    def synth_line(idx: int, _line_id: str, text: str, raw_wav: Path) -> None:
        # Line 0 runs CLI with --save-voice so reference audio is encoded once
        # and the CLI process exits before the warm server starts (keeps peak RAM <= ~5 GB).
        if idx == 0:
            _s2_cli_synthesize(
                s2_bin=s2_bin,
                s2_model=s2_model,
                s2_tokenizer=tokenizer_path,
                ref_wav=ref_wav,
                ref_text=ref_text,
                voices_dir=voices_dir,
                threads=threads,
                text=text,
                raw_wav=raw_wav,
                ci_quiet=ci_quiet,
                save_voice=line_count > 1,
            )
            return
        port = ensure_server()
        _s2_server_generate(
            port=port,
            text=text,
            threads=threads,
            voices_dir=voices_dir,
            use_saved_voice=saved_voice_file.is_file(),
            ref_wav=ref_wav,
            ref_text=ref_text,
            raw_wav=raw_wav,
        )

    def cleanup() -> None:
        proc: subprocess.Popen[str] | None = state.get("proc")
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if proc.stderr is not None:
            proc.stderr.close()

    return synth_line, cleanup


def synthesize_dialogue(
    voice_dir: Path,
    out_dir: Path,
    model_id: str = "",
    language: str = DEFAULT_LANGUAGE,
    ci_quiet: bool = False,
    engine: str = DEFAULT_ENGINE,
    threads: int = 0,
    s2_bin: Path | None = None,
    s2_model: Path | None = None,
    s2_tokenizer: Path | None = None,
) -> dict[str, Any]:
    resolved_engine, resolved_model = resolve_engine_and_model(engine, model_id)
    effective_threads = threads if threads > 0 else max(1, os.cpu_count() or 4)

    dialogue_path = voice_dir / "dialogue.json"
    ref_wav = voice_dir / "ref.wav"
    ref_txt_path = voice_dir / "ref.txt"
    if not dialogue_path.is_file():
        raise VoiceCloneError("dialogue.json not found in voice bundle")
    if not ref_wav.is_file():
        raise VoiceCloneError("ref.wav not found in voice bundle")
    if not ref_txt_path.is_file():
        raise VoiceCloneError("ref.txt not found in voice bundle")

    dialogue = json.loads(dialogue_path.read_text(encoding="utf-8"))
    lines_in = dialogue.get("lines") or []
    if not lines_in:
        raise VoiceCloneError("dialogue.json contains zero lines")
    module_name = str(dialogue.get("module") or "voice-job")
    ref_text = ref_txt_path.read_text(encoding="utf-8").strip()
    if not ref_text:
        raise VoiceCloneError("ref.txt is empty")

    out_dir.mkdir(parents=True, exist_ok=True)
    lines_out_dir = out_dir / "lines"
    lines_out_dir.mkdir(parents=True, exist_ok=True)

    timeline_lines: list[dict[str, Any]] = []
    concat_parts: list[Path] = []
    cursor_s = 0.0
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="castiario-voice-") as tmp_str:
        tmp = Path(tmp_str)
        if resolved_engine == ENGINE_FISH_S2:
            synth_line, cleanup = _make_fish_s2_synthesizer(
                s2_bin=s2_bin,
                s2_model=s2_model,
                s2_tokenizer=s2_tokenizer,
                ref_wav=ref_wav,
                ref_text=ref_text,
                tmp=tmp,
                threads=effective_threads,
                line_count=len(lines_in),
                ci_quiet=ci_quiet,
            )
            qa_engine = "fish-s2-pro-cpp"
        elif resolved_engine == ENGINE_ZONOS3_MINI:
            synth_line, cleanup = _make_zonos3_synthesizer(
                model_id=resolved_model,
                language=language,
                ref_wav=ref_wav,
                ref_text=ref_text,
                threads=effective_threads,
                line_count=len(lines_in),
            )
            qa_engine = "zonos3-mini-cpu"
        elif resolved_engine == ENGINE_AUDIO8:
            synth_line, cleanup = _make_audio8_synthesizer(
                model_id=resolved_model,
                ref_wav=ref_wav,
                ref_text=ref_text,
                threads=effective_threads,
                line_count=len(lines_in),
            )
            qa_engine = "audio8-realistic-air-cpu"
        elif resolved_engine == ENGINE_VOXCPM2:
            synth_line, cleanup = _make_voxcpm2_synthesizer(
                model_id=resolved_model,
                ref_wav=ref_wav,
                ref_text=ref_text,
                threads=effective_threads,
                line_count=len(lines_in),
            )
            qa_engine = "voxcpm2-cpu"
        else:
            synth_line, cleanup = _make_qwen_synthesizer(
                model_id=resolved_model,
                language=language,
                ref_wav=ref_wav,
                ref_text=ref_text,
                threads=effective_threads,
                line_count=len(lines_in),
            )
            qa_engine = "qwen3-tts-cpu"

        try:
            for idx, entry in enumerate(lines_in):
                line_id = str(entry.get("id") or f"L{idx + 1:02d}")
                scene = str(entry.get("scene") or f"scene-{idx + 1:02d}")
                text = str(entry.get("text") or "").strip()
                pause_ms = int(entry.get("pause_ms", DEFAULT_PAUSE_MS))
                if not text:
                    raise VoiceCloneError(f"line {line_id} has empty text")

                t_line = time.monotonic()
                raw_wav = tmp / f"{line_id}_raw.wav"
                clean_wav = tmp / f"{line_id}_clean.wav"
                mp3_out = lines_out_dir / f"{line_id}.mp3"

                synth_line(idx, line_id, text, raw_wav)

                dur_s = normalize_line_to_pcm_wav(raw_wav, clean_wav, mp3_out)
                gen_s = time.monotonic() - t_line
                if ci_quiet:
                    print(f"LINE   {line_id} ({idx + 1}/{len(lines_in)}) audio={dur_s:.2f}s synth={gen_s:.1f}s")
                else:
                    print(f"LINE   {line_id} audio={dur_s:.2f}s synth={gen_s:.1f}s text={text[:48]}...")

                start_s = round(cursor_s, 6)
                end_s = round(cursor_s + dur_s, 6)
                timeline_lines.append({
                    "id": line_id,
                    "scene": scene,
                    "start_s": start_s,
                    "end_s": end_s,
                    "duration_s": round(dur_s, 6),
                    "pause_ms": pause_ms,
                    "text": text,
                })
                concat_parts.append(clean_wav)
                cursor_s = end_s

                if idx < len(lines_in) - 1 and pause_ms > 0:
                    sil_wav = tmp / f"{line_id}_pause.wav"
                    make_silence_wav(pause_ms, sil_wav)
                    concat_parts.append(sil_wav)
                    cursor_s = round(cursor_s + (pause_ms / 1000.0), 6)
        finally:
            cleanup()

        concat_list = tmp / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in concat_parts) + "\n",
            encoding="utf-8",
        )
        master_wav = tmp / "voiceover_master.wav"
        run_ffmpeg([
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list),
            "-ar", str(TARGET_SR),
            "-ac", str(TARGET_CHANNELS),
            "-c:a", "pcm_s16le",
            str(master_wav),
        ])
        voiceover_mp3 = out_dir / "voiceover.mp3"
        run_ffmpeg([
            "-i", str(master_wav),
            "-ar", str(TARGET_SR),
            "-ac", str(TARGET_CHANNELS),
            "-c:a", "libmp3lame",
            "-b:a", TARGET_BITRATE,
            str(voiceover_mp3),
        ])

    total_duration_s = round(probe_duration_s(voiceover_mp3), 6)
    layout_duration_s = round(cursor_s, 6)
    elapsed_s = round(time.monotonic() - t0, 2)

    timeline = {
        "module": module_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "voice_id": "cloned-reference",
        "tts_profile": resolved_engine,
        "model_id": resolved_model,
        "audio": {
            "voiceover": "assets/audio/voiceover.mp3",
            "sample_rate": TARGET_SR,
            "channels": TARGET_CHANNELS,
            "bitrate": TARGET_BITRATE,
        },
        "total_duration_s": total_duration_s,
        "layout_duration_s": layout_duration_s,
        "measurement": {
            "total_duration_source": "ffprobe format duration of voiceover.mp3",
            "line_positions_source": "sample-exact concat of 48 kHz PCM",
            "mp3_padding_s": round(total_duration_s - layout_duration_s, 6),
        },
        "lines": timeline_lines,
    }
    (out_dir / "timeline.json").write_text(
        json.dumps(timeline, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    qa_report = {
        "verdict": "PASS",
        "engine": qa_engine,
        "tts_profile": resolved_engine,
        "model_id": resolved_model,
        "language": language,
        "threads": effective_threads,
        "lines": len(timeline_lines),
        "total_duration_s": total_duration_s,
        "elapsed_s": elapsed_s,
        "voiceover_bytes": voiceover_mp3.stat().st_size,
    }
    (out_dir / "qa-report.json").write_text(
        json.dumps(qa_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"VOICE  PASS  profile={resolved_engine} lines={len(timeline_lines)} "
        f"duration={total_duration_s:.2f}s elapsed={elapsed_s:.1f}s "
        f"size={voiceover_mp3.stat().st_size / 1024:.0f} KB"
    )
    return qa_report


def _load_dialogue_entries(voice_dir: Path) -> tuple[str, list[dict[str, Any]]]:
    dialogue_path = voice_dir / "dialogue.json"
    if not dialogue_path.is_file():
        raise VoiceCloneError("dialogue.json not found in voice bundle")
    dialogue = json.loads(dialogue_path.read_text(encoding="utf-8"))
    lines_in = dialogue.get("lines") or []
    if not lines_in:
        raise VoiceCloneError("dialogue.json contains zero lines")
    module_name = str(dialogue.get("module") or "voice-job")
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(lines_in):
        line_id = str(entry.get("id") or f"L{idx + 1:02d}").strip()
        if line_id in seen_ids:
            raise VoiceCloneError(f"duplicate line id in dialogue.json: {line_id}")
        seen_ids.add(line_id)
        text = str(entry.get("text") or "").strip()
        if not text:
            raise VoiceCloneError(f"line {line_id} has empty text")
        normalized.append({
            "id": line_id,
            "scene": str(entry.get("scene") or f"scene-{idx + 1:02d}"),
            "text": text,
            "pause_ms": int(entry.get("pause_ms", DEFAULT_PAUSE_MS)),
        })
    return module_name, normalized


def plan_voice_shards(voice_dir: Path, max_shards: int = 16) -> dict[str, Any]:
    """Partition dialogue.json lines into up to ``max_shards`` character-balanced parallel shards."""
    module_name, entries = _load_dialogue_entries(voice_dir)
    n_shards = min(len(entries), max(1, int(max_shards)))
    buckets: list[list[tuple[int, str]]] = [[] for _ in range(n_shards)]
    bucket_chars = [0] * n_shards

    # Longest-processing-time-first greedy bin packing keeps parallel runners balanced.
    ranked = sorted(
        [(idx, e["id"], len(e["text"])) for idx, e in enumerate(entries)],
        key=lambda item: (-item[2], item[0]),
    )
    for orig_idx, line_id, char_len in ranked:
        slot = min(range(n_shards), key=lambda i: (bucket_chars[i], len(buckets[i]), i))
        buckets[slot].append((orig_idx, line_id))
        bucket_chars[slot] += char_len

    shards: list[dict[str, str]] = []
    for s_idx, items in enumerate(buckets):
        ordered_ids = [lid for _, lid in sorted(items, key=lambda x: x[0])]
        shards.append({
            "id": f"S{s_idx:02d}",
            "lines": ",".join(ordered_ids),
        })
    return {
        "module": module_name,
        "line_count": len(entries),
        "shard_count": len(shards),
        "shards": shards,
    }


def synthesize_shard(
    *,
    voice_dir: Path,
    out_dir: Path,
    shard_lines: list[str],
    model_id: str = "",
    language: str = DEFAULT_LANGUAGE,
    ci_quiet: bool = False,
    engine: str = DEFAULT_ENGINE,
    threads: int = 0,
    s2_bin: Path | None = None,
    s2_model: Path | None = None,
    s2_tokenizer: Path | None = None,
) -> dict[str, Any]:
    """Synthesize only the requested line IDs and write normalized MP3 + metadata into ``out_dir``."""
    resolved_engine, resolved_model = resolve_engine_and_model(engine, model_id)
    effective_threads = threads if threads > 0 else max(1, os.cpu_count() or 4)
    _, entries = _load_dialogue_entries(voice_dir)
    wanted = [lid.strip() for lid in shard_lines if lid.strip()]
    if not wanted:
        raise VoiceCloneError("--shard-lines requires at least one line id")
    by_id = {e["id"]: e for e in entries}
    missing = [lid for lid in wanted if lid not in by_id]
    if missing:
        raise VoiceCloneError(f"unknown line ids in --shard-lines: {', '.join(missing)}")
    selected = [by_id[lid] for lid in wanted]

    ref_wav = voice_dir / "ref.wav"
    ref_txt_path = voice_dir / "ref.txt"
    if not ref_wav.is_file():
        raise VoiceCloneError("ref.wav not found in voice bundle")
    if not ref_txt_path.is_file():
        raise VoiceCloneError("ref.txt not found in voice bundle")
    ref_text = ref_txt_path.read_text(encoding="utf-8").strip()
    if not ref_text:
        raise VoiceCloneError("ref.txt is empty")

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    synthesized: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="castiario-voice-shard-") as tmp_str:
        tmp = Path(tmp_str)
        if resolved_engine == ENGINE_FISH_S2:
            synth_line, cleanup = _make_fish_s2_synthesizer(
                s2_bin=s2_bin,
                s2_model=s2_model,
                s2_tokenizer=s2_tokenizer,
                ref_wav=ref_wav,
                ref_text=ref_text,
                tmp=tmp,
                threads=effective_threads,
                line_count=len(selected),
                ci_quiet=ci_quiet,
            )
            qa_engine = "fish-s2-pro-cpp"
        elif resolved_engine == ENGINE_ZONOS3_MINI:
            synth_line, cleanup = _make_zonos3_synthesizer(
                model_id=resolved_model,
                language=language,
                ref_wav=ref_wav,
                ref_text=ref_text,
                threads=effective_threads,
                line_count=len(selected),
            )
            qa_engine = "zonos3-mini-cpu"
        elif resolved_engine == ENGINE_AUDIO8:
            synth_line, cleanup = _make_audio8_synthesizer(
                model_id=resolved_model,
                ref_wav=ref_wav,
                ref_text=ref_text,
                threads=effective_threads,
                line_count=len(selected),
            )
            qa_engine = "audio8-realistic-air-cpu"
        elif resolved_engine == ENGINE_VOXCPM2:
            synth_line, cleanup = _make_voxcpm2_synthesizer(
                model_id=resolved_model,
                ref_wav=ref_wav,
                ref_text=ref_text,
                threads=effective_threads,
                line_count=len(selected),
            )
            qa_engine = "voxcpm2-cpu"
        else:
            synth_line, cleanup = _make_qwen_synthesizer(
                model_id=resolved_model,
                language=language,
                ref_wav=ref_wav,
                ref_text=ref_text,
                threads=effective_threads,
                line_count=len(selected),
            )
            qa_engine = "qwen3-tts-cpu"

        try:
            for idx, entry in enumerate(selected):
                line_id = entry["id"]
                text = entry["text"]
                t_line = time.monotonic()
                raw_wav = tmp / f"{line_id}_raw.wav"
                clean_wav = tmp / f"{line_id}_clean.wav"
                mp3_out = out_dir / f"{line_id}.mp3"

                synth_line(idx, line_id, text, raw_wav)
                dur_s = normalize_line_to_pcm_wav(raw_wav, clean_wav, mp3_out)
                gen_s = round(time.monotonic() - t_line, 2)
                if ci_quiet:
                    print(f"SHARD  {line_id} ({idx + 1}/{len(selected)}) audio={dur_s:.2f}s synth={gen_s:.1f}s")
                else:
                    print(f"SHARD  {line_id} audio={dur_s:.2f}s synth={gen_s:.1f}s text={text[:48]}...")

                meta = {
                    "id": line_id,
                    "duration_s": round(dur_s, 6),
                    "synth_s": gen_s,
                    "engine": qa_engine,
                    "tts_profile": resolved_engine,
                    "model_id": resolved_model,
                }
                (out_dir / f"{line_id}.meta.json").write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                synthesized.append(meta)
        finally:
            cleanup()

    elapsed_s = round(time.monotonic() - t0, 2)
    print(f"SHARD  PASS  profile={resolved_engine} lines={len(synthesized)} elapsed={elapsed_s:.1f}s")
    return {
        "verdict": "PASS",
        "engine": qa_engine,
        "tts_profile": resolved_engine,
        "model_id": resolved_model,
        "lines": synthesized,
        "elapsed_s": elapsed_s,
    }


def assemble_dialogue(
    *,
    voice_dir: Path,
    shards_dir: Path,
    out_dir: Path,
    model_id: str = "",
    language: str = DEFAULT_LANGUAGE,
    engine: str = DEFAULT_ENGINE,
    threads: int = 4,
) -> dict[str, Any]:
    """Assemble pre-synthesized shard MP3s into master voiceover.mp3 + exact timeline.json + qa-report.json."""
    resolved_engine, resolved_model = resolve_engine_and_model(engine, model_id)
    module_name, entries = _load_dialogue_entries(voice_dir)
    if not shards_dir.is_dir():
        raise VoiceCloneError("shards directory not found")

    missing = [e["id"] for e in entries if not (shards_dir / f"{e['id']}.mp3").is_file()]
    if missing:
        raise VoiceCloneError(f"missing synthesized shard clips: {', '.join(missing)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    lines_out_dir = out_dir / "lines"
    lines_out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    timeline_lines: list[dict[str, Any]] = []
    scene_bounds: dict[str, dict[str, Any]] = {}
    concat_parts: list[Path] = []
    cursor_s = 0.0
    total_synth_s = 0.0

    with tempfile.TemporaryDirectory(prefix="castiario-voice-assemble-") as tmp_str:
        tmp = Path(tmp_str)
        for idx, entry in enumerate(entries):
            line_id = entry["id"]
            scene = entry["scene"]
            text = entry["text"]
            pause_ms = entry["pause_ms"]
            src_mp3 = shards_dir / f"{line_id}.mp3"
            dst_mp3 = lines_out_dir / f"{line_id}.mp3"
            if src_mp3.resolve() != dst_mp3.resolve():
                dst_mp3.write_bytes(src_mp3.read_bytes())

            meta_path = shards_dir / f"{line_id}.meta.json"
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    total_synth_s += float(meta.get("synth_s") or 0.0)
                except (ValueError, OSError):
                    pass

            pcm_wav = tmp / f"{line_id}.wav"
            run_ffmpeg([
                "-i", str(dst_mp3),
                "-ar", str(TARGET_SR),
                "-ac", str(TARGET_CHANNELS),
                "-c:a", "pcm_s16le",
                str(pcm_wav),
            ])
            dur_s = probe_duration_s(pcm_wav)
            start_s = round(cursor_s, 6)
            end_s = round(cursor_s + dur_s, 6)
            timeline_lines.append({
                "id": line_id,
                "scene": scene,
                "start_s": start_s,
                "end_s": end_s,
                "duration_s": round(dur_s, 6),
                "pause_ms": pause_ms,
                "text": text,
            })
            if scene not in scene_bounds:
                scene_bounds[scene] = {"scene": scene, "start_s": start_s, "end_s": end_s, "line_ids": [line_id]}
            else:
                scene_bounds[scene]["end_s"] = end_s
                scene_bounds[scene]["line_ids"].append(line_id)

            concat_parts.append(pcm_wav)
            cursor_s = end_s
            if idx < len(entries) - 1 and pause_ms > 0:
                sil_wav = tmp / f"{line_id}_pause.wav"
                make_silence_wav(pause_ms, sil_wav)
                concat_parts.append(sil_wav)
                cursor_s = round(cursor_s + (pause_ms / 1000.0), 6)

        concat_list = tmp / "concat.txt"
        concat_list.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in concat_parts) + "\n",
            encoding="utf-8",
        )
        master_wav = tmp / "voiceover_master.wav"
        run_ffmpeg([
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list),
            "-ar", str(TARGET_SR),
            "-ac", str(TARGET_CHANNELS),
            "-c:a", "pcm_s16le",
            str(master_wav),
        ])
        voiceover_mp3 = out_dir / "voiceover.mp3"
        run_ffmpeg([
            "-i", str(master_wav),
            "-ar", str(TARGET_SR),
            "-ac", str(TARGET_CHANNELS),
            "-c:a", "libmp3lame",
            "-b:a", TARGET_BITRATE,
            str(voiceover_mp3),
        ])

    total_duration_s = round(probe_duration_s(voiceover_mp3), 6)
    layout_duration_s = round(cursor_s, 6)
    elapsed_s = round(time.monotonic() - t0, 2)
    scenes_out = [
        {
            "scene": item["scene"],
            "start_s": item["start_s"],
            "end_s": item["end_s"],
            "duration_s": round(item["end_s"] - item["start_s"], 6),
            "line_ids": item["line_ids"],
        }
        for item in scene_bounds.values()
    ]

    timeline = {
        "module": module_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "voice_id": "cloned-reference",
        "tts_profile": resolved_engine,
        "model_id": resolved_model,
        "audio": {
            "voiceover": "assets/audio/voiceover.mp3",
            "sample_rate": TARGET_SR,
            "channels": TARGET_CHANNELS,
            "bitrate": TARGET_BITRATE,
        },
        "total_duration_s": total_duration_s,
        "layout_duration_s": layout_duration_s,
        "measurement": {
            "total_duration_source": "ffprobe format duration of voiceover.mp3",
            "line_positions_source": "sample-exact concat of 48 kHz PCM",
            "mp3_padding_s": round(total_duration_s - layout_duration_s, 6),
        },
        "scenes": scenes_out,
        "lines": timeline_lines,
    }
    (out_dir / "timeline.json").write_text(
        json.dumps(timeline, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if resolved_engine == ENGINE_FISH_S2:
        qa_engine = "fish-s2-pro-cpp"
    elif resolved_engine == ENGINE_ZONOS3_MINI:
        qa_engine = "zonos3-mini-cpu"
    elif resolved_engine == ENGINE_AUDIO8:
        qa_engine = "audio8-realistic-air-cpu"
    elif resolved_engine == ENGINE_VOXCPM2:
        qa_engine = "voxcpm2-cpu"
    else:
        qa_engine = "qwen3-tts-cpu"
    qa_report = {
        "verdict": "PASS",
        "mode": "parallel-matrix",
        "engine": qa_engine,
        "tts_profile": resolved_engine,
        "model_id": resolved_model,
        "language": language,
        "threads": threads,
        "lines": len(timeline_lines),
        "total_duration_s": total_duration_s,
        "elapsed_s": elapsed_s,
        "cumulative_synth_s": round(total_synth_s, 2),
        "voiceover_bytes": voiceover_mp3.stat().st_size,
    }
    (out_dir / "qa-report.json").write_text(
        json.dumps(qa_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"VOICE  PASS  mode=parallel-matrix profile={resolved_engine} lines={len(timeline_lines)} "
        f"duration={total_duration_s:.2f}s assemble={elapsed_s:.1f}s "
        f"size={voiceover_mp3.stat().st_size / 1024:.0f} KB"
    )
    return qa_report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Clone voice over dialogue.json using Qwen3-TTS (0.6B/1.7B), "
            "ZONOS3-Mini, Audio8-TTS Realistic Air or VoxCPM2 (Transformers/PyTorch) or Fish Audio S2 Pro (s2.cpp) on CPU."
        )
    )
    p.add_argument("--voice-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--engine", choices=VALID_ENGINES, default=DEFAULT_ENGINE)
    p.add_argument("--model-id", default="")
    p.add_argument("--language", default=DEFAULT_LANGUAGE)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--s2-bin", type=Path, default=None)
    p.add_argument("--s2-model", type=Path, default=None)
    p.add_argument("--s2-tokenizer", type=Path, default=None)
    p.add_argument("--plan-shards", action="store_true", help="output balanced shard matrix JSON and exit")
    p.add_argument("--max-shards", type=int, default=16, help="max parallel matrix shards (default: 16)")
    p.add_argument("--output-file", type=Path, default=None, help="optional GITHUB_OUTPUT file for --plan-shards")
    p.add_argument("--shard-lines", default="", help="comma-separated line IDs to synthesize in shard mode")
    p.add_argument("--assemble-only", action="store_true", help="assemble pre-synthesized shards into voiceover.mp3")
    p.add_argument("--shards-dir", type=Path, default=None, help="directory containing shard <line_id>.mp3 clips")
    p.add_argument("--ci-quiet", action="store_true")
    p.add_argument("--send-telegram", action="store_true")
    p.add_argument("--job-id", default="")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    voice_dir = args.voice_dir.expanduser().resolve()

    if args.plan_shards:
        plan = plan_voice_shards(voice_dir, max_shards=args.max_shards)
        out_path = args.output_file or (
            Path(os.environ["GITHUB_OUTPUT"]) if os.environ.get("GITHUB_OUTPUT") else None
        )
        if out_path is not None:
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(f"shards={json.dumps(plan['shards'], separators=(',', ':'))}\n")
                fh.write(f"shard_count={plan['shard_count']}\n")
                fh.write(f"line_count={plan['line_count']}\n")
        print(json.dumps(plan, ensure_ascii=False))
        return 0

    if args.out_dir is None:
        raise VoiceCloneError("--out-dir is required unless --plan-shards is set")
    out_dir = args.out_dir.expanduser().resolve()

    if args.shard_lines:
        synthesize_shard(
            voice_dir=voice_dir,
            out_dir=out_dir,
            shard_lines=[x.strip() for x in args.shard_lines.split(",") if x.strip()],
            model_id=args.model_id,
            language=args.language,
            ci_quiet=args.ci_quiet,
            engine=args.engine,
            threads=args.threads,
            s2_bin=args.s2_bin.expanduser().resolve() if args.s2_bin else None,
            s2_model=args.s2_model.expanduser().resolve() if args.s2_model else None,
            s2_tokenizer=args.s2_tokenizer.expanduser().resolve() if args.s2_tokenizer else None,
        )
        return 0

    if args.assemble_only:
        if args.shards_dir is None:
            raise VoiceCloneError("--shards-dir is required with --assemble-only")
        report = assemble_dialogue(
            voice_dir=voice_dir,
            shards_dir=args.shards_dir.expanduser().resolve(),
            out_dir=out_dir,
            model_id=args.model_id,
            language=args.language,
            engine=args.engine,
            threads=args.threads or 4,
        )
    else:
        report = synthesize_dialogue(
            voice_dir=voice_dir,
            out_dir=out_dir,
            model_id=args.model_id,
            language=args.language,
            ci_quiet=args.ci_quiet,
            engine=args.engine,
            threads=args.threads,
            s2_bin=args.s2_bin.expanduser().resolve() if args.s2_bin else None,
            s2_model=args.s2_model.expanduser().resolve() if args.s2_model else None,
            s2_tokenizer=args.s2_tokenizer.expanduser().resolve() if args.s2_tokenizer else None,
        )

    if args.send_telegram:
        bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        chat_id = os.environ.get("TELEGRAM_ADMIN_ID", "").strip()
        label = ENGINE_LABELS.get(report["tts_profile"], report["tts_profile"])
        caption = (
            f"🎙️ Voz clonada lista ({label} · $0)\n"
            f"Job: {args.job_id or 'local'}\n"
            f"Líneas: {report['lines']} · Duración: {report['total_duration_s']:.1f}s · "
            f"Tiempo CI: {report['elapsed_s']:.0f}s"
        )
        send_telegram_audio(
            audio_path=out_dir / "voiceover.mp3",
            title=args.job_id or "voiceover",
            caption=caption,
            bot_token=bot_token,
            chat_id=chat_id,
            performer=f"Castiario Voice Clone ({label})",
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except VoiceCloneError as err:
        print(f"ERROR  {err}", file=sys.stderr)
        sys.exit(2)
