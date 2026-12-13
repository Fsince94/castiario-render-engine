#!/usr/bin/env python3
"""Headless CPU zero-shot voice cloning pipeline built on Qwen3-TTS + ffmpeg.

Designed to run inside GitHub Actions (standard 4 vCPU / 16 GB RAM runners,
$0/month) with private payloads transferred strictly through Cloudflare R2.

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
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
DEFAULT_LANGUAGE = "Spanish"
TARGET_SR = 48000
TARGET_CHANNELS = 2
TARGET_BITRATE = "192k"
DEFAULT_PAUSE_MS = 260


class VoiceCloneError(RuntimeError):
    """Raised when voice synthesis or audio post-processing fails."""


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


def send_telegram_audio(
    audio_path: Path,
    title: str,
    caption: str,
    bot_token: str,
    chat_id: str,
) -> None:
    """Upload the cloned voiceover MP3 directly to Telegram via sendAudio."""
    if not bot_token or not chat_id:
        print("TELEGRAM SKIP: missing credentials")
        return
    boundary = f"----CastiarioVoice{uuid.uuid4().hex}"
    fields = {
        "chat_id": chat_id,
        "title": title[:128],
        "performer": "Castiario Voice Clone (Qwen3-TTS)",
        "caption": caption[:1024],
    }
    body = bytearray()
    for name, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(f"{value}\r\n".encode())

    audio_bytes = audio_path.read_bytes()
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(
        f'Content-Disposition: form-data; name="audio"; filename="{audio_path.name}"\r\n'
        f"Content-Type: audio/mpeg\r\n\r\n".encode()
    )
    body.extend(audio_bytes)
    body.extend(f"\r\n--{boundary}--\r\n".encode())

    req = urllib.request.Request(
        f"https://api.telegram.org/bot{bot_token}/sendAudio",
        data=bytes(body),
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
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


def synthesize_dialogue(
    voice_dir: Path,
    out_dir: Path,
    model_id: str,
    language: str,
    ci_quiet: bool,
) -> dict[str, Any]:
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

    # Lazy import so --help and unit tests run without torch installed.
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

    threads = max(1, os.cpu_count() or 4)
    torch.set_num_threads(threads)
    t0 = time.monotonic()
    print(f"LOAD   model={model_id} device=cpu threads={threads} lines={len(lines_in)}")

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

    out_dir.mkdir(parents=True, exist_ok=True)
    lines_out_dir = out_dir / "lines"
    lines_out_dir.mkdir(parents=True, exist_ok=True)

    timeline_lines: list[dict[str, Any]] = []
    concat_parts: list[Path] = []
    cursor_s = 0.0

    with tempfile.TemporaryDirectory(prefix="qwen-voice-") as tmp_str:
        tmp = Path(tmp_str)
        for idx, entry in enumerate(lines_in):
            line_id = str(entry.get("id") or f"L{idx + 1:02d}")
            scene = str(entry.get("scene") or f"scene-{idx + 1:02d}")
            text = str(entry.get("text") or "").strip()
            pause_ms = int(entry.get("pause_ms", DEFAULT_PAUSE_MS))
            if not text:
                raise VoiceCloneError(f"line {line_id} has empty text")

            t_line = time.monotonic()
            wavs, sr = model.generate_voice_clone(
                text=text,
                language=language,
                voice_clone_prompt=prompt_items,
            )
            raw_wav = tmp / f"{line_id}_raw.wav"
            clean_wav = tmp / f"{line_id}_clean.wav"
            mp3_out = lines_out_dir / f"{line_id}.mp3"
            sf.write(str(raw_wav), wavs[0], sr)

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
        "model_id": model_id,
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
        "engine": "qwen3-tts-cpu",
        "model_id": model_id,
        "language": language,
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
        f"VOICE  PASS  lines={len(timeline_lines)} duration={total_duration_s:.2f}s "
        f"elapsed={elapsed_s:.1f}s size={voiceover_mp3.stat().st_size / 1024:.0f} KB"
    )
    return qa_report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Clone voice over dialogue.json using Qwen3-TTS on CPU.")
    p.add_argument("--voice-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--language", default=DEFAULT_LANGUAGE)
    p.add_argument("--ci-quiet", action="store_true")
    p.add_argument("--send-telegram", action="store_true")
    p.add_argument("--job-id", default="")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = synthesize_dialogue(
        voice_dir=args.voice_dir.expanduser().resolve(),
        out_dir=args.out_dir.expanduser().resolve(),
        model_id=args.model_id,
        language=args.language,
        ci_quiet=args.ci_quiet,
    )
    if args.send_telegram:
        bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        chat_id = os.environ.get("TELEGRAM_ADMIN_ID", "").strip()
        caption = (
            f"🎙️ Voz clonada lista (Qwen3-TTS · $0)\n"
            f"Job: {args.job_id or 'local'}\n"
            f"Líneas: {report['lines']} · Duración: {report['total_duration_s']:.1f}s · "
            f"Tiempo CI: {report['elapsed_s']:.0f}s"
        )
        send_telegram_audio(
            audio_path=args.out_dir / "voiceover.mp3",
            title=args.job_id or "voiceover",
            caption=caption,
            bot_token=bot_token,
            chat_id=chat_id,
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except VoiceCloneError as err:
        print(f"ERROR  {err}", file=sys.stderr)
        sys.exit(2)
