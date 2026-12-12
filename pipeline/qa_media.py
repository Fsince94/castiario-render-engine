#!/usr/bin/env python3
"""Standalone media quality gate for rendered masters.

Supports both delivery profiles used by the engine:

* ``course``: 1920x1080, 30 fps
* ``reel``:   1080x1920, 30 fps

Checks performed on every profile:

* resolution and frame rate (``30.0 +/- 0.1``)
* video codec ``h264`` and pixel format ``yuv420p``
* audio stream present, ``48000 Hz``, stereo
* full decode with ``ffmpeg -v error -xerror`` and zero reported errors
* audio peak ``<= -0.1 dB`` (true full-scale ceiling) and ``>= -35 dB`` (silence floor)

The JSON report contains technical metrics and PASS/FAIL verdicts only: no
titles, captions, script text, R2 keys, or credentials ever reach it.

Exit codes: 0 PASS, 1 FAIL, 2 bad invocation.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

FPS_TARGET = 30.0
FPS_TOLERANCE = 0.1
PEAK_CEILING_DB = -0.1
SILENCE_FLOOR_DB = -35.0
EXPECTED_SAMPLE_RATE = 48000
EXPECTED_CHANNELS = 2
EXPECTED_CODEC = "h264"
EXPECTED_PIX_FMT = "yuv420p"

PROFILES = {
    "course": {"width": 1920, "height": 1080},
    "reel": {"width": 1080, "height": 1920},
}

_PEAK_RE = re.compile(r"max_volume:\s*([-\d.]+)\s*dB")
_MEAN_RE = re.compile(r"mean_volume:\s*([-\d.]+)\s*dB")


class QaError(RuntimeError):
    """Raised when the media cannot be probed at all."""


def parse_fraction(value: str | None) -> float:
    if not value:
        return 0.0
    if "/" in value:
        num, _, den = value.partition("/")
        try:
            den_f = float(den)
            return float(num) / den_f if den_f else 0.0
        except ValueError:
            return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def probe_media(video: Path) -> dict:
    """Return technical metrics for ``video`` through ffprobe."""
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_streams", "-show_format", str(video),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise QaError((proc.stderr or "ffprobe failed").strip()[:400])
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise QaError(f"ffprobe returned invalid JSON: {exc}") from None

    streams = data.get("streams") or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    vs = video_streams[0] if video_streams else {}
    audio = audio_streams[0] if audio_streams else {}

    nb_frames_raw = vs.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        nb_frames = int(nb_frames_raw)
    else:
        pkt = subprocess.run(
            [
                "ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(video),
            ],
            capture_output=True,
            text=True,
        )
        values = (pkt.stdout or "0").strip().splitlines() or ["0"]
        nb_frames = int(values[0] or 0)

    duration_raw = vs.get("duration") or (data.get("format") or {}).get("duration") or 0.0
    try:
        duration = float(duration_raw)
    except (TypeError, ValueError):
        duration = 0.0

    try:
        sample_rate = int(audio.get("sample_rate") or 0)
    except (TypeError, ValueError):
        sample_rate = 0
    try:
        channels = int(audio.get("channels") or 0)
    except (TypeError, ValueError):
        channels = 0

    size_bytes = 0
    try:
        size_bytes = int((data.get("format") or {}).get("size") or 0)
    except (TypeError, ValueError):
        size_bytes = 0

    return {
        "width": int(vs.get("width") or 0),
        "height": int(vs.get("height") or 0),
        "fps": parse_fraction(vs.get("avg_frame_rate")) or parse_fraction(vs.get("r_frame_rate")),
        "codec_name": str(vs.get("codec_name") or ""),
        "pix_fmt": str(vs.get("pix_fmt") or ""),
        "nb_frames": nb_frames,
        "duration_s": round(duration, 6),
        "video_streams": len(video_streams),
        "audio_streams": len(audio_streams),
        "audio_codec": str(audio.get("codec_name") or ""),
        "sample_rate": sample_rate,
        "channels": channels,
        "size_bytes": size_bytes,
    }


def decode_check(video: Path) -> list[str]:
    """Full decode; return the list of reported errors (empty means clean)."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    lines = [line.strip() for line in (proc.stderr or "").splitlines() if line.strip()]
    if proc.returncode != 0:
        lines.append(f"ffmpeg exit {proc.returncode}")
    return lines


def measure_levels(video: Path) -> tuple[float | None, float | None]:
    """Return (peak dB, mean dB) through the ``volumedetect`` filter."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(video), "-vn",
         "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    stderr = proc.stderr or ""
    peak_match = _PEAK_RE.search(stderr)
    mean_match = _MEAN_RE.search(stderr)
    peak = float(peak_match.group(1)) if peak_match else None
    mean = float(mean_match.group(1)) if mean_match else None
    return peak, mean


def _check(name: str, ok: bool, detail: str) -> dict:
    return {"check": name, "ok": bool(ok), "detail": detail}


def evaluate(metrics: dict, decode_errors: list[str], peak_db: float | None,
             profile: str) -> dict:
    """Build a report with one entry per check and a global verdict."""
    if profile not in PROFILES:
        raise QaError(f"unknown profile '{profile}' (expected {', '.join(PROFILES)})")
    expected = PROFILES[profile]
    checks: list[dict] = []

    checks.append(_check(
        "resolution",
        metrics["width"] == expected["width"] and metrics["height"] == expected["height"],
        f"{metrics['width']}x{metrics['height']} (expected {expected['width']}x{expected['height']})",
    ))
    checks.append(_check(
        "frame_rate",
        abs(metrics["fps"] - FPS_TARGET) <= FPS_TOLERANCE,
        f"{metrics['fps']:.4f} fps (expected {FPS_TARGET} +/- {FPS_TOLERANCE})",
    ))
    checks.append(_check(
        "video_codec",
        metrics["codec_name"] == EXPECTED_CODEC,
        f"{metrics['codec_name'] or 'none'} (expected {EXPECTED_CODEC})",
    ))
    checks.append(_check(
        "pixel_format",
        metrics["pix_fmt"] == EXPECTED_PIX_FMT,
        f"{metrics['pix_fmt'] or 'none'} (expected {EXPECTED_PIX_FMT})",
    ))
    checks.append(_check(
        "frame_count",
        metrics["nb_frames"] > 0 and metrics["duration_s"] > 0,
        f"{metrics['nb_frames']} frames / {metrics['duration_s']:.3f}s",
    ))
    checks.append(_check(
        "audio_stream",
        metrics["audio_streams"] == 1,
        f"{metrics['audio_streams']} audio stream(s) (expected 1)",
    ))
    checks.append(_check(
        "audio_format",
        metrics["sample_rate"] == EXPECTED_SAMPLE_RATE and metrics["channels"] == EXPECTED_CHANNELS,
        f"{metrics['sample_rate']} Hz / {metrics['channels']} ch "
        f"(expected {EXPECTED_SAMPLE_RATE} Hz / {EXPECTED_CHANNELS} ch)",
    ))
    checks.append(_check(
        "decode",
        not decode_errors,
        "clean" if not decode_errors else decode_errors[0][:200],
    ))
    checks.append(_check(
        "peak_level",
        peak_db is not None and PEAK_CEILING_DB >= peak_db >= SILENCE_FLOOR_DB,
        "unknown" if peak_db is None
        else f"{peak_db:.2f} dB (allowed {SILENCE_FLOOR_DB} .. {PEAK_CEILING_DB})",
    ))

    failed = [check["check"] for check in checks if not check["ok"]]
    return {
        "profile": profile,
        "verdict": "PASS" if not failed else "FAIL",
        "failed_checks": failed,
        "checks": checks,
    }


def build_report(video: Path, profile: str) -> dict:
    """Probe, decode, measure and evaluate one file; never raises for QA fails."""
    video = Path(video)
    metrics = probe_media(video)
    decode_errors = decode_check(video)
    peak_db, mean_db = measure_levels(video)
    report = evaluate(metrics, decode_errors, peak_db, profile)
    report["file"] = video.name
    report["technical"] = {
        **metrics,
        "peak_db": peak_db,
        "mean_db": mean_db,
        "decode_errors": len(decode_errors),
    }
    return report


def write_report(report: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def summary_line(report: dict) -> str:
    technical = report.get("technical", {})
    return (
        f"QA {report['verdict']} profile={report['profile']} "
        f"resolution={technical.get('width')}x{technical.get('height')} "
        f"fps={technical.get('fps', 0):.2f} frames={technical.get('nb_frames', 0)} "
        f"duration={technical.get('duration_s', 0):.3f}s "
        f"audio={technical.get('sample_rate', 0)}Hz/{technical.get('channels', 0)}ch "
        f"peak={technical.get('peak_db')}dB "
        f"decode_errors={technical.get('decode_errors', 0)}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qa_media.py",
        description="Quality gate for rendered course masters and reels.",
    )
    parser.add_argument("--profile", required=True, choices=sorted(PROFILES),
                        help="delivery profile to validate")
    parser.add_argument("--video", type=Path, required=True, help="MP4 to validate")
    parser.add_argument("--report", type=Path, default=None,
                        help="write the structured JSON report here")
    parser.add_argument("--ci-quiet", action="store_true",
                        help="print a single sanitized summary line")
    parser.add_argument("--json", action="store_true",
                        help="print the full report to stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    video = Path(args.video).expanduser()
    if not video.is_file():
        print(f"ERROR  video not found: {video.name}", file=sys.stderr)
        return 2

    try:
        report = build_report(video, args.profile)
    except (QaError, OSError) as error:
        print(f"ERROR  {error}", file=sys.stderr)
        return 2

    if args.report is not None:
        write_report(report, args.report)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.ci_quiet:
        print(summary_line(report))
    else:
        print(summary_line(report))
        for check in report["checks"]:
            print(f"  {'PASS' if check['ok'] else 'FAIL'}  "
                  f"{check['check']}: {check['detail']}")

    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
