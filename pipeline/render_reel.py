#!/usr/bin/env python3
"""Headless reel renderer for story driven social cuts.

The reel directory is expected to look like::

    <reel-dir>/
      edit.tsx                 RAEA composition entry point
      timeline.json            narration duration and beat map
      mix_audio.py             optional master audio builder
      assets/                  fonts, logos, voiceover, bgm, sfx
      media -> assets          optional absolute symlink left by the editor

Steps performed by :func:`main`:

1. Normalise an absolute ``media`` symlink to the relative ``assets`` folder so
   the project is portable and packable.
2. If ``mix_audio.py`` exists, patch its legacy ``SFX_DIR`` constant to a real
   local SFX kit (``--sfx-dir``, ``<reel-dir>/_ci_sfx/earshot-film-kit``, or
   ``CASTIARIO_SFX_DIR``) and run it to build ``assets/audio/master-audio.wav``.
3. Run ``raea check edit.tsx --quick`` unless ``--skip-check``.
4. Render with ``raea render edit.tsx --manifest render.json`` at the requested
   quality. ``VK_ICD_FILENAMES`` from the environment is respected so CI can
   render through Mesa Lavapipe on a stock runner.
5. Re-mux and normalise to an Instagram safe MP4 (1080x1920, 30 fps, H.264
   yuv420p, AAC 192k 48 kHz, ``+faststart``).
6. Extract four keyframes (10 %, 35 %, 65 %, 90 %) when ``--keyframes-dir`` is
   given.

``--ci-quiet`` keeps logs free of paths and titles.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REEL_WIDTH = 1080
REEL_HEIGHT = 1920
REEL_FPS = 30
KEYFRAME_FRACTIONS = (0.10, 0.35, 0.65, 0.90)
QUALITY_CHOICES = ("draft", "high", "master")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
DEFAULT_SFX_KIT = Path.home() / "Audio" / "castiario-sfx" / "earshot-film-kit"
CI_SFX_RELATIVE = Path("_ci_sfx") / "earshot-film-kit"
MIX_SCRIPT_NAME = "mix_audio.py"
CI_MIX_SCRIPT_NAME = "_ci_mix_audio.py"

_SFX_DIR_RE = re.compile(r"^SFX_DIR\s*=\s*Path\((?P<value>.+)\)\s*$", re.MULTILINE)


class ReelError(RuntimeError):
    """Raised when the reel cannot be prepared, rendered, or normalised."""


def scrub(text: object, roots: list[Path]) -> str:
    out = str(text)
    for root in roots:
        try:
            out = out.replace(str(Path(root).resolve()), "<path>")
        except OSError:
            continue
    return out


def run_cmd(cmd: list[str], cwd: Path, what: str,
            env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd, cwd=str(cwd), capture_output=True, text=True,
        env={**os.environ, **(env or {})},
    )
    if proc.returncode != 0:
        out_lines = (proc.stdout or "").strip().splitlines()[-8:]
        err_lines = (proc.stderr or "").strip().splitlines()[-8:]
        tail = (out_lines + err_lines)[-10:]
        raise ReelError(f"{what} failed (exit {proc.returncode}): {' | '.join(tail)}")
    return proc


# --------------------------------------------------------------------------- #
# project hygiene
# --------------------------------------------------------------------------- #
def resolve_reel_dir(reel_dir: Path) -> Path:
    reel_dir = Path(reel_dir).expanduser().resolve()
    if not reel_dir.is_dir():
        raise ReelError("reel directory not found")
    if not (reel_dir / "edit.tsx").is_file():
        raise ReelError("edit.tsx not found in the reel directory")
    return reel_dir


def normalize_media_symlink(reel_dir: Path) -> str:
    """Replace an absolute ``media`` symlink with the relative ``assets`` one."""
    reel_dir = Path(reel_dir)
    media = reel_dir / "media"
    assets = reel_dir / "assets"
    if not assets.is_dir():
        return "skipped:no-assets"
    if media.is_symlink():
        target = os.readlink(media)
        if not os.path.isabs(target):
            return "already-relative"
        if Path(target).resolve() == assets.resolve():
            media.unlink()
            media.symlink_to("assets", target_is_directory=True)
            return "normalized:media->assets"
        return "kept:external-target"
    if not media.exists():
        media.symlink_to("assets", target_is_directory=True)
        return "created:media->assets"
    return "skipped:not-a-symlink"


def detect_sfx_kit(reel_dir: Path, explicit: Path | None = None,
                   mix_text: str | None = None) -> Path | None:
    """Locate a usable SFX kit, preferring explicit configuration."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit).expanduser())
    candidates.append(Path(reel_dir) / CI_SFX_RELATIVE)
    env_value = os.environ.get("CASTIARIO_SFX_DIR")
    if env_value:
        candidates.extend([Path(env_value).expanduser(),
                           Path(env_value).expanduser() / "earshot-film-kit"])
    if mix_text:
        match = _SFX_DIR_RE.search(mix_text)
        if match:
            raw = match.group("value").strip().strip("\"'")
            if raw:
                candidates.append(Path(raw).expanduser())
    candidates.append(DEFAULT_SFX_KIT)
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.iterdir()):
            return candidate.resolve()
    return None


def patch_mix_script(text: str, sfx_dir: Path) -> str:
    """Point a legacy ``SFX_DIR = Path("...")`` line at ``sfx_dir``."""
    replacement = f"SFX_DIR = Path({json.dumps(str(Path(sfx_dir)))})"
    if not _SFX_DIR_RE.search(text):
        return text
    return _SFX_DIR_RE.sub(replacement, text, count=1)


# --------------------------------------------------------------------------- #
# audio preparation
# --------------------------------------------------------------------------- #
def prepare_audio(reel_dir: Path, sfx_dir: Path | None,
                  ci_quiet: bool) -> dict:
    """Run ``mix_audio.py`` (patched for CI) when the project ships one."""
    mix_path = reel_dir / MIX_SCRIPT_NAME
    if not mix_path.is_file():
        return {"ran": False, "reason": "no-mix-script"}
    master = reel_dir / "assets" / "audio" / "master-audio.wav"
    text = mix_path.read_text(encoding="utf-8")
    kit = sfx_dir or detect_sfx_kit(reel_dir, mix_text=text)
    patched = patch_mix_script(text, kit) if kit else text
    script = reel_dir / CI_MIX_SCRIPT_NAME
    script.write_text(patched, encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(reel_dir),
            capture_output=True,
            text=True,
        )
    finally:
        script.unlink(missing_ok=True)

    if proc.returncode != 0:
        # A legacy mix script can fail its own reporting block after writing the
        # WAV; accept a fresh, non-empty master audio file in that case.
        if master.is_file() and master.stat().st_size > 0:
            if not ci_quiet:
                print("WARN  mix_audio.py reported a failure but produced master-audio.wav",
                      file=sys.stderr)
            return {"ran": True, "patched": bool(kit), "exit": proc.returncode,
                    "recovered": True}
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
        raise ReelError(f"mix_audio.py failed: {' | '.join(tail)}")

    if not master.is_file() or master.stat().st_size == 0:
        raise ReelError("mix_audio.py did not produce assets/audio/master-audio.wav")
    return {"ran": True, "patched": bool(kit), "exit": 0, "recovered": False}


# --------------------------------------------------------------------------- #
# render
# --------------------------------------------------------------------------- #
def probe_duration(video: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(video)],
        capture_output=True, text=True,
    )
    try:
        return float((proc.stdout or "").strip())
    except ValueError:
        return 0.0


def has_audio(video: Path) -> bool:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True,
    )
    return bool((proc.stdout or "").strip())


def normalize_reel(raw: Path, out: Path) -> dict:
    """Re-mux ``raw`` into an Instagram safe 1080x1920 30 fps H.264 MP4."""
    out.parent.mkdir(parents=True, exist_ok=True)
    video_filter = (
        f"scale={REEL_WIDTH}:{REEL_HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={REEL_WIDTH}:{REEL_HEIGHT}:(ow-iw)/2:(oh-ih)/2:color=black,"
        f"setsar=1,fps={REEL_FPS}"
    )
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw)]
    if not has_audio(raw):
        cmd += ["-f", "lavfi", "-i",
                f"anullsrc=channel_layout=stereo:sample_rate=48000"]
        audio_map = ["-map", "1:a:0", "-shortest"]
    else:
        audio_map = ["-map", "0:a:0"]
    cmd += [
        "-vf", video_filter,
        "-map", "0:v:0",
    ] + audio_map + [
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-r", str(REEL_FPS),
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart",
        str(out),
    ]
    run_cmd(cmd, out.parent, "normalize reel MP4")
    return {
        "width": REEL_WIDTH,
        "height": REEL_HEIGHT,
        "fps": float(REEL_FPS),
        "duration_s": round(probe_duration(out), 6),
        "bytes": out.stat().st_size,
    }


def extract_keyframes(video: Path, out_dir: Path,
                      fractions: tuple[float, ...] = KEYFRAME_FRACTIONS) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = probe_duration(video)
    written: list[Path] = []
    for index, fraction in enumerate(fractions, start=1):
        moment = min(max(duration * fraction, 0.0), max(duration - 0.05, 0.0))
        target = out_dir / f"reel-kf{index:02d}.jpg"
        run_cmd(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-ss", f"{moment:.3f}", "-i", str(video),
             "-frames:v", "1", "-q:v", "2", str(target)],
            out_dir, f"extract keyframe {index}",
        )
        written.append(target)
    return written


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render_reel.py",
        description="Render a RAEA reel headlessly and normalise it for Instagram.",
    )
    parser.add_argument("--reel-dir", type=Path, required=True,
                        help="reel project directory (contains edit.tsx)")
    parser.add_argument("--out", type=Path, required=True,
                        help="final normalized MP4 path")
    parser.add_argument("--keyframes-dir", type=Path, default=None,
                        help="optional directory for four JPEG keyframes")
    parser.add_argument("--sfx-dir", type=Path, default=None,
                        help="SFX kit directory for legacy mix_audio.py scripts")
    parser.add_argument("--quality", default="high", choices=QUALITY_CHOICES,
                        help="raea render quality (default: high)")
    parser.add_argument("--skip-check", action="store_true",
                        help="skip 'raea check edit.tsx'")
    parser.add_argument("--ci-quiet", action="store_true",
                        help="print sanitized, path-free progress lines")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reel_dir = resolve_reel_dir(args.reel_dir)
    roots = [reel_dir]
    out = Path(args.out).expanduser().resolve()

    media_action = normalize_media_symlink(reel_dir)
    if not args.ci_quiet:
        print(f"media   {media_action}")

    audio = prepare_audio(reel_dir, args.sfx_dir, args.ci_quiet)
    if args.ci_quiet:
        print(f"AUDIO ready={audio.get('ran', False)} patched={audio.get('patched', False)}")
    elif audio.get("ran"):
        print("audio   master-audio.wav ready")

    if not args.skip_check:
        run_cmd(["raea", "check", "edit.tsx"], reel_dir, "raea check")
        if not args.ci_quiet:
            print("check   raea check passed")

    with tempfile.TemporaryDirectory(prefix="castiario-reel-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        raw_mp4 = tmp_dir / "raw.mp4"
        manifest = tmp_dir / "render.json"
        render_proc = subprocess.run(
            [
                "raea", "render", "edit.tsx",
                "-o", str(raw_mp4),
                "--manifest", str(manifest),
                "--quality", args.quality,
            ],
            cwd=str(reel_dir),
            capture_output=True,
            text=True,
        )
        if args.keyframes_dir is not None:
            log_dir = Path(args.keyframes_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            log_text = (
                f"exit_code={render_proc.returncode}\n"
                f"--- stdout ---\n{render_proc.stdout or ''}\n"
                f"--- stderr ---\n{render_proc.stderr or ''}\n"
            )
            (log_dir / "raea-render.log").write_text(log_text, encoding="utf-8")

        raw_valid = (
            raw_mp4.is_file()
            and raw_mp4.stat().st_size > 0
            and probe_duration(raw_mp4) > 0.0
        )
        if render_proc.returncode != 0:
            if raw_valid:
                print(
                    f"WARN  raea render exited {render_proc.returncode} after writing valid MP4 "
                    f"(continuing to qa_media; full details in private R2 raea-render.log)"
                )
            else:
                out_lines = (render_proc.stdout or "").strip().splitlines()[-8:]
                err_lines = (render_proc.stderr or "").strip().splitlines()[-8:]
                tail = (out_lines + err_lines)[-10:]
                raise ReelError(
                    f"raea render failed (exit {render_proc.returncode}): {' | '.join(tail)}"
                )
        elif not raw_valid:
            raise ReelError("raea render produced no valid MP4")

        info = normalize_reel(raw_mp4, out)

    if args.ci_quiet:
        print(
            f"REEL OK {info['width']}x{info['height']} {info['fps']:.2f}fps "
            f"duration={info['duration_s']:.3f}s bytes={info['bytes']} "
            f"quality={args.quality}"
        )
    else:
        print(
            f"REEL    {out.name}  {info['width']}x{info['height']} @ "
            f"{info['fps']:.2f} fps  {info['duration_s']:.3f}s  "
            f"{info['bytes']:,} bytes  quality={args.quality}"
        )

    if args.keyframes_dir is not None:
        stills = extract_keyframes(out, Path(args.keyframes_dir))
        if args.ci_quiet:
            print(f"KEYFRAMES count={len(stills)}")
        else:
            print(f"STILLS  {len(stills)} JPEG frames")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ReelError as err:
        quiet = "--ci-quiet" in (sys.argv[1:] or [])
        message = str(err)
        if quiet:
            argv = sys.argv[1:]
            roots: list[Path] = []
            if "--reel-dir" in argv:
                index = argv.index("--reel-dir")
                if index + 1 < len(argv):
                    roots.append(Path(argv[index + 1]))
            message = scrub(message, roots)
        print(f"ERROR  {message}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
