#!/usr/bin/env python3
"""Headless 4:5 carousel renderer built on RAEA and ffmpeg.

The carousel directory is expected to look like::

    <carousel-dir>/
      edit.tsx                 RAEA composition entry point (const TOTAL = 7)
      components/              local components or symlinks to the brand kit
      assets/                  fonts, logos, brand icons (real folders or symlinks)
      media -> assets          optional absolute symlink left by the editor
      out/                     previous local exports, always excluded

Steps performed by :func:`main`:

1. Normalise an absolute ``media`` symlink to the relative ``assets`` folder.
2. Render frames ``0`` .. ``N-1`` with ``raea render edit.tsx --at ... -o DIR``
   and fall back to one ``--frame <i>`` call per still when the bulk render
   does not produce exactly ``N`` PNGs.
3. Convert every still to ``slide-01.jpg`` .. ``slide-NN.jpg`` and verify the
   exact 1080x1350 resolution with ``ffprobe``.
4. Build ``preview-grid.jpg`` (4x2 or 4x3 contact sheet) and ``preview.mp4``
   (1080x1350, 30 fps, H.264 High 4.0, silent 48 kHz stereo AAC) for direct
   Telegram ``sendVideo`` previews.
5. Write a sanitized ``qa-report.json`` with a PASS/FAIL verdict.

``--ci-quiet`` keeps logs free of captions and personal paths.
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

try:  # pragma: no cover - exercised through both import styles
    from .render_reel import normalize_media_symlink
except ImportError:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from render_reel import normalize_media_symlink  # type: ignore[no-redef]

CAROUSEL_WIDTH = 1080
CAROUSEL_HEIGHT = 1350
PREVIEW_FPS = 30
DEFAULT_SLIDE_DURATION = 3.0
DEFAULT_FRAMES = 7
MAX_SLIDES = 12
SLIDE_GLOB = "slide-*.jpg"
GRID_NAME = "preview-grid.jpg"
PREVIEW_NAME = "preview.mp4"
REPORT_NAME = "qa-report.json"

_TOTAL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+TOTAL\s*=\s*(\d+)\s*;?",
    re.MULTILINE,
)


class CarouselError(RuntimeError):
    """Raised when the carousel cannot be rendered, converted, or verified."""


def scrub(text: object, roots: list[Path]) -> str:
    out = str(text)
    for root in roots:
        try:
            out = out.replace(str(Path(root).resolve()), "<path>")
        except OSError:
            continue
    return out


# --------------------------------------------------------------------------- #
# project hygiene
# --------------------------------------------------------------------------- #
def resolve_carousel_dir(carousel_dir: Path) -> Path:
    carousel_dir = Path(carousel_dir).expanduser().resolve()
    if not carousel_dir.is_dir():
        raise CarouselError("carousel directory not found")
    if not (carousel_dir / "edit.tsx").is_file():
        raise CarouselError("edit.tsx not found in the carousel directory")
    return carousel_dir


def detect_frame_count(carousel_dir: Path, text: str | None = None) -> int | None:
    """Read ``TOTAL = <N>`` from ``edit.tsx`` when present."""
    carousel_dir = Path(carousel_dir)
    if text is None:
        edit_path = carousel_dir / "edit.tsx"
        if not edit_path.is_file():
            return None
        text = edit_path.read_text(encoding="utf-8")
    match = _TOTAL_RE.search(text)
    if not match:
        return None
    value = int(match.group(1))
    return value if value > 0 else None


def parse_frames(value: int | None, detected: int | None) -> int:
    if value is not None and int(value) > 0:
        return int(value)
    if detected:
        return int(detected)
    return DEFAULT_FRAMES


def grid_layout(count: int) -> tuple[int, int]:
    """Return ``(columns, rows)`` for the contact sheet."""
    if count <= 8:
        return 4, 2
    if count <= MAX_SLIDES:
        return 4, 3
    raise CarouselError(f"carousel supports at most {MAX_SLIDES} slides")


# --------------------------------------------------------------------------- #
# process helpers
# --------------------------------------------------------------------------- #
def run_cmd(cmd: list[str], cwd: Path, what: str,
            env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd, cwd=str(cwd), capture_output=True, text=True,
        env={**os.environ, **(env or {})},
    )
    if proc.returncode != 0:
        out_lines = (proc.stdout or "").strip().splitlines()[-6:]
        err_lines = (proc.stderr or "").strip().splitlines()[-6:]
        tail = (out_lines + err_lines)[-8:]
        raise CarouselError(f"{what} failed (exit {proc.returncode}): {' | '.join(tail)}")
    return proc


def probe_dimensions(path: Path) -> tuple[int, int]:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    values = (proc.stdout or "").strip().split(",")
    if len(values) < 2:
        return 0, 0
    try:
        return int(values[0]), int(values[1])
    except ValueError:
        return 0, 0


def probe_duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float((proc.stdout or "").strip())
    except ValueError:
        return 0.0


# --------------------------------------------------------------------------- #
# render + normalise
# --------------------------------------------------------------------------- #
def _sorted_pngs(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (path for path in directory.iterdir()
         if path.is_file() and path.suffix.lower() == ".png"),
        key=lambda path: path.name,
    )


def render_frames(carousel_dir: Path, frames: int, png_dir: Path,
                  quality: str = "high") -> list[Path]:
    """Render ``frames`` stills and return them in composition order."""
    carousel_dir = Path(carousel_dir)
    png_dir = Path(png_dir)
    png_dir.mkdir(parents=True, exist_ok=True)
    at_values = ",".join(str(index) for index in range(frames))
    run_cmd(
        ["raea", "render", "edit.tsx", "--at", at_values, "-o", str(png_dir),
         "--quality", quality],
        carousel_dir, "raea render --at",
    )
    stills = _sorted_pngs(png_dir)
    if len(stills) == frames:
        return stills

    # Fallback: some RAEA builds write a single file or unrelated names for
    # ``--at``. Render each frame explicitly instead.
    for index in range(frames):
        target = png_dir / f"frame-{index:05d}.png"
        run_cmd(
            ["raea", "render", "edit.tsx", "--frame", str(index),
             "-o", str(target), "--quality", quality],
            carousel_dir, f"raea render --frame {index}",
        )
    stills = [png_dir / f"frame-{index:05d}.png" for index in range(frames)]
    missing = [path.name for path in stills if not path.is_file()]
    if missing:
        raise CarouselError(
            f"raea render produced {len(stills) - len(missing)} of {frames} stills"
        )
    return stills


def convert_slide(png: Path, jpg: Path) -> None:
    run_cmd(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(png), "-q:v", "2", str(jpg)],
        jpg.parent, f"convert {jpg.name}",
    )


def normalize_slides(stills: list[Path], out_dir: Path) -> list[Path]:
    """Write ``slide-01.jpg`` .. ``slide-NN.jpg`` and verify 1080x1350."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slides: list[Path] = []
    for index, png in enumerate(stills, start=1):
        target = out_dir / f"slide-{index:02d}.jpg"
        convert_slide(png, target)
        width, height = probe_dimensions(target)
        if (width, height) != (CAROUSEL_WIDTH, CAROUSEL_HEIGHT):
            raise CarouselError(
                f"{target.name} is {width}x{height}, expected "
                f"{CAROUSEL_WIDTH}x{CAROUSEL_HEIGHT}"
            )
        slides.append(target)
    return slides


def build_preview(slides: list[Path], out: Path,
                  slide_duration: float = DEFAULT_SLIDE_DURATION) -> dict:
    """Mux the slide JPEGs into a silent 1080x1350 preview MP4."""
    slides = [Path(path) for path in slides]
    if not slides:
        raise CarouselError("no slides to preview")
    duration = max(float(slide_duration), 0.1)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = duration * len(slides)

    inputs: list[str] = []
    chains: list[str] = []
    labels: list[str] = []
    for index, slide in enumerate(slides):
        inputs += ["-loop", "1", "-t", f"{duration:.3f}", "-i", str(slide)]
        chains.append(
            f"[{index}:v]scale={CAROUSEL_WIDTH}:{CAROUSEL_HEIGHT},"
            f"setsar=1,fps={PREVIEW_FPS}[v{index}]"
        )
        labels.append(f"[v{index}]")
    chains.append(
        f"{''.join(labels)}concat=n={len(slides)}:v=1:a=0,"
        "scale=in_range=pc:out_range=tv,format=yuv420p[vout]"
    )
    run_cmd(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs,
         "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
         "-filter_complex", ";".join(chains),
         "-map", "[vout]", "-map", f"{len(slides)}:a:0",
         "-c:v", "libx264", "-profile:v", "high", "-level:v", "4.0",
         "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", "-r", str(PREVIEW_FPS),
         "-t", f"{total:.3f}",
         "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
         "-movflags", "+faststart", "-shortest",
         str(out)],
        out.parent, "build carousel preview MP4",
    )

    width, height = probe_dimensions(out)
    if (width, height) != (CAROUSEL_WIDTH, CAROUSEL_HEIGHT):
        raise CarouselError(
            f"preview is {width}x{height}, expected "
            f"{CAROUSEL_WIDTH}x{CAROUSEL_HEIGHT}"
        )
    return {
        "width": width,
        "height": height,
        "fps": float(PREVIEW_FPS),
        "duration_s": round(probe_duration(out), 3),
        "bytes": out.stat().st_size,
        "slide_duration_s": round(duration, 3),
    }


def build_grid(slides: list[Path], out: Path) -> dict:
    """Tile the slides into one contact sheet with an Obsidian background."""
    slides = [Path(path) for path in slides]
    if not slides:
        raise CarouselError("no slides to tile")
    columns, rows = grid_layout(len(slides))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pattern = str(slides[0].parent / "slide-%02d.jpg")
    run_cmd(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", "1", "-start_number", "1", "-i", pattern,
            "-vf",
            f"scale=360:450,tile={columns}x{rows}:padding=0:margin=0:"
            "color=0x070a10",
            "-frames:v", "1", "-q:v", "2", str(out),
        ],
        out.parent, "build carousel preview grid",
    )
    width, height = probe_dimensions(out)
    return {
        "columns": columns,
        "rows": rows,
        "width": width,
        "height": height,
        "bytes": out.stat().st_size,
    }


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def write_report(out_dir: Path, payload: dict) -> Path:
    """Write sanitized JSON containing technical metrics only."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / REPORT_NAME
    target.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target


def pass_report(frames: int, slides: list[Path], grid: dict,
                preview: dict, slide_duration: float) -> dict:
    return {
        "profile": "carousel",
        "verdict": "PASS",
        "slide_count": len(slides),
        "requested_frames": frames,
        "width": CAROUSEL_WIDTH,
        "height": CAROUSEL_HEIGHT,
        "slide_duration_s": round(float(slide_duration), 3),
        "slides": [
            {
                "index": index,
                "name": Path(slide).name,
                "width": CAROUSEL_WIDTH,
                "height": CAROUSEL_HEIGHT,
            }
            for index, slide in enumerate(slides, start=1)
        ],
        "grid": grid,
        "preview": preview,
    }


def fail_report(frames: int, reason: str) -> dict:
    return {
        "profile": "carousel",
        "verdict": "FAIL",
        "requested_frames": frames,
        "width": CAROUSEL_WIDTH,
        "height": CAROUSEL_HEIGHT,
        "reason": reason[:200],
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render_carousel.py",
        description="Render a 4:5 RAEA carousel and build preview artefacts.",
    )
    parser.add_argument("--carousel-dir", type=Path, required=True,
                        help="carousel project directory (contains edit.tsx)")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="directory that receives slides and previews")
    parser.add_argument("--frames", type=int, default=None,
                        help="number of slides (default: TOTAL from edit.tsx)")
    parser.add_argument("--slide-duration", type=float,
                        default=DEFAULT_SLIDE_DURATION,
                        help="seconds per slide in the preview MP4")
    parser.add_argument("--quality", default="high",
                        choices=("draft", "high", "master"),
                        help="raea render quality (default: high)")
    parser.add_argument("--ci-quiet", action="store_true",
                        help="print sanitized, path-free progress lines")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    carousel_dir = resolve_carousel_dir(args.carousel_dir)
    out_dir = Path(args.out_dir).expanduser().resolve()
    roots = [carousel_dir, out_dir]
    frames = parse_frames(args.frames, detect_frame_count(carousel_dir))

    media_action = normalize_media_symlink(carousel_dir)
    if not args.ci_quiet:
        print(f"media   {media_action}")

    try:
        if frames > MAX_SLIDES:
            raise CarouselError(f"carousel supports at most {MAX_SLIDES} slides")
        out_dir.mkdir(parents=True, exist_ok=True)
        for stale in out_dir.glob(SLIDE_GLOB):
            stale.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory(prefix="castiario-carousel-") as tmp:
            stills = render_frames(carousel_dir, frames, Path(tmp), args.quality)
            slides = normalize_slides(stills, out_dir)
        grid = build_grid(slides, out_dir / GRID_NAME)
        preview = build_preview(slides, out_dir / PREVIEW_NAME,
                                args.slide_duration)
        write_report(
            out_dir,
            pass_report(frames, slides, grid, preview, args.slide_duration),
        )
    except CarouselError as error:
        reason = scrub(error, roots)
        try:
            write_report(out_dir, fail_report(frames, reason))
        except OSError:
            pass
        raise CarouselError(reason) from None

    if args.ci_quiet:
        print(
            f"CAROUSEL media={media_action} frames={len(slides)} "
            f"{CAROUSEL_WIDTH}x{CAROUSEL_HEIGHT} "
            f"preview={preview['duration_s']:.3f}s bytes={preview['bytes']}"
        )
    else:
        print(
            f"CAROUSEL {len(slides)} slides  {CAROUSEL_WIDTH}x{CAROUSEL_HEIGHT}  "
            f"preview {preview['duration_s']:.3f}s  {preview['bytes']:,} bytes"
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CarouselError as err:
        quiet = "--ci-quiet" in (sys.argv[1:] or [])
        message = str(err)
        if quiet:
            argv = sys.argv[1:]
            roots: list[Path] = []
            for flag in ("--carousel-dir", "--out-dir"):
                if flag in argv:
                    index = argv.index(flag)
                    if index + 1 < len(argv):
                        roots.append(Path(argv[index + 1]))
            message = scrub(message, roots)
        print(f"ERROR  {message}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
