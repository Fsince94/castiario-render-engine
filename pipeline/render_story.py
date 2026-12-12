#!/usr/bin/env python3
"""Portable runner for self-contained Castiario Story builders.

A story directory is expected to look like::

    <story-dir>/
      build_story.py           self-contained 9:16 Story builder
      assets/ components/      optional local sources
      _ci_source/video.mp4     optional source clip bundled by dispatch.py
      _ci_assets/              fonts, logos, and bgm bundled by dispatch.py
      _ci_sfx/earshot-film-kit SFX kit bundled by dispatch.py
      out/                     previous local exports, always excluded

:func:`main` copies ``build_story.py`` to a temporary location, injects
environment driven overrides (``CASTIARIO_STORY_DIR``,
``CASTIARIO_SOURCE_VIDEO``, ``CASTIARIO_ASSETS_ROOT``, ``CASTIARIO_SFX_DIR``,
``CASTIARIO_OUT_MP4``, ``CASTIARIO_GRID_JPG``), and rewrites legacy hardcoded
``/home/...`` literals so the story runs unchanged inside GitHub Actions. It
then executes the script, verifies the MP4, and extracts ``preview-grid.jpg``
with ffmpeg when the script did not write one.

``--ci-quiet`` keeps logs free of captions and personal paths.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

STORY_SCRIPT = "build_story.py"
CI_SOURCE_RELATIVE = Path("_ci_source") / "video.mp4"
CI_ASSETS_RELATIVE = Path("_ci_assets")
CI_SFX_RELATIVE = Path("_ci_sfx") / "earshot-film-kit"
DEFAULT_SFX_KIT = Path.home() / "Audio" / "castiario-sfx" / "earshot-film-kit"
GRID_NAME = "preview-grid.jpg"
GRID_COLUMNS = 3
GRID_ROWS = 2
GRID_CELL_W = 360
GRID_CELL_H = 640
BACKGROUND = "0x070a10"
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm", ".m4v")

CONST_ENV = {
    "SOURCE_VIDEO": "CASTIARIO_SOURCE_VIDEO",
    "ASSETS_ROOT": "CASTIARIO_ASSETS_ROOT",
    "SFX_DIR": "CASTIARIO_SFX_DIR",
    "FONTS_DIR": "CASTIARIO_FONTS_DIR",
    "BGM_MP3": "CASTIARIO_BGM_PATH",
    "ICON_PNG": "CASTIARIO_ICON_PATH",
}
OUT_ENV = "CASTIARIO_OUT_MP4"
GRID_ENV = "CASTIARIO_GRID_JPG"

_CONST_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<name>[A-Z][A-Z0-9_]*)"
    r"\s*=\s*(?P<expr>Path\(.*\))\s*$",
    re.MULTILINE,
)
_OUT_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<name>out_mp4|out_path|master_mp4|OUT_MP4)"
    r"\s*=\s*(?P<expr>.+)$",
    re.MULTILINE,
)
_GRID_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<name>grid_jpg|grid_path|GRID_JPG)"
    r"\s*=\s*(?P<expr>.+)$",
    re.MULTILINE,
)
_LITERAL_RE = re.compile(r'(?P<quote>")(?P<value>/[^"\n]*)(?P=quote)')
_ASSETS_LITERAL_RE = re.compile(
    r'^ASSETS_ROOT\s*=\s*Path\("(?P<value>[^"]+)"\)', re.MULTILINE
)
_SFX_LITERAL_RE = re.compile(
    r'^SFX_DIR\s*=\s*Path\("(?P<value>[^"]+)"\)', re.MULTILINE
)
_SOURCE_LITERAL_RE = re.compile(
    r'^SOURCE_VIDEO\s*=\s*Path\("(?P<value>[^"]+)"\)', re.MULTILINE
)


class StoryError(RuntimeError):
    """Raised when the story cannot be prepared, built, or verified."""


def scrub(text: object, roots: list[Path]) -> str:
    out = str(text)
    for root in roots:
        try:
            out = out.replace(str(Path(root).resolve()), "<path>")
        except OSError:
            continue
    return out


def probe_dimensions(path: Path) -> tuple[int, int]:
    """Return ``(width, height)`` of the first video stream."""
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


# --------------------------------------------------------------------------- #
# project discovery
# --------------------------------------------------------------------------- #
def resolve_story_dir(story_dir: Path) -> Path:
    story_dir = Path(story_dir).expanduser().resolve()
    if not story_dir.is_dir():
        raise StoryError("story directory not found")
    if not (story_dir / STORY_SCRIPT).is_file():
        raise StoryError(f"{STORY_SCRIPT} not found in the story directory")
    return story_dir


def read_story_script(story_dir: Path) -> str:
    return (Path(story_dir) / STORY_SCRIPT).read_text(encoding="utf-8")


def _first_existing(candidates: list[Path | None]) -> Path | None:
    for candidate in candidates:
        if candidate is None:
            continue
        path = Path(candidate).expanduser()
        if path.is_file():
            return path.resolve()
    return None


def detect_source_video(story_dir: Path, text: str,
                        explicit: Path | None = None) -> Path | None:
    story_dir = Path(story_dir)
    candidates: list[Path | None] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_value = os.environ.get("CASTIARIO_SOURCE_VIDEO")
    if env_value:
        candidates.append(Path(env_value))
    candidates.append(story_dir / CI_SOURCE_RELATIVE)
    match = _SOURCE_LITERAL_RE.search(text)
    if match:
        candidates.append(Path(match.group("value")))
    return _first_existing(candidates)


def detect_assets_root(story_dir: Path, text: str,
                       explicit: Path | None = None) -> Path | None:
    story_dir = Path(story_dir)
    candidates: list[Path | None] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_value = os.environ.get("CASTIARIO_ASSETS_ROOT")
    if env_value:
        candidates.append(Path(env_value))
    candidates.append(story_dir / CI_ASSETS_RELATIVE)
    match = _ASSETS_LITERAL_RE.search(text)
    if match:
        candidates.append(Path(match.group("value")))
    for candidate in candidates:
        if candidate is None:
            continue
        path = Path(candidate).expanduser()
        if path.is_dir() and any(path.iterdir()):
            return path.resolve()
    return None


def detect_sfx_kit(story_dir: Path, text: str,
                   explicit: Path | None = None) -> Path | None:
    story_dir = Path(story_dir)
    candidates: list[Path | None] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_value = os.environ.get("CASTIARIO_SFX_DIR")
    if env_value:
        candidates.extend([
            Path(env_value), Path(env_value) / "earshot-film-kit",
        ])
    candidates.append(story_dir / CI_SFX_RELATIVE)
    match = _SFX_LITERAL_RE.search(text)
    if match:
        candidates.append(Path(match.group("value")))
    candidates.append(DEFAULT_SFX_KIT)
    for candidate in candidates:
        if candidate is None:
            continue
        path = Path(candidate).expanduser()
        if path.is_dir() and any(path.iterdir()):
            return path.resolve()
    return None


# --------------------------------------------------------------------------- #
# portable script preparation
# --------------------------------------------------------------------------- #
def _ci_literal_override(value: str, story_dir: Path,
                         source_video: Path | None,
                         assets_root: Path | None,
                         sfx_kit: Path | None) -> str | None:
    """Map a legacy absolute literal onto a bundled ``_ci_*`` directory."""
    story_dir = Path(story_dir)
    lowered = value.lower()
    if value.endswith(VIDEO_SUFFIXES):
        ci_source = story_dir / CI_SOURCE_RELATIVE
        if ci_source.is_file():
            return str(ci_source)
        if source_video is not None:
            return str(source_video)
    if assets_root is not None and "/assets" in value:
        index = value.find("/assets")
        tail = value[index + len("/assets"):]
        return str(Path(assets_root)) + tail
    ci_assets = story_dir / CI_ASSETS_RELATIVE
    if ci_assets.is_dir() and "/assets" in value:
        index = value.find("/assets")
        tail = value[index + len("/assets"):]
        return str(ci_assets) + tail
    if sfx_kit is not None and "castiario-sfx" in lowered:
        marker = "/castiario-sfx"
        index = value.find(marker)
        tail = value[index + len(marker):]
        kit = Path(sfx_kit)
        root = kit.parent if kit.name == "earshot-film-kit" else kit
        return str(root) + tail
    ci_sfx = story_dir / CI_SFX_RELATIVE
    if ci_sfx.is_dir() and "castiario-sfx" in lowered:
        marker = "/castiario-sfx"
        index = value.find(marker)
        tail = value[index + len(marker):]
        return str(ci_sfx.parent) + tail
    return None


def patch_story_script(text: str, story_dir: Path,
                       source_video: Path | None = None,
                       assets_root: Path | None = None,
                       sfx_kit: Path | None = None,
                       out_mp4: Path | None = None,
                       grid_jpg: Path | None = None) -> str:
    """Return a copy of ``text`` that honours CASTIARIO_* environment values."""
    patched = text
    if "from __future__ import annotations" in patched:
        patched = patched.replace(
            "from __future__ import annotations",
            "from __future__ import annotations\nimport os as _castiario_os", 1,
        )
    else:
        patched = "import os as _castiario_os\n" + patched

    def const_repl(match: re.Match) -> str:
        name = match.group("name")
        env_name = CONST_ENV.get(name)
        if not env_name:
            return match.group(0)
        return (
            f"{match.group('indent')}{name} = Path("
            f"_castiario_os.environ.get({json.dumps(env_name)}) or "
            f"{match.group('expr')})"
        )

    patched = _CONST_RE.sub(const_repl, patched)

    if out_mp4 is not None:
        patched = _OUT_RE.sub(
            lambda m: (
                f"{m.group('indent')}{m.group('name')} = Path("
                f"_castiario_os.environ.get(\"CASTIARIO_OUT_MP4\") or "
                f"{m.group('expr')})"
            ),
            patched,
        )
    if grid_jpg is not None:
        patched = _GRID_RE.sub(
            lambda m: (
                f"{m.group('indent')}{m.group('name')} = Path("
                f"_castiario_os.environ.get(\"CASTIARIO_GRID_JPG\") or "
                f"{m.group('expr')})"
            ),
            patched,
        )

    def literal_repl(match: re.Match) -> str:
        value = match.group("value")
        replacement = _ci_literal_override(
            value, story_dir, source_video, assets_root, sfx_kit
        )
        if replacement is None:
            return match.group(0)
        return json.dumps(replacement)

    patched = _LITERAL_RE.sub(literal_repl, patched)
    return patched


def supports_ci_work(text: str) -> bool:
    return "--ci-work" in text or "ci_work" in text


def prepare_script(story_dir: Path, work_dir: Path, text: str,
                   source_video: Path | None, assets_root: Path | None,
                   sfx_kit: Path | None, out_mp4: Path,
                   grid_jpg: Path) -> Path:
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    target = work_dir / STORY_SCRIPT
    target.write_text(
        patch_story_script(
            text, story_dir, source_video, assets_root, sfx_kit, out_mp4, grid_jpg
        ),
        encoding="utf-8",
    )
    return target


# --------------------------------------------------------------------------- #
# execution
# --------------------------------------------------------------------------- #
def _newest_mp4(directory: Path) -> Path | None:
    if not directory.is_dir():
        return None
    videos = [
        path for path in directory.rglob("*.mp4")
        if path.is_file() and path.stat().st_size > 0
    ]
    if not videos:
        return None
    return max(videos, key=lambda path: path.stat().st_mtime)


def _newest_grid(directory: Path) -> Path | None:
    if not directory.is_dir():
        return None
    matches = sorted(directory.rglob(GRID_NAME))
    return matches[-1] if matches else None


def extract_grid(video: Path, out: Path,
                 columns: int = GRID_COLUMNS, rows: int = GRID_ROWS) -> Path:
    """Extract a ``columns x rows`` Story contact sheet from ``video``."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(video)],
        capture_output=True, text=True,
    )
    try:
        duration = float((proc.stdout or "").strip())
    except ValueError:
        duration = 0.0
    cells = max(columns * rows, 1)
    rate = cells / duration if duration > 0 else 1.0
    video_filter = (
        f"fps={rate:.6f},"
        f"scale={GRID_CELL_W}:{GRID_CELL_H}:force_original_aspect_ratio=decrease,"
        f"pad={GRID_CELL_W}:{GRID_CELL_H}:(ow-iw)/2:(oh-ih)/2:color={BACKGROUND},"
        f"tile={columns}x{rows}:padding=0:margin=0:color={BACKGROUND}"
    )
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(video), "-vf", video_filter, "-frames:v", "1",
         "-q:v", "2", str(out)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        tail = (proc.stderr or "").strip().splitlines()[-6:]
        raise StoryError(f"grid extraction failed: {' | '.join(tail)}")
    return out


def run_story(story_dir: Path, out_mp4: Path, grid_jpg: Path,
              source_video: Path | None = None,
              assets_root: Path | None = None,
              sfx_kit: Path | None = None,
              script_text: str | None = None) -> dict:
    story_dir = Path(story_dir)
    out_mp4 = Path(out_mp4).expanduser().resolve()
    grid_jpg = Path(grid_jpg).expanduser().resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    grid_jpg.parent.mkdir(parents=True, exist_ok=True)
    text = script_text if script_text is not None else read_story_script(story_dir)
    roots = [story_dir, out_mp4.parent, grid_jpg.parent]

    with tempfile.TemporaryDirectory(prefix="castiario-story-") as work_str:
        work_dir = Path(work_str)
        script = prepare_script(
            story_dir, work_dir, text, source_video, assets_root, sfx_kit,
            out_mp4, grid_jpg,
        )
        env = {
            **os.environ,
            "CASTIARIO_STORY_DIR": str(story_dir),
            "CASTIARIO_OUT_MP4": str(out_mp4),
            "CASTIARIO_GRID_JPG": str(grid_jpg),
        }
        if source_video is not None:
            env["CASTIARIO_SOURCE_VIDEO"] = str(source_video)
        if assets_root is not None:
            env["CASTIARIO_ASSETS_ROOT"] = str(assets_root)
        if sfx_kit is not None:
            env["CASTIARIO_SFX_DIR"] = str(sfx_kit)
        cmd = [sys.executable, str(script)]
        if supports_ci_work(text):
            cmd += ["--ci-work", str(work_dir)]
        proc = subprocess.run(
            cmd, cwd=str(story_dir), capture_output=True, text=True, env=env,
        )
        if proc.returncode != 0:
            lines = (
                (proc.stdout or "").strip().splitlines()[-6:]
                + (proc.stderr or "").strip().splitlines()[-6:]
            )[-8:]
            raise StoryError(
                f"{STORY_SCRIPT} failed (exit {proc.returncode}): "
                f"{scrub(' | '.join(lines), roots)}"
            )

        if not out_mp4.is_file() or out_mp4.stat().st_size == 0:
            fallback = _newest_mp4(work_dir / "out") or _newest_mp4(work_dir)
            if fallback is None:
                raise StoryError(f"{STORY_SCRIPT} produced no MP4")
            shutil.copyfile(fallback, out_mp4)

        grid_written = grid_jpg.is_file() and grid_jpg.stat().st_size > 0
        if not grid_written:
            fallback_grid = _newest_grid(work_dir / "out")
            if fallback_grid is not None:
                shutil.copyfile(fallback_grid, grid_jpg)
                grid_written = True
        if not grid_written:
            extract_grid(out_mp4, grid_jpg)
            grid_written = True

    return {
        "bytes": out_mp4.stat().st_size,
        "grid": grid_written,
        "out_name": out_mp4.name,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render_story.py",
        description="Run a portable Castiario Story builder in a clean workdir.",
    )
    parser.add_argument("--story-dir", type=Path, required=True,
                        help="story directory (contains build_story.py)")
    parser.add_argument("--out", type=Path, required=True,
                        help="final Story MP4 path")
    parser.add_argument("--grid", type=Path, default=None,
                        help="optional contact sheet JPEG path")
    parser.add_argument("--source-video", type=Path, default=None,
                        help="override the source clip passed to the script")
    parser.add_argument("--ci-quiet", action="store_true",
                        help="print sanitized, path-free progress lines")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    story_dir = resolve_story_dir(args.story_dir)
    text = read_story_script(story_dir)
    out_mp4 = Path(args.out).expanduser().resolve()
    grid_jpg = (
        Path(args.grid).expanduser().resolve() if args.grid is not None
        else out_mp4.with_name(GRID_NAME)
    )
    source_video = detect_source_video(story_dir, text, args.source_video)
    assets_root = detect_assets_root(story_dir, text)
    sfx_kit = detect_sfx_kit(story_dir, text)
    roots = [story_dir, out_mp4.parent, grid_jpg.parent]

    if not args.ci_quiet:
        print(f"source  {'bundled' if source_video else 'not referenced'}")
        print(f"assets  {'bundled' if assets_root else 'not referenced'}")
        print(f"sfx     {'bundled' if sfx_kit else 'not referenced'}")

    try:
        info = run_story(
            story_dir, out_mp4, grid_jpg, source_video, assets_root, sfx_kit,
            text,
        )
    except StoryError as error:
        raise StoryError(scrub(error, roots)) from None

    if args.ci_quiet:
        print(
            f"STORY OK bytes={info['bytes']} grid={info['grid']}"
        )
    else:
        print(
            f"STORY   {info['out_name']}  {info['bytes']:,} bytes  "
            f"grid={'yes' if info['grid'] else 'no'}"
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except StoryError as err:
        quiet = "--ci-quiet" in (sys.argv[1:] or [])
        message = str(err)
        if quiet:
            argv = sys.argv[1:]
            roots: list[Path] = []
            for flag in ("--story-dir", "--out", "--grid"):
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
