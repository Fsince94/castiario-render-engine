#!/usr/bin/env python3
"""Pre-mix every SFX cue of a module into a single stereo bed.

Browsers break down with "Target closed" once a composition carries dozens of
concurrent ``<audio>`` tracks. The engine therefore keeps exactly three audio
elements per composition::

    #vo       assets/audio/voiceover.mp3
    #bgm      assets/bgm/bgm.mp3
    #sfx-bed  assets/audio/sfx-bed.mp3      <-- produced by this script

Cue manifest (``_produccion/sfx-cues.json``)::

    {
      "total_duration_s": 622.998042,
      "cues": [
        {"id": "sfx-01", "file": "assets/sfx/whoosh.mp3",
         "start_s": 12.4, "duration_s": 0.8, "gain_db": -6}
      ]
    }

``duration_s`` and ``gain_db`` are optional: omit the duration to use the whole
file, omit the gain to use ``--gain-db`` (default 0). ``total_duration_s`` may be
omitted when ``--timeline`` or ``--total`` is supplied; otherwise the bed ends
``--tail-pad`` seconds after the last cue.

Each cue is trimmed, resampled to 48 kHz stereo, gain staged, delayed to its
exact start sample, padded to the full duration, mixed with ``normalize=0`` and
limited below full scale, so the bed never clips and never rebalances the cues.

The module exposes :func:`build_bed` for in-process use and keeps the CLI for
operators.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SR = 48000
CHANNELS = 2
LIMITER = 0.95
DEFAULT_BITRATE = "192k"
DEFAULT_TAIL_PAD = 2.0
MAX_AUDIO_TAGS = 3
ALLOWED_AUDIO_IDS = ("vo", "bgm", "sfx-bed")
DEFAULT_CUES = Path("_produccion") / "sfx-cues.json"
DEFAULT_OUT = Path("assets") / "audio" / "sfx-bed.mp3"


class PremixError(RuntimeError):
    """A failure the operator must fix."""


def run(cmd: list[str], what: str) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        tail = " | ".join(detail[-6:]) if detail else "no stderr"
        raise PremixError(f"{what} failed: {tail[:800]}")


def probe_duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    values = (proc.stdout or "").strip().splitlines()
    if proc.returncode == 0 and values:
        try:
            return float(values[0])
        except ValueError:
            pass
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float((proc.stdout or "").strip())
    except ValueError as exc:
        raise PremixError(f"ffprobe cannot read a duration from {path}") from exc


def resolve_media(entry: str, cues_dir: Path) -> Path:
    candidate = Path(entry).expanduser()
    if candidate.is_absolute():
        if candidate.is_file():
            return candidate
        raise PremixError(f"audio file not found: {candidate}")
    for base in (Path.cwd(), cues_dir, cues_dir.parent):
        probe = base / candidate
        if probe.is_file():
            return probe
    raise PremixError(
        f"audio file not found: {entry} "
        f"(looked in {Path.cwd()}, {cues_dir}, {cues_dir.parent})"
    )


def load_cues(path: Path) -> dict:
    if not path.is_file():
        raise PremixError(f"cue manifest not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PremixError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PremixError(f"{path}: root must be an object")
    cues = data.get("cues")
    if not isinstance(cues, list) or not cues:
        raise PremixError(f"{path}: 'cues' must be a non-empty array")

    seen: set[str] = set()
    normalised = []
    for index, cue in enumerate(cues, start=1):
        if not isinstance(cue, dict):
            raise PremixError(f"{path}: cue #{index} must be an object")
        cue_id = str(cue.get("id") or f"sfx-{index:03d}")
        if cue_id in seen:
            raise PremixError(f"{path}: duplicate cue id {cue_id}")
        seen.add(cue_id)

        entry = cue.get("file")
        if not isinstance(entry, str) or not entry.strip():
            raise PremixError(f"{path}: {cue_id} has no 'file'")
        start = cue.get("start_s")
        if not isinstance(start, (int, float)) or start < 0:
            raise PremixError(f"{path}: {cue_id} has invalid start_s {start!r}")

        duration = cue.get("duration_s")
        if duration is not None and (
            not isinstance(duration, (int, float)) or duration <= 0
        ):
            raise PremixError(f"{path}: {cue_id} has invalid duration_s {duration!r}")

        gain = cue.get("gain_db", None)
        if gain is not None and not isinstance(gain, (int, float)):
            raise PremixError(f"{path}: {cue_id} has invalid gain_db {gain!r}")

        normalised.append(
            {
                "id": cue_id,
                "file": entry.strip(),
                "start_s": float(start),
                "duration_s": float(duration) if duration is not None else None,
                "gain_db": float(gain) if gain is not None else None,
            }
        )
    data["cues"] = normalised
    return data


def resolve_total(args, manifest: dict) -> float:
    if args.total is not None:
        if args.total <= 0:
            raise PremixError("--total must be positive")
        return float(args.total)

    if getattr(args, "timeline", None) is not None:
        timeline = Path(args.timeline).expanduser()
        if not timeline.is_file():
            raise PremixError(f"--timeline not found: {timeline}")
        try:
            payload = json.loads(timeline.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PremixError(f"{timeline}: invalid JSON: {exc}") from exc
        total = payload.get("total_duration_s")
        if not isinstance(total, (int, float)) or total <= 0:
            raise PremixError(f"{timeline}: no usable total_duration_s")
        return float(total)

    total = manifest.get("total_duration_s")
    if isinstance(total, (int, float)) and total > 0:
        return float(total)

    last_end = max(
        cue["start_s"] + (cue["duration_s"] or 0.0) for cue in manifest["cues"]
    )
    fallback = round(last_end + DEFAULT_TAIL_PAD, 3)
    print(
        f"WARN  no total_duration_s: using {fallback:.3f}s "
        f"(last cue + {DEFAULT_TAIL_PAD:g}s). Pass --timeline or --total to be exact.",
        file=sys.stderr,
    )
    return fallback


def check_index(path: Path) -> list[str]:
    """Enforce the <= 3 ``<audio>`` tags rule on a composition index.html."""
    if not path.is_file():
        raise PremixError(f"index.html not found: {path}")
    html = path.read_text(encoding="utf-8")
    tags = html.count("<audio")
    problems: list[str] = []
    if tags > MAX_AUDIO_TAGS:
        problems.append(
            f"{path.name}: {tags} <audio> tags (max {MAX_AUDIO_TAGS}); "
            "pre-mix the extra cues into sfx-bed.mp3"
        )
    for audio_id in ALLOWED_AUDIO_IDS:
        if f'id="{audio_id}"' not in html and f"id='{audio_id}'" not in html:
            problems.append(f'{path.name}: missing <audio id="{audio_id}">')
    for match in re.finditer(r"""id\s*=\s*["']([^"']*)["']""", html):
        audio_id = match.group(1)
        if audio_id.startswith("sfx-") and audio_id != "sfx-bed":
            problems.append(
                f'{path.name}: per-cue <audio id="{audio_id}"> tag found; '
                "only #sfx-bed may exist"
            )
            break
    return problems


def filter_script_flag() -> str:
    """Return the ffmpeg flag that loads a filter graph from a file.

    ffmpeg >= 7.1 replaced ``-filter_complex_script`` with the ``-/filter_complex``
    form; older builds only know the legacy one. Probe once at runtime instead of
    guessing from a version string.
    """
    cached = globals().get("_FILTER_SCRIPT_FLAG")
    if cached:
        return cached
    probe_dir = work_dir()
    try:
        graph = probe_dir / "probe-filter.txt"
        graph.write_text("[0:a]anull[out]\n", encoding="utf-8")
        for flag in ("-/filter_complex", "-filter_complex_script"):
            proc = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "0.05",
                 flag, str(graph), "-map", "[out]", "-f", "null", "-"],
                capture_output=True, text=True,
            )
            if proc.returncode == 0:
                globals()["_FILTER_SCRIPT_FLAG"] = flag
                return flag
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)
    raise PremixError(
        "this ffmpeg accepts neither '/filter_complex' nor 'filter_complex_script'"
    )


def build_command(cues: list[dict], resolved: list[Path], total: float,
                  out: Path, gain_db: float, bitrate: str,
                  filter_path: Path) -> list[str]:
    chains: list[str] = []
    for index, (cue, media) in enumerate(zip(cues, resolved)):
        dur = cue["duration_s"]
        if dur is None:
            dur = probe_duration(media)
            if dur <= 0:
                raise PremixError(f"{cue['id']}: source has {dur}s of audio")
        if cue["start_s"] + dur > total + 0.001:
            print(
                f"WARN  {cue['id']} ends at {cue['start_s'] + dur:.3f}s, after the "
                f"{total:.3f}s bed; it will be cut",
                file=sys.stderr,
            )
        gain = cue["gain_db"] if cue["gain_db"] is not None else gain_db
        chain = (
            f"[{index}:a]atrim=0:{dur:.6f},asetpts=N/SR/TB,"
            f"aresample={SR},"
            f"aformat=sample_fmts=fltp:channel_layouts=stereo"
        )
        if abs(gain) > 1e-9:
            chain += f",volume={gain:.3f}dB"
        delay_ms = int(round(cue["start_s"] * 1000))
        chain += (
            f",adelay={delay_ms}|{delay_ms},"
            f"apad=whole_dur={total:.6f},atrim=0:{total:.6f}[a{index}]"
        )
        chains.append(chain)

    mix_inputs = "".join(f"[a{i}]" for i in range(len(cues)))
    graph = (
        ";".join(chains)
        + f";{mix_inputs}amix=inputs={len(cues)}:duration=longest:normalize=0,"
        + f"alimiter=limit={LIMITER}:level=false,"
        + f"atrim=0:{total:.6f}[out]"
    )
    filter_path.write_text(graph, encoding="utf-8")

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for media in resolved:
        cmd += ["-i", str(media)]
    cmd += [
        filter_script_flag(), str(filter_path),
        "-map", "[out]",
        "-c:a", "libmp3lame", "-b:a", bitrate,
        "-ar", str(SR), "-ac", str(CHANNELS),
        str(out),
    ]
    return cmd


def work_dir() -> Path:
    """Create a throwaway working directory that lives on the fast tmp mount."""
    base = Path(tempfile.gettempdir())
    return Path(tempfile.mkdtemp(prefix="castiario-sfx-", dir=base))


def build_bed(cues_path: Path, out: Path, *,
              total: float | None = None,
              timeline: Path | None = None,
              gain_db: float = 0.0,
              bitrate: str = DEFAULT_BITRATE,
              verbose: bool = True) -> dict:
    """Mix ``cues_path`` into ``out`` and return a small summary dict."""
    cues_path = Path(cues_path).expanduser()
    manifest = load_cues(cues_path)
    args = argparse.Namespace(total=total, timeline=timeline)
    bed_total = resolve_total(args, manifest)
    cues = manifest["cues"]
    resolved = [resolve_media(cue["file"], cues_path.parent) for cue in cues]

    out = Path(out).expanduser()
    if not out.is_absolute():
        out = Path.cwd() / out

    tmp = work_dir()
    try:
        filter_path = tmp / "sfx-filter.txt"
        cmd = build_command(cues, resolved, bed_total, out, gain_db, bitrate, filter_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        run(cmd, "mixing sfx-bed.mp3")
        duration = probe_duration(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    summary = {
        "cues": len(cues),
        "requested_duration_s": round(bed_total, 6),
        "duration_s": round(duration, 6),
        "bytes": out.stat().st_size,
        "path": str(out),
    }
    if verbose:
        print(f"cues        {summary['cues']}")
        print(f"timeline    {summary['requested_duration_s']:.3f}s")
        print(f"sfx-bed     {out}  {summary['bytes']:,} bytes  {summary['duration_s']:.3f}s")
    if abs(duration - bed_total) > 0.25:
        print(
            f"WARN  encoded bed is {duration:.3f}s vs the requested {bed_total:.3f}s; "
            "confirm the timeline total_duration_s",
            file=sys.stderr,
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="premix_sfx.py",
        description=(
            "Mix every SFX cue into assets/audio/sfx-bed.mp3 so index.html keeps "
            "exactly three <audio> tags (#vo, #bgm, #sfx-bed)."
        ),
    )
    parser.add_argument("--cues", type=Path, default=None,
                        help=f"cue manifest JSON (default: ./{DEFAULT_CUES})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"output MP3 (default: {DEFAULT_OUT}, run from proyecto-hyperframes)")
    parser.add_argument("--total", type=float, default=None,
                        help="exact bed duration in seconds")
    parser.add_argument("--timeline", type=Path, default=None,
                        help="read total_duration_s from _produccion/timeline.json")
    parser.add_argument("--gain-db", type=float, default=0.0,
                        help="default per-cue gain when the cue omits gain_db (default 0)")
    parser.add_argument("--bitrate", default=DEFAULT_BITRATE,
                        help=f"MP3 bitrate (default {DEFAULT_BITRATE})")
    parser.add_argument("--check-index", type=Path, default=None,
                        help="also assert index.html has at most 3 <audio> tags")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate and print the ffmpeg command without encoding")
    args = parser.parse_args(argv)

    cues_path = (args.cues or Path.cwd() / DEFAULT_CUES).expanduser()
    manifest = load_cues(cues_path)

    index_problems: list[str] = []
    if args.check_index is not None:
        index_problems = check_index(Path(args.check_index).expanduser())

    total = resolve_total(args, manifest)
    cues = manifest["cues"]
    resolved = [resolve_media(cue["file"], cues_path.parent) for cue in cues]

    out = Path(args.out).expanduser()
    if not out.is_absolute():
        out = Path.cwd() / out

    if args.dry_run:
        tmp = work_dir()
        try:
            filter_path = tmp / "sfx-filter.txt"
            cmd = build_command(cues, resolved, total, out, args.gain_db,
                                args.bitrate, filter_path)
            print(f"cues        {len(cues)}")
            print(f"total       {total:.6f}s")
            print(f"output      {out}")
            print(f"filter      {filter_path}")
            print("command     " + " ".join(cmd))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        for problem in index_problems:
            print(f"FAIL  {problem}")
        if index_problems:
            return 2
        print("\nDRY RUN: nothing was encoded.")
        return 0

    build_bed(cues_path, out, total=total, gain_db=args.gain_db, bitrate=args.bitrate)

    for problem in index_problems:
        print(f"FAIL  {problem}")
    if index_problems:
        return 2
    if args.check_index is not None:
        print(f"index.html  <= {MAX_AUDIO_TAGS} <audio> tags "
              f"({', '.join('#' + i for i in ALLOWED_AUDIO_IDS)})")
    print('\nNext: reference assets/audio/sfx-bed.mp3 as <audio id="sfx-bed"> '
          "with data-duration from timeline.json.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PremixError as error:
        print(f"ERROR  {error}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
