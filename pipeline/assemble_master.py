#!/usr/bin/env python3
"""Assemble every rendered scene plus continuous master audio in one ffmpeg pass.

The script reads ``_produccion/scene-frames.json``, validates each pure video
segment in ``_produccion/renders/<scene>.video.mp4`` (1920x1080, 30 fps, H.264
yuv420p, exact frame count, zero audio streams), concatenates them losslessly
with the ffmpeg concat demuxer and mixes the continuous master audio
(voiceover + ducked BGM + optional SFX bed + limiter) in the same pass.

When ``_produccion/sfx-cues.json`` exists but the SFX bed was never built, the
script runs ``premix_sfx.py`` first, so CI can assemble a master from source
with no manual preparation step.

Output defaults to ``<module-dir>/<module-dir.name>.mp4``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

EXPECTED_WIDTH = 1920
EXPECTED_HEIGHT = 1080
EXPECTED_FPS = 30.0
FPS_TOLERANCE = 0.05
BGM_DUCK_DB = -16.0
BGM_FADE_IN_S = 0.8
BGM_FADE_OUT_S = 1.5
LIMITER_LINEAR = 0.94  # ~ -0.54 dB ceiling
PEAK_CEILING_DB = -0.5

PIPELINE_DIR = Path(__file__).resolve().parent
PREMIX_SCRIPT = PIPELINE_DIR / "premix_sfx.py"


class AssembleError(RuntimeError):
    """Raised when any scene segment or audio asset fails validation."""


def run_cmd(cmd: list[str], what: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
        raise AssembleError(f"{what} failed (exit {proc.returncode}): {' | '.join(tail)}")
    return proc


def scrub(text: object, roots: list[Path]) -> str:
    out = str(text)
    for root in roots:
        try:
            out = out.replace(str(Path(root).resolve()), "<path>")
        except OSError:
            continue
    return out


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


def probe_stream(path: Path) -> dict:
    proc = run_cmd(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_streams", "-show_format", str(path),
        ],
        f"ffprobe {Path(path).name}",
    )
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not v_streams:
        raise AssembleError(f"{Path(path).name}: missing video stream")
    vs = v_streams[0]
    nb_frames_raw = vs.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        nb_frames = int(nb_frames_raw)
    else:
        pkt = run_cmd(
            [
                "ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path),
            ],
            f"ffprobe packet count {Path(path).name}",
        )
        nb_frames = int((pkt.stdout or "0").strip().splitlines()[0])

    fps = parse_fraction(vs.get("avg_frame_rate")) or parse_fraction(vs.get("r_frame_rate"))
    duration = float(vs.get("duration") or data.get("format", {}).get("duration") or 0.0)
    audio_info = a_streams[0] if a_streams else None
    return {
        "width": int(vs.get("width", 0)),
        "height": int(vs.get("height", 0)),
        "codec_name": vs.get("codec_name", ""),
        "pix_fmt": vs.get("pix_fmt", ""),
        "fps": fps,
        "nb_frames": nb_frames,
        "duration": duration,
        "audio_streams": len(a_streams),
        "sample_rate": int(audio_info.get("sample_rate", 0)) if audio_info else 0,
        "channels": int(audio_info.get("channels", 0)) if audio_info else 0,
    }


def validate_segments(scenes: list[dict], renders_dir: Path) -> list[Path]:
    paths: list[Path] = []
    errors: list[str] = []

    for scene in scenes:
        scene_id = scene["scene"]
        expected_frames = int(scene["frame_count"])
        seg = renders_dir / f"{scene_id}.video.mp4"
        if not seg.is_file():
            errors.append(f"missing segment {seg.name}")
            continue
        info = probe_stream(seg)
        if info["width"] != EXPECTED_WIDTH or info["height"] != EXPECTED_HEIGHT:
            errors.append(f"{seg.name}: resolution {info['width']}x{info['height']} != 1920x1080")
        if info["codec_name"] != "h264" or info["pix_fmt"] != "yuv420p":
            errors.append(
                f"{seg.name}: codec/pix_fmt {info['codec_name']}/{info['pix_fmt']} != h264/yuv420p"
            )
        if abs(info["fps"] - EXPECTED_FPS) > FPS_TOLERANCE:
            errors.append(f"{seg.name}: fps {info['fps']:.3f} != 30.0")
        if info["nb_frames"] != expected_frames:
            errors.append(f"{seg.name}: frames {info['nb_frames']} != expected {expected_frames}")
        if info["audio_streams"] != 0:
            errors.append(
                f"{seg.name}: expected pure video, found {info['audio_streams']} audio stream(s)"
            )
        paths.append(seg)

    if errors:
        raise AssembleError("Segment validation failed:\n  - " + "\n  - ".join(errors))
    return paths


def measure_peak_db(mp4_path: Path) -> float | None:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(mp4_path), "-vn",
         "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    match = re.search(r"max_volume:\s*([-\d.]+)\s*dB", proc.stderr or "")
    return float(match.group(1)) if match else None


def ready_premix_script() -> Path:
    if PREMIX_SCRIPT.is_file():
        return PREMIX_SCRIPT
    raise AssembleError("premix_sfx.py not found next to assemble_master.py")


def ensure_sfx_bed(prod_dir: Path, hf_dir: Path, total_s: float) -> Path | None:
    """Build the SFX bed when the cue manifest exists but the bed does not."""
    cues_path = prod_dir / "sfx-cues.json"
    bed_path = hf_dir / "assets" / "audio" / "sfx-bed.mp3"
    if not cues_path.is_file():
        return bed_path if bed_path.is_file() else None
    if bed_path.is_file() and bed_path.stat().st_size > 0:
        return bed_path
    script = ready_premix_script()
    run_cmd(
        [
            sys.executable, str(script),
            "--cues", str(cues_path),
            "--out", str(bed_path),
            "--total", f"{total_s:.6f}",
        ],
        what="premix_sfx.py",
    )
    if not bed_path.is_file():
        raise AssembleError("premix_sfx.py did not produce sfx-bed.mp3")
    return bed_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="assemble_master.py",
        description="Concatenate scene segments and mix master audio into one MP4.",
    )
    parser.add_argument("--module-dir", type=Path, required=True,
                        help="course module directory that contains _produccion/")
    parser.add_argument("--out", type=Path, default=None,
                        help="output master MP4 (default: <module-dir>/<module-dir.name>.mp4)")
    parser.add_argument("--sfx-bed", type=Path, default=None,
                        help="optional SFX bed (default: proyecto-hyperframes/assets/audio/sfx-bed.mp3)")
    parser.add_argument("--require-sfx", action="store_true",
                        help="fail when no SFX bed can be built instead of mixing VO + BGM only")
    parser.add_argument("--ci-quiet", action="store_true",
                        help="print sanitized, path-free progress lines")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    module_dir = Path(args.module_dir).expanduser().resolve()
    if not module_dir.is_dir():
        raise AssembleError(f"module directory not found: {module_dir.name}")

    candidates = [module_dir / "_produccion", module_dir]
    prod_dir = next((c for c in candidates if (c / "scene-frames.json").is_file()), None)
    if prod_dir is None:
        raise AssembleError("scene-frames.json not found under the module directory")
    hf_dir = next(
        (c for c in (prod_dir / "proyecto-hyperframes", module_dir / "proyecto-hyperframes")
         if c.is_dir()),
        None,
    )
    if hf_dir is None:
        raise AssembleError("proyecto-hyperframes directory not found")

    renders_dir = prod_dir / "renders"
    manifest_path = prod_dir / "scene-frames.json"
    out_mp4 = (args.out or (module_dir / f"{module_dir.name}.mp4")).expanduser().resolve()
    roots = [module_dir, prod_dir]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenes = manifest.get("scenes") or []
    if not scenes:
        raise AssembleError("expected at least one scene in scene-frames.json")

    total_frames = sum(int(scene["frame_count"]) for scene in scenes)
    total_s = total_frames / EXPECTED_FPS

    segment_paths = validate_segments(scenes, renders_dir)

    vo_path = hf_dir / "assets" / "audio" / "voiceover.mp3"
    bgm_path = hf_dir / "assets" / "bgm" / "bgm.mp3"
    if not vo_path.is_file():
        raise AssembleError("voiceover.mp3 not found in the composition assets")
    if not bgm_path.is_file():
        raise AssembleError("bgm.mp3 not found in the composition assets")

    prepared_sfx = ensure_sfx_bed(prod_dir, hf_dir, total_s)
    sfx_path = (args.sfx_bed.expanduser().resolve() if args.sfx_bed else prepared_sfx)
    use_sfx = bool(sfx_path and Path(sfx_path).is_file())
    if not use_sfx and args.require_sfx:
        raise AssembleError("sfx-bed.mp3 is missing and no cue manifest is available")
    if not use_sfx and not args.ci_quiet:
        print("WARN  no sfx-bed.mp3 available; assembling VO + ducked BGM only.",
              file=sys.stderr)

    fade_out_start = max(0.0, total_s - BGM_FADE_OUT_S)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="castiario-master-") as tmp_dir_str:
        concat_file = Path(tmp_dir_str) / "concat.txt"
        concat_lines = [
            "file '" + str(seg.resolve()).replace("'", "'\\''") + "'"
            for seg in segment_paths
        ]
        concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-i", str(vo_path),
            "-i", str(bgm_path),
        ]
        chains = [
            "[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[vo]",
            (
                f"[2:a]atrim=0:{total_s:.6f},asetpts=N/SR/TB,"
                f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={BGM_DUCK_DB:.2f}dB,"
                f"afade=t=in:st=0:d={BGM_FADE_IN_S:.3f},"
                f"afade=t=out:st={fade_out_start:.6f}:d={BGM_FADE_OUT_S:.3f}[bgm]"
            ),
        ]
        mix_inputs = "[vo][bgm]"
        input_count = 2

        if use_sfx:
            cmd += ["-i", str(sfx_path)]
            chains.append(
                f"[3:a]atrim=0:{total_s:.6f},asetpts=N/SR/TB,"
                f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[sfx]"
            )
            mix_inputs += "[sfx]"
            input_count = 3

        filter_graph = (
            ";".join(chains)
            + f";{mix_inputs}amix=inputs={input_count}:duration=longest:normalize=0,"
            + f"alimiter=limit={LIMITER_LINEAR}:level=false,"
            + f"atrim=0:{total_s:.6f}[aout]"
        )

        cmd += [
            "-filter_complex", filter_graph,
            "-map", "0:v:0",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            "-t", f"{total_s:.6f}",
            str(out_mp4),
        ]
        run_cmd(cmd, "single-pass master assembly")

    final_info = probe_stream(out_mp4)
    peak_db = measure_peak_db(out_mp4)
    if final_info["nb_frames"] != total_frames:
        raise AssembleError(
            f"assembled frame count {final_info['nb_frames']} != expected {total_frames}"
        )
    if final_info["sample_rate"] != 48000 or final_info["channels"] != 2:
        raise AssembleError(
            f"master audio is {final_info['sample_rate']} Hz / "
            f"{final_info['channels']} channels, expected 48000 Hz stereo"
        )
    if peak_db is not None and peak_db > PEAK_CEILING_DB:
        raise AssembleError(
            f"master audio peak {peak_db:.2f} dB exceeds {PEAK_CEILING_DB} dB ceiling"
        )

    if args.ci_quiet:
        print(
            f"MASTER OK {final_info['width']}x{final_info['height']} "
            f"{final_info['fps']:.2f}fps frames={final_info['nb_frames']} "
            f"duration={final_info['duration']:.3f}s "
            f"audio={final_info['sample_rate']}Hz/{final_info['channels']}ch "
            f"peak={peak_db if peak_db is not None else 'unknown'}dB sfx={use_sfx}"
        )
    else:
        print(
            f"MASTER  {out_mp4.name}  {final_info['width']}x{final_info['height']} @ "
            f"{final_info['fps']:.2f} fps  {final_info['nb_frames']} frames "
            f"({final_info['duration']:.3f}s)  audio={final_info['sample_rate']} Hz "
            f"peak={peak_db if peak_db is not None else '?'} dB  sfx={use_sfx}"
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AssembleError as err:
        quiet = "--ci-quiet" in (sys.argv[1:] or [])
        message = str(err)
        if quiet:
            argv = sys.argv[1:]
            roots: list[Path] = []
            if "--module-dir" in argv:
                index = argv.index("--module-dir")
                if index + 1 < len(argv):
                    roots.append(Path(argv[index + 1]))
            message = scrub(message, roots)
        print(f"ERROR  {message}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
