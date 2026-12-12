#!/usr/bin/env python3
"""Render or validate a single scene of a course module.

The module layout this script understands::

    <module-dir>/
      _produccion/
        scene-frames.json        scene timeline: start/end/duration/frame_count
        proyecto-hyperframes/    composition sources (index.html, assets, ...)
        renders/                 scene segments: <scene>.video.mp4
      <module-dir>.mp4           assembled master (produced by assemble_master.py)

A single scene is rendered by writing a temporary standalone ``index.html`` that
hosts exactly one composition (restoring any pre-existing file in a ``finally``
block), rendering pure 30 fps H.264 video, and validating resolution, codec,
pixel format, and exact frame count with ``ffprobe``.

``--preview-mux`` additionally muxes a preview MP4 with sliced VO, ducked BGM and
pre-mixed SFX cues. ``--extract-keyframes`` writes JPEG stills at 15 %, 50 % and
85 % of the scene so reviewers can inspect a render without downloading it.

``--list-scenes`` prints a JSON array of scene IDs, which is what the GitHub
Actions ``plan`` job feeds into its matrix.

``--ci-quiet`` keeps logs sanitized: only opaque scene IDs and numeric media
statistics are printed, never titles, paths, or script text.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HYPERFRAMES_PKG = "hyperframes@0.9.42"
EXPECTED_WIDTH = 1920
EXPECTED_HEIGHT = 1080
EXPECTED_FPS = 30.0
FPS_TOLERANCE = 0.05
BGM_DUCK_DB = -16.0
BGM_FADE_S = 0.8
LIMITER_LINEAR = 0.94  # ~ -0.54 dB ceiling
KEYFRAME_FRACTIONS = (0.15, 0.5, 0.85)
QUALITY_CHOICES = ("draft", "looks", "delivery", "standard", "high")

PIPELINE_DIR = Path(__file__).resolve().parent
PREMIX_SCRIPT = PIPELINE_DIR / "premix_sfx.py"


class RenderError(RuntimeError):
    """Raised when a scene render, probe, or mux fails validation."""


# --------------------------------------------------------------------------- #
# process helpers
# --------------------------------------------------------------------------- #
def run_cmd(cmd: list[str], cwd: Path | None = None,
            what: str = "command") -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
        raise RenderError(f"{what} failed (exit {proc.returncode}): {' | '.join(tail)}")
    return proc


def scrub(text: object, roots: list[Path]) -> str:
    """Remove absolute workspace paths from a message."""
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


def probe_video(path: Path) -> dict:
    proc = run_cmd(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_streams", "-show_format", str(path),
        ],
        what=f"ffprobe {Path(path).name}",
    )
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not video_streams:
        raise RenderError(f"{Path(path).name}: no video stream found")
    vs = video_streams[0]
    nb_frames_raw = vs.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        nb_frames = int(nb_frames_raw)
    else:
        pkt_proc = run_cmd(
            [
                "ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path),
            ],
            what=f"ffprobe frame count {Path(path).name}",
        )
        nb_frames = int((pkt_proc.stdout or "0").strip().splitlines()[0])

    fps = parse_fraction(vs.get("avg_frame_rate")) or parse_fraction(vs.get("r_frame_rate"))
    duration = float(vs.get("duration") or data.get("format", {}).get("duration") or 0.0)
    return {
        "width": int(vs.get("width", 0)),
        "height": int(vs.get("height", 0)),
        "codec_name": vs.get("codec_name", ""),
        "pix_fmt": vs.get("pix_fmt", ""),
        "fps": fps,
        "nb_frames": nb_frames,
        "duration": duration,
        "has_audio": len(audio_streams) > 0,
    }


# --------------------------------------------------------------------------- #
# module layout
# --------------------------------------------------------------------------- #
def resolve_production_dir(module_dir: Path) -> Path:
    """Return the ``_produccion`` directory for ``module_dir``."""
    module_dir = Path(module_dir).expanduser().resolve()
    if not module_dir.is_dir():
        raise RenderError(f"module directory not found: {module_dir.name}")
    for candidate in (module_dir / "_produccion", module_dir):
        if (candidate / "scene-frames.json").is_file():
            return candidate
    raise RenderError(f"scene-frames.json not found under {module_dir.name}")


def resolve_hyperframes_dir(prod_dir: Path) -> Path:
    """Return the hyperframes project directory for a production directory."""
    for candidate in (prod_dir / "proyecto-hyperframes",
                      prod_dir.parent / "proyecto-hyperframes"):
        if candidate.is_dir():
            return candidate
    raise RenderError("proyecto-hyperframes directory not found")


def load_manifest(manifest_path: Path) -> dict:
    if not manifest_path.is_file():
        raise RenderError(f"scene-frames.json not found: {manifest_path.name}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RenderError(f"scene-frames.json is not valid JSON: {exc}") from None
    scenes = data.get("scenes") or []
    if not scenes:
        raise RenderError("scene-frames.json: 'scenes' array is empty")
    for scene in scenes:
        if not scene.get("scene"):
            raise RenderError("scene-frames.json: every scene needs an 'scene' id")
        scene["frame_count"] = int(scene["frame_count"])
        scene["start_s"] = float(scene["start_s"])
        scene["end_s"] = float(scene["end_s"])
        scene["duration_s"] = float(scene.get("duration_s", scene["end_s"] - scene["start_s"]))
    data["scenes"] = scenes
    return data


def manifest_total(manifest: dict) -> float:
    scenes = manifest["scenes"]
    return max(
        float(manifest.get("total_duration_s", 0.0)),
        max(scene["end_s"] for scene in scenes),
    )


def select_scene(manifest: dict, scene_id: str) -> dict:
    for scene in manifest["scenes"]:
        if scene.get("scene") == scene_id:
            return scene
    available = ", ".join(scene.get("scene", "?") for scene in manifest["scenes"])
    raise RenderError(f"scene '{scene_id}' not found. Available: {available}")


def select_scenes(manifest: dict, only: str | None) -> list[str]:
    """Return the requested scene IDs (all of them when ``only`` is empty)."""
    all_ids = [scene["scene"] for scene in manifest["scenes"]]
    if only is None or not str(only).strip():
        return all_ids
    requested = [part.strip() for part in str(only).split(",") if part.strip()]
    unknown = [scene for scene in requested if scene not in all_ids]
    if unknown:
        raise RenderError("unknown scene id(s): " + ", ".join(unknown))
    return requested


def module_branding(manifest: dict, module_dir: Path) -> tuple[str, str]:
    """Return (label, title) used by the persistent brand corners."""
    title = str(
        manifest.get("module_title")
        or manifest.get("title")
        or module_dir.name
    ).strip()
    label = str(manifest.get("module_label") or "").strip()
    if not label and manifest.get("module_index") is not None:
        label = f"{int(manifest['module_index']):02d}"
    return label, title


# --------------------------------------------------------------------------- #
# standalone index generation
# --------------------------------------------------------------------------- #
def build_single_scene_index(scene: dict, all_scenes: list[dict], total_s: float,
                             brand_label: str = "", brand_title: str = "castiario.app") -> str:
    scene_id = scene["scene"]
    start_s = float(scene["start_s"])
    end_s = float(scene["end_s"])
    duration_s = float(scene["duration_s"])
    start_frac = max(0.0, min(1.0, start_s / total_s))
    end_frac = max(start_frac, min(1.0, end_s / total_s))

    ticks_html = "\n".join(
        f'        <div class="chapter-tick" style="left: {(float(s["start_s"]) / total_s) * 100.0:.4f}%"></div>'
        for s in all_scenes
    )

    brand_left = f"{brand_label} · {brand_title}" if brand_label else brand_title
    brand_right = f"Módulo {brand_label} · {brand_title}" if brand_label else brand_title

    if start_s <= 0.001:
        brand_anim = (
            '      tl.fromTo("#brand-tl", { opacity: 0, y: -8 }, { opacity: 1, y: 0, duration: 0.9, ease: "power2.out" }, 0)\n'
            '        .fromTo("#brand-br", { opacity: 0, y: 8 }, { opacity: 1, y: 0, duration: 0.9, ease: "power2.out" }, 0.15)\n'
        )
    else:
        brand_anim = (
            '      gsap.set(["#brand-tl", "#brand-br"], { opacity: 1, y: 0 });\n      tl'
        )

    return f"""<!doctype html>
<html lang="es">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=1920, height=1080" />
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
    <style>
      @font-face {{
        font-family: "Montserrat";
        src: url("assets/fonts/montserrat-400.ttf") format("truetype");
        font-weight: 400;
        font-style: normal;
        font-display: block;
      }}
      @font-face {{
        font-family: "Montserrat";
        src: url("assets/fonts/montserrat-500.ttf") format("truetype");
        font-weight: 500;
        font-style: normal;
        font-display: block;
      }}
      @font-face {{
        font-family: "Montserrat";
        src: url("assets/fonts/montserrat-600.ttf") format("truetype");
        font-weight: 600;
        font-style: normal;
        font-display: block;
      }}
      @font-face {{
        font-family: "Montserrat";
        src: url("assets/fonts/montserrat-700.ttf") format("truetype");
        font-weight: 700;
        font-style: normal;
        font-display: block;
      }}

      * {{
        margin: 0;
        padding: 0;
        box-sizing: border-box;
      }}

      html,
      body {{
        width: 1920px;
        height: 1080px;
        overflow: hidden;
        background: #0b0f14;
        font-family: "Montserrat", sans-serif;
        color: #f5f3ee;
      }}

      #root {{
        position: relative;
        width: 100%;
        height: 100%;
        overflow: hidden;
        background: #0b0f14;
      }}

      .scene-host {{
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
      }}

      .brand {{
        position: absolute;
        z-index: 40;
        display: flex;
        align-items: center;
        gap: 14px;
        pointer-events: none;
      }}

      .brand-tl {{
        top: 40px;
        left: 52px;
      }}

      .brand-br {{
        bottom: 46px;
        right: 52px;
        flex-direction: row-reverse;
      }}

      .brand-mark {{
        width: 26px;
        height: 32px;
        opacity: 0.9;
      }}

      .brand-mark-bg {{
        background: url("assets/logos/logo-mark.svg") center / contain no-repeat;
      }}

      .brand-name {{
        font-family: "Montserrat", sans-serif;
        font-size: 19px;
        font-weight: 600;
        letter-spacing: 0.07em;
        line-height: 1.1;
        color: #f5f3ee;
      }}

      .brand-sub {{
        margin-top: 5px;
        font-family: "Montserrat", sans-serif;
        font-size: 12px;
        font-weight: 500;
        letter-spacing: 0.24em;
        text-transform: uppercase;
        line-height: 1.1;
        color: #9aa4b2;
      }}

      .brand-rule {{
        width: 1px;
        height: 30px;
        background: #2a3038;
      }}

      .progress-rail {{
        position: absolute;
        z-index: 45;
        left: 0;
        right: 0;
        bottom: 0;
        height: 14px;
        pointer-events: none;
      }}

      .progress-track {{
        position: absolute;
        left: 0;
        right: 0;
        bottom: 0;
        height: 3px;
        background: rgba(42, 48, 56, 0.9);
      }}

      .progress-fill {{
        width: 100%;
        height: 100%;
        background: #e4b23c;
        transform-origin: left center;
      }}

      .chapter-tick {{
        position: absolute;
        bottom: 3px;
        width: 1px;
        height: 9px;
        background: rgba(228, 178, 60, 0.55);
      }}

      .tick {{
        position: absolute;
        z-index: 39;
        width: 22px;
        height: 22px;
        border-color: rgba(154, 164, 178, 0.28);
        border-style: solid;
        border-width: 0;
      }}

      .tick-tl {{
        top: 26px;
        left: 26px;
        border-top-width: 1px;
        border-left-width: 1px;
      }}

      .tick-br {{
        bottom: 26px;
        right: 26px;
        border-bottom-width: 1px;
        border-right-width: 1px;
      }}
    </style>
  </head>
  <body>
    <div
      id="root"
      data-composition-id="main"
      data-start="0"
      data-duration="{duration_s:.6f}"
      data-width="1920"
      data-height="1080"
    >
      <div
        id="scene-host"
        class="clip scene-host"
        data-start="0"
        data-duration="{duration_s:.6f}"
        data-track-index="0"
        data-track-kind="graphics"
        data-composition-id="{scene_id}"
        data-composition-src="compositions/{scene_id}.html"
      ></div>

      <div class="tick tick-tl"></div>
      <div class="tick tick-br"></div>

      <div id="brand-tl" class="brand brand-tl">
        <img class="brand-mark" src="assets/logos/logo-mark.svg" alt="Castiario" />
        <div class="brand-rule"></div>
        <div>
          <div class="brand-name">castiario.app</div>
          <div class="brand-sub">{brand_left}</div>
        </div>
      </div>

      <div id="brand-br" class="brand brand-br">
        <div class="brand-mark brand-mark-bg"></div>
        <div class="brand-rule"></div>
        <div style="text-align: right">
          <div class="brand-name">castiario.app</div>
          <div class="brand-sub">{brand_right}</div>
        </div>
      </div>

      <div class="progress-rail">
{ticks_html}
        <div class="progress-track">
          <div id="progress-fill" class="progress-fill"></div>
        </div>
      </div>
    </div>

    <script>
      window.__timelines = window.__timelines || {{}};
      const tl = gsap.timeline({{ paused: true }});

{brand_anim}.fromTo(
          "#progress-fill",
          {{ scaleX: {start_frac:.8f}, transformOrigin: "left center" }},
          {{ scaleX: {end_frac:.8f}, duration: {duration_s:.6f}, ease: "none" }},
          0,
        );

      window.__timelines["main"] = tl;
      tl.seek(0);
    </script>
  </body>
</html>
"""


# --------------------------------------------------------------------------- #
# normalisation and extra artefacts
# --------------------------------------------------------------------------- #
def normalize_video_only(raw_mp4: Path, out_video: Path, expected_frames: int) -> dict:
    info = probe_video(raw_mp4)
    if info["width"] != EXPECTED_WIDTH or info["height"] != EXPECTED_HEIGHT:
        raise RenderError(
            f"{raw_mp4.name}: expected {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}, "
            f"got {info['width']}x{info['height']}"
        )
    if info["codec_name"] != "h264" or info["pix_fmt"] != "yuv420p":
        raise RenderError(
            f"{raw_mp4.name}: expected h264/yuv420p, got {info['codec_name']}/{info['pix_fmt']}"
        )
    if abs(info["fps"] - EXPECTED_FPS) > FPS_TOLERANCE:
        raise RenderError(
            f"{raw_mp4.name}: expected {EXPECTED_FPS} fps, got {info['fps']:.3f}"
        )

    out_video.parent.mkdir(parents=True, exist_ok=True)
    diff = expected_frames - info["nb_frames"]
    if diff == 0:
        if info["has_audio"]:
            run_cmd(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                 "-i", str(raw_mp4), "-c:v", "copy", "-an", str(out_video)],
                what="strip audio from scene video",
            )
        else:
            shutil.copy2(raw_mp4, out_video)
    elif abs(diff) <= 2:
        vf = []
        if diff > 0:
            pad_s = (diff + 0.5) / EXPECTED_FPS
            vf.append(f"tpad=stop_mode=clone:stop_duration={pad_s:.4f}")
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(raw_mp4),
        ]
        if vf:
            cmd += ["-vf", ",".join(vf)]
        cmd += [
            "-frames:v", str(expected_frames),
            "-c:v", "libx264", "-crf", "14", "-preset", "medium",
            "-pix_fmt", "yuv420p", "-r", "30", "-an",
            str(out_video),
        ]
        run_cmd(cmd, what="adjust exact frame count")
    else:
        raise RenderError(
            f"{raw_mp4.name}: frame count mismatch "
            f"({info['nb_frames']} vs expected {expected_frames})"
        )

    final_info = probe_video(out_video)
    if final_info["nb_frames"] != expected_frames or final_info["has_audio"]:
        raise RenderError(f"{out_video.name}: post-normalization check failed")
    return final_info


def extract_keyframes(video: Path, out_dir: Path, scene_id: str,
                      fractions: tuple[float, ...] = KEYFRAME_FRACTIONS) -> list[Path]:
    """Extract one JPEG still per fraction of the video duration."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = probe_video(video)
    duration = max(0.0, float(info["duration"]))
    written: list[Path] = []
    for index, fraction in enumerate(fractions, start=1):
        moment = min(max(duration * fraction, 0.0), max(duration - 0.05, 0.0))
        target = out_dir / f"{scene_id}-kf{index:02d}.jpg"
        run_cmd(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{moment:.3f}", "-i", str(video),
                "-frames:v", "1", "-q:v", "2", str(target),
            ],
            what=f"extract keyframe {index}",
        )
        written.append(target)
    return written


# --------------------------------------------------------------------------- #
# preview mux
# --------------------------------------------------------------------------- #
def resolve_premix_script() -> Path:
    override = os.environ.get("CASTIARIO_PREMIX_SCRIPT")
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file():
            return candidate
    if PREMIX_SCRIPT.is_file():
        return PREMIX_SCRIPT
    raise RenderError(f"premix_sfx.py not found next to render_scene.py ({PREMIX_SCRIPT.name})")


def mux_preview(prod_dir: Path, hf_dir: Path, scene: dict, total_s: float,
                video_mp4: Path, out_preview: Path,
                sfx_cues: Path | None) -> None:
    vo_path = hf_dir / "assets" / "audio" / "voiceover.mp3"
    bgm_path = hf_dir / "assets" / "bgm" / "bgm.mp3"
    if not vo_path.is_file():
        raise RenderError("voiceover.mp3 not found in the composition assets")
    if not bgm_path.is_file():
        raise RenderError("bgm.mp3 not found in the composition assets")

    start_s = float(scene["start_s"])
    duration_s = float(scene["duration_s"])
    fade_out_start = max(0.0, duration_s - BGM_FADE_S)

    with tempfile.TemporaryDirectory(prefix="castiario-preview-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video_mp4),
            "-ss", f"{start_s:.6f}", "-t", f"{duration_s:.6f}", "-i", str(vo_path),
            "-ss", f"{start_s:.6f}", "-t", f"{duration_s:.6f}", "-i", str(bgm_path),
        ]

        audio_chains = [
            "[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[vo]",
            (
                f"[2:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"volume={BGM_DUCK_DB:.2f}dB,"
                f"afade=t=in:st=0:d={BGM_FADE_S:.3f},"
                f"afade=t=out:st={fade_out_start:.6f}:d={BGM_FADE_S:.3f}[bgm]"
            ),
        ]
        mix_inputs = "[vo][bgm]"
        input_count = 2

        if sfx_cues is not None:
            cues_path = Path(sfx_cues).expanduser().resolve()
            if not cues_path.is_file():
                raise RenderError("--sfx-cues file not found")
            cues_data = json.loads(cues_path.read_text(encoding="utf-8"))
            cues_total = float(cues_data.get("total_duration_s") or 0.0)
            premix_script = resolve_premix_script()
            sfx_bed_tmp = tmp_dir / "sfx-bed-tmp.mp3"

            if cues_total > 0 and abs(cues_total - duration_s) <= 1.0:
                bed_total = duration_s
                sfx_ss = 0.0
            else:
                bed_total = total_s
                sfx_ss = start_s

            run_cmd(
                [
                    sys.executable, str(premix_script),
                    "--cues", str(cues_path),
                    "--total", f"{bed_total:.6f}",
                    "--out", str(sfx_bed_tmp),
                ],
                cwd=prod_dir.parent,
                what="premix_sfx.py",
            )
            cmd += ["-ss", f"{sfx_ss:.6f}", "-t", f"{duration_s:.6f}", "-i", str(sfx_bed_tmp)]
            audio_chains.append(
                "[3:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[sfx]"
            )
            mix_inputs += "[sfx]"
            input_count = 3

        filter_graph = (
            ";".join(audio_chains)
            + f";{mix_inputs}amix=inputs={input_count}:duration=longest:normalize=0,"
            + f"alimiter=limit={LIMITER_LINEAR}:level=false,"
            + f"atrim=0:{duration_s:.6f}[aout]"
        )
        cmd += [
            "-filter_complex", filter_graph,
            "-map", "0:v:0",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            "-t", f"{duration_s:.6f}",
            str(out_preview),
        ]
        run_cmd(cmd, what="mux preview MP4")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="render_scene.py",
        description="Render or check one scene from _produccion/scene-frames.json.",
    )
    parser.add_argument("--module-dir", type=Path, required=True,
                        help="course module directory that contains _produccion/")
    parser.add_argument("--scene", default=None,
                        help="scene ID (for example scene-01-intro)")
    parser.add_argument("--list-scenes", action="store_true",
                        help="print a JSON array of selected scene IDs and exit")
    parser.add_argument("--scenes", default="",
                        help="with --list-scenes: comma separated subset (empty = all)")
    parser.add_argument("--quality", default="delivery", choices=QUALITY_CHOICES,
                        help="HyperFrames render quality profile (default: delivery)")
    parser.add_argument("--check-only", action="store_true",
                        help="generate the temporary index.html and run the HyperFrames check only")
    parser.add_argument("--preview-mux", action="store_true",
                        help="also mux PILOTO-<scene>.mp4 with sliced VO, ducked BGM and SFX")
    parser.add_argument("--sfx-cues", type=Path, default=None,
                        help="SFX cue manifest used by --preview-mux")
    parser.add_argument("--extract-keyframes", type=Path, default=None,
                        help="directory that receives three JPEG stills per scene")
    parser.add_argument("--ci-quiet", action="store_true",
                        help="print sanitized, path-free progress lines")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    module_dir = Path(args.module_dir).expanduser().resolve()
    prod_dir = resolve_production_dir(module_dir)
    manifest_path = prod_dir / "scene-frames.json"
    manifest = load_manifest(manifest_path)
    roots = [module_dir, prod_dir]

    if args.list_scenes:
        print(json.dumps(select_scenes(manifest, args.scenes)))
        return 0

    if not args.scene:
        raise RenderError("--scene is required unless --list-scenes is used")

    scene = select_scene(manifest, args.scene)
    hf_dir = resolve_hyperframes_dir(prod_dir)
    renders_dir = prod_dir / "renders"
    total_s = manifest_total(manifest)
    brand_label, brand_title = module_branding(manifest, module_dir)

    comp_file = hf_dir / "compositions" / f"{args.scene}.html"
    if not comp_file.is_file():
        raise RenderError(f"scene composition not found: {args.scene}.html")

    index_path = hf_dir / "index.html"
    prior_index: bytes | None = index_path.read_bytes() if index_path.exists() else None

    try:
        index_html = build_single_scene_index(scene, manifest["scenes"], total_s,
                                              brand_label, brand_title)
        index_path.write_text(index_html, encoding="utf-8")

        if args.check_only:
            proc = subprocess.run(
                ["npx", "--yes", HYPERFRAMES_PKG, "check", "--json"],
                cwd=str(hf_dir),
                capture_output=True,
                text=True,
            )
            if proc.stdout:
                print(proc.stdout.strip() if not args.ci_quiet
                      else scrub(proc.stdout.strip(), roots))
            if proc.stderr:
                print(scrub(proc.stderr.strip(), roots), file=sys.stderr)
            return proc.returncode

        renders_dir.mkdir(parents=True, exist_ok=True)
        raw_mp4 = renders_dir / f".raw-{args.scene}.mp4"
        if raw_mp4.exists():
            raw_mp4.unlink()

        run_cmd(
            [
                "npx", "--yes", HYPERFRAMES_PKG, "render",
                "--fps", "30",
                "--quality", args.quality,
                "--output", str(raw_mp4),
            ],
            cwd=hf_dir,
            what=f"hyperframes render {args.scene}",
        )

        video_out = renders_dir / f"{args.scene}.video.mp4"
        expected_frames = int(scene["frame_count"])
        try:
            info = normalize_video_only(raw_mp4, video_out, expected_frames)
        finally:
            if raw_mp4.exists():
                raw_mp4.unlink()

        if args.ci_quiet:
            print(
                f"SCENE {args.scene} OK {info['width']}x{info['height']} "
                f"{info['fps']:.2f}fps frames={info['nb_frames']} "
                f"duration={info['duration']:.3f}s audio=none"
            )
        else:
            print(
                f"VIDEO   {video_out}  {info['width']}x{info['height']} @ {info['fps']:.2f} fps  "
                f"{info['nb_frames']} frames ({info['duration']:.3f}s)  audio=none"
            )

        if args.extract_keyframes is not None:
            stills = extract_keyframes(video_out, Path(args.extract_keyframes), args.scene)
            if args.ci_quiet:
                print(f"KEYFRAMES {args.scene} count={len(stills)}")
            else:
                print(f"STILLS  {Path(args.extract_keyframes)}  {len(stills)} JPEG frames")

        if args.preview_mux:
            preview_out = renders_dir / f"PILOTO-{args.scene}.mp4"
            mux_preview(prod_dir, hf_dir, scene, total_s, video_out, preview_out,
                        args.sfx_cues)
            pinfo = probe_video(preview_out)
            if args.ci_quiet:
                print(
                    f"PREVIEW {args.scene} OK {pinfo['width']}x{pinfo['height']} "
                    f"frames={pinfo['nb_frames']} audio={pinfo['has_audio']}"
                )
            else:
                print(
                    f"PREVIEW {preview_out}  {pinfo['width']}x{pinfo['height']} @ "
                    f"{pinfo['fps']:.2f} fps  {pinfo['nb_frames']} frames  "
                    f"audio={pinfo['has_audio']}"
                )
    finally:
        if prior_index is not None:
            index_path.write_bytes(prior_index)
        elif index_path.exists():
            index_path.unlink()

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RenderError as err:
        quiet = "--ci-quiet" in (sys.argv[1:] or [])
        message = str(err)
        if quiet:
            module_arg = None
            argv = sys.argv[1:]
            if "--module-dir" in argv:
                index = argv.index("--module-dir")
                if index + 1 < len(argv):
                    module_arg = Path(argv[index + 1])
            roots = [module_arg] if module_arg else []
            message = scrub(message, roots)
        print(f"ERROR  {message}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        sys.exit(130)
