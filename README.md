# Castiario Render Engine

Engine-only render pipeline for Castiario course masters and social reels. It
runs on stock GitHub-hosted `ubuntu-latest` runners (4 vCPU / 16 GB RAM, free
unlimited minutes for public repositories) and is pure Python 3.11+ standard
library: no `pip install`, no third-party runtime dependencies.

```
pipeline/
  r2_storage.py       streaming SigV4 client for private Cloudflare R2
  dispatch.py         local CLI: pack -> upload -> workflow_dispatch -> pull
  ci_job.py           workflow glue: unpack, plan matrix, move segments
  premix_sfx.py       pre-mix every SFX cue into one stereo bed
  render_scene.py     render or validate a single course scene
  assemble_master.py  validate segments, concat, mix master audio
  qa_media.py         technical quality gate for course and reel masters
  render_reel.py      headless RAEA reel renderer + Instagram normalisation
  telegram_notify.py  stateless Telegram preview delivery
tests/
  test_pipeline.py    offline unittest suite (no network, no fixtures in Git)
```

## Security model: engine-only repository, private payload

This repository is meant to be **public**. Everything that carries intellectual
property stays out of it:

- **Zero IP in Git.** No course scripts, captions, narration, music, scenes,
  compositions, or rendered media are committed. `.gitignore` blocks media and
  bundle formats defensively.
- **Zero GitHub Artifacts.** Artifacts on a public repository are public. No
  workflow uses `actions/upload-artifact`. Every inter-job payload moves through
  a **private Cloudflare R2 bucket**:

```
render-jobs/<job_id>/input.tar.zst|tar.gz     # private source bundle
render-jobs/<job_id>/segments/<scene>.video.mp4
render-jobs/<job_id>/output/master.mp4
render-jobs/<job_id>/output/qa-report.json
render-jobs/<job_id>/output/keyframes/...
```

- **Sanitized logs.** Workflows run every script with `--ci-quiet`, so stdout
  carries only opaque `job_id`s, scene IDs, and numeric statistics
  (frames, fps, duration, dB). Script text, captions, module titles, R2 keys,
  bucket names, presigned URLs, and credentials are never echoed.
- **Least privilege.** Both workflows declare `permissions: contents: read` and
  wipe `/tmp/render-work` in an `if: always()` step, even after a failure.
- **Ephemeral links.** Telegram messages above 48 MiB carry a 6 hour presigned
  GET URL that is generated locally and only ever placed inside the Telegram API
  request body.

## Required GitHub Actions secrets

| Secret | Purpose |
| --- | --- |
| `R2_ENDPOINT` | `https://<account_id>.r2.cloudflarestorage.com` |
| `R2_BUCKET` | Private bucket that holds every job payload |
| `R2_ACCESS_KEY_ID` | R2 API token access key ID |
| `R2_SECRET_ACCESS_KEY` | R2 API token secret access key |
| `TELEGRAM_BOT_TOKEN` | Bot token for the admin preview chat |
| `TELEGRAM_ADMIN_ID` | Numeric chat ID that receives previews |

R2 tokens need `Object Read & Write` on the bucket. The bucket stays private; no
custom domain or public access is required.

## Local setup

Credentials live outside the repository:

```bash
mkdir -p ~/.config/castiario
cat > ~/.config/castiario/prod.env <<'EOF'
R2_ENDPOINT=https://<account_id>.r2.cloudflarestorage.com
R2_BUCKET=castiario-render-private
R2_ACCESS_KEY_ID=...
R2_SECRET_ACCESS_KEY=...
TELEGRAM_BOT_TOKEN=...
TELEGRAM_ADMIN_ID=...
EOF
chmod 600 ~/.config/castiario/prod.env

cat > ~/.config/castiario/github.env <<'EOF'
GITHUB_TOKEN=github_pat_...
EOF
chmod 600 ~/.config/castiario/github.env
```

Environment variables always win over the dotenv files, which is how CI
provides the same values from repository secrets.

Requirements on the machine that dispatches: `python3` (3.11+), `ffmpeg` /
`ffprobe`, and `zstd` (optional: without it bundles fall back to `.tar.gz`).

## One-command usage

```bash
# Render a full course module (all scenes) and deliver the master to Telegram
python3 pipeline/dispatch.py course ../cursos/ia-generativa/05-apps-y-ecosistemas

# Re-render only two scenes, reusing the previous run's other segments
python3 pipeline/dispatch.py course ../cursos/ia-generativa/05-apps-y-ecosistemas \
  --scenes scene-02-las-4-superficies,scene-05-nivel-3-ide-cli \
  --reuse-job course-20260101-101500-a1b2c3

# Render a reel (native Telegram video, no R2 link needed)
python3 pipeline/dispatch.py reel ../redes/castiario-corto-08-agentes-seguridad-raea

# Package without uploading or dispatching
python3 pipeline/dispatch.py course ../cursos/ia-generativa/05-apps-y-ecosistemas \
  --pack-only /tmp/module.tar.zst

# Plan only: no packing, no network
python3 pipeline/dispatch.py course ../cursos/ia-generativa/05-apps-y-ecosistemas --dry-run
```

`dispatch.py` prints the opaque `job_id`, the selected scenes, the bundle size,
and the two follow-up commands:

```bash
python3 pipeline/dispatch.py pull <job-id> --dest renders/<job-id> \
  --include-report --include-keyframes
python3 pipeline/dispatch.py cleanup <job-id>
```

`pull` downloads `master.mp4`, `qa-report.json`, and the keyframe tree from the
private bucket. `cleanup` deletes every object under `render-jobs/<job_id>/`.

## Pipeline in detail

1. **Pack (local).** Only source files are bundled: `_produccion/`,
   `proyecto-hyperframes/` (minus `.hyperframes/`), audio assets, and the
   manifest. Rendered segments (`_produccion/renders/`), `*.mp4`, caches, and
   VCS metadata are excluded. Reels additionally drop `out/` and
   `staged-container.json`, normalise absolute `media` symlinks to relative
   `assets`, and bundle a legacy `SFX_DIR` kit under `_ci_sfx/`.
2. **Plan (CI).** `ci_job.py plan-course` emits the scene matrix and module slug
   so `render-scene` fans out with `fail-fast: false`.
3. **Render (CI).** `render_scene.py` writes a single-scene `index.html`,
   renders 1920x1080 30 fps, normalises to H.264 `yuv420p` with an exact frame
   count, extracts three keyframes, and uploads the segment plus stills.
4. **Assemble (CI).** `assemble_master.py` validates every segment, concatenates
   losslessly, builds the SFX bed automatically when a cue manifest exists, and
   mixes VO + ducked BGM (-16 dB) + SFX + limiter.
5. **Quality gate (CI).** `qa_media.py` verifies resolution, 30 fps, H.264
   `yuv420p`, 48 kHz stereo audio, a clean full decode, and a peak inside
   `-35 dB .. -0.1 dB`, then writes `qa-report.json`.
6. **Deliver (CI).** `telegram_notify.py` streams reels (<= 48 MiB) via
   `sendVideo`, or sends a metadata message with a temporary presigned download
   link for larger masters.

## Selective re-rendering

`--scenes` restricts the matrix to the scenes that changed and `--reuse-job`
tells the assemble job where to fetch the untouched segments. Both workflows
accept the same inputs through `workflow_dispatch`, so a re-run is a single
command locally.

## Tests

```bash
python3 -m py_compile pipeline/*.py tests/*.py
python3 -m unittest discover -s tests -v
```

The suite is fully offline. It covers SigV4 signatures and presigned URLs,
secret redaction, packing hygiene and round-trip unpacking, the scene matrix,
the QA gate (with a synthetic ffmpeg clip when ffmpeg is present), Telegram
routing and redaction, and the structural guarantees of both workflows
(`contents: read`, zero `upload-artifact`, `if: always()` cleanup).

## License

MIT, see [LICENSE](LICENSE).
