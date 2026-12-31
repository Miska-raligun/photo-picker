# photo-pick

**Shot 800 frames this afternoon and dreading the cull?** photo-pick picks the keepers for you — entirely on your own machine. No upload, no cloud, no telemetry: your photos never leave your disk.

[![Rust](https://img.shields.io/badge/Rust-single%20binary-orange)](https://github.com/Miska-raligun/photo-picker)
[![Local-first](https://img.shields.io/badge/local--first-no%20upload-green)](https://github.com/Miska-raligun/photo-picker)
[![Stars](https://img.shields.io/github/stars/Miska-raligun/photo-picker?style=social)](https://github.com/Miska-raligun/photo-picker)

[中文说明](README.zh.md)

Local two-stage culling for burst-mode photography.

![photo-pick home](docs/screenshots/photopick-home.jpg)

![Culling results: 24 photos in, 16 kept, 8 rejected](docs/screenshots/photopick-run.jpg)

A Rust pipeline that ingests a folder of photos (JPEG or RAW), groups
near-duplicate bursts, scores each photo on a handful of dimensions, and
picks the keepers. Optionally calls a vision-language model (OpenAI,
Anthropic, or any OpenAI-compatible service like SiliconFlow) to explain
why one frame beat another. Ships as one Rust binary serving an embedded
React UI.

Everything runs on your machine. No upload, no cloud, no telemetry —
except the explicit VLM calls you trigger with your own key.

## Download

Latest release: [v0.16.1](https://github.com/Miska-raligun/photo-picker/releases/tag/v0.16.1) — Windows installers (`PhotoPick-Lite-0.16.1-x64.exe` / `PhotoPick-Models-0.16.1-x64.exe`), plus Linux and macOS (Apple Silicon) tarballs, are on the [Releases](https://github.com/Miska-raligun/photo-picker/releases) page, each with a `.sha256` checksum file.

## What it does

- **Stage A — bursts**: groups photos taken close in time whose visual
  content is nearly identical (CLIP cosine ≥ 0.95 by default). Within
  each burst, keeps the top K1 with a burst-specific blend that is mostly
  sharpness and open eyes: sharpness is measured per cell on a 2560 px
  image and compared on the cells where the burst is in focus, so a frame
  whose focus slipped to the background loses. Aesthetic differences
  between near-identical frames are mostly model noise and are shrunk
  toward the burst mean. The frames that lose stay visible in their
  composition group and are deleted by **Apply** like any other reject.
- **Stage B — compositions**: re-groups the Stage A picks by visual
  composition similarity (CLIP cosine ≥ 0.93). Within each composition
  group, keeps the top K2 by a *final* score that blends technical,
  aesthetic, composition, and face-bonus signals with scene-aware
  weights (portrait vs landscape vs mixed, decided automatically by
  face count and area).
- **Two output modes**:
  - default: copies / hardlinks selected files into an output directory
  - **in-place**: leaves the source untouched until you click **Apply**
    in the UI, which sends rejected files to the OS recycle bin
- **Star ratings for one-off shots**: selection only compares photos
  within a group, so a trip of mostly single shots keeps everything.
  Export with XMP sidecars and *Stars from the aesthetic score* to get
  ★1–4 ranked against the whole run (★4 = top 15 %, flagged = ★5), then
  filter the best of the trip in Lightroom / Capture One / digiKam.
  (Lightroom reads `.xmp` sidecars for RAW files only.)
- **Style extraction** (its own tab, independent of scanning): pick
  reference photos with a look you like and, optionally, the photos to
  restyle (a folder or files); download the look as a Lightroom / Camera Raw preset (`.xmp`:
  tone curve, RGB curves, saturation, HSL, colour grading) and/or a 3D LUT
  (`.cube`, for Photoshop, Affinity, Resolve, Capture One, darktable…) to
  apply by hand. Best with a few of those photos you've already edited —
  they're matched to their originals and the edit is learned precisely,
  including per-colour (HSL) changes when the edit isn't cropped. Unrelated
  reference photos give only a rough approximation (fade, contrast, split
  toning). Without photos to restyle you still get the file — from the
  references alone, with no contrast change and no preview.
  The page shows an approximate before/after first.
- **Review page**: a full-page, keyboard-first review of a run. A group
  overview (filter: needs review / unreviewed / 2+ photos / single photos;
  order: shoot order or needs-review first) flags close calls, kept photos
  with closed eyes and groups where the AI disagrees. Single photos are
  marked right in the overview: `P` / `X` on a tile (or on a selection,
  `Ctrl+A` / Shift- or Ctrl-click), hover buttons, or `Z` for a
  full-screen pass over them. In a group, `P` / `X` keep or drop, `Enter`
  confirms the group and opens the next unreviewed one, `C` compares 2–4
  photos side by side with synced zoom, and `Ctrl+Z` undoes. Press `?`
  for every shortcut.
- **Deleting**: in in-place mode, *Apply* sends the photos you drop to the
  trash (or deletes them). Photos no longer on disk — deleted from this
  run, from another scan of the same folder, or outside the app — drop out
  of the run's groups, so they're never offered again; a file restored
  from the trash comes back.
- **Decisions that stick**: your keep/drop decisions are stored by the
  server, keyed by file content, so they survive re-scans with other
  parameters, server restarts and browser switches. Each run shows how
  often the algorithm agreed with you, and *Learn from my decisions* fits
  the score weights to your choices; scans use them when *Use my learned
  weights* is on.
- **VLM ranking** (optional): sends a group's photos (burst rejects
  included, up to 8, at 1024–1280 px) to a chosen VLM, which ranks them
  with one-sentence reasons and says which it would keep. The UI shows
  the ranks on the photos, and *Adopt AI pick* turns the model's choice
  into decisions in one step.

## Status of scoring components

| Component | Status |
|---|---|
| Exposure, white balance, sharpness, noise | Real |
| Stage A burst clustering (CLIP cosine) | Real |
| Stage B composition clustering (CLIP cosine) | Real |
| Face detection (YuNet, opencv_zoo) | Real (bbox + 5 keypoints; smile is a keypoint heuristic) |
| Eye open / closed | Learned (OCEC classifier on keypoint-aligned eye crops); Laplacian heuristic fallback |
| Aesthetic score | Learned (LAION aesthetic linear head on a three-crop, full-frame CLIP embedding, weights built in); heuristic fallback without CLIP |
| Composition score | Heuristic (Laplacian saliency + rule-of-thirds + size + edge clipping). |
| VLM explain | Real (OpenAI-compatible + Anthropic Messages API) |

## Tech stack

- **Core**: Rust 1.95, ort 2.0 (ONNX Runtime), CLIP ViT-B/32, YuNet, OCEC,
  LAION aesthetic predictor
- **Server**: axum 0.7, tokio, rust-embed
- **UI**: Vite 8 + React 19 + TypeScript + Tailwind v4 + shadcn/ui +
  sonner + lucide-react
- **Cache**: SQLite (rusqlite, bundled)
- **Trash**: `trash` crate (cross-platform OS recycle bin)
- **RAW**: rawler (LGPL-2.1) for vendor-aware embedded-preview and
  metadata extraction, with an EXIF/byte-scan fallback for TIFF containers

## Supported formats

- **JPEG** — full
- **RAW** — CR2, CR3, NEF, ARW, DNG, PEF, ORF, RAF. Decoding uses the
  embedded preview (with a full demosaic fallback); timestamps / ISO /
  orientation come from EXIF, falling back to rawler's metadata decoders
  for the containers kamadak-exif can't walk (CR3, RAF).
- **HEIC** — not supported (would need libheif, a C dependency that
  breaks the self-contained release bundles).

## Build

### Prerequisites

- Rust stable (currently tested on 1.95)
- Node.js 22+, pnpm 10+
- Python 3 (for the one-shot ONNX Runtime decompression, see below)

### One-time setup

```bash
# 1) Fetch the prebuilt onnxruntime static lib (~85MB).
#    Builds via pyke's CDN; if your network blocks that,
#    scripts/fetch_onnxruntime.sh has a curl fallback.
bash scripts/fetch_onnxruntime.sh

# 2) Install + build the React UI
cd web
pnpm install
pnpm build
cd ..

# 3) Build the Rust server
cargo build --release --bin photo-pick-server
```

The first scan downloads the CLIP, YuNet and OCEC ONNX models to
`~/.cache/photo-pick/models/` (~85MB + ~230KB + ~0.5MB, SHA-256 pinned).
If the eye classifier can't be fetched, scans still run with a heuristic
eye-open signal.

### Testing without ONNX

The ONNX stack (CLIP + YuNet) sits behind the default `onnx` cargo feature.
To build or test the pure-Rust pipeline (ingest, scoring, grouping, cache)
without fetching/linking the onnxruntime static library:

```bash
cargo test -p photo-pick-core --no-default-features
```

## Run

```bash
./target/release/photo-pick-server
# → http://127.0.0.1:7777
```

Optional environment variables:

| Var | Purpose |
|---|---|
| `PHOTO_PICK_BIND` | bind address, default `127.0.0.1:7777` |
| `PHOTO_PICK_TOKEN` | access token required on every `/api` route. **Set this whenever the server listens on anything but localhost** — run ids are listable and `apply` deletes files, so an ungated LAN server lets anyone on the network delete your photos. Enter the same value in the UI's Settings dialog. |
| `PHOTO_PICK_BROWSE_ROOTS` | path-list (`:`/`;`-separated) the browse/scan/reveal endpoints may touch; default home + media mounts |
| `PHOTO_PICK_SCAN_CONCURRENCY` | max concurrent scan pipelines, default 2 |
| `PHOTO_PICK_IMAGE_DECODE_CONCURRENCY` | max concurrent thumb/preview decodes, default CPU count |
| `PHOTO_PICK_THUMB_CACHE_MB` | in-memory rendered-JPEG cache size, default 256 |
| `PHOTO_PICK_THUMB_DISK_MAX_MB` | cap the on-disk `.thumbs/` cache; trimmed LRU after each scan (unset = unbounded) |
| `PHOTO_PICK_MAX_RUNS` | in-memory run history cap, default 50 |
| `PHOTO_PICK_CACHE_MAX_ROWS` | LRU-trim the feature cache DB to N rows at scan start (unset = unbounded) |
| `PHOTO_PICK_CONFIG` | explicit path to a TOML config file (see below) |
| `OPENAI_API_KEY` | key for the OpenAI-compatible VLM provider |
| `OPENAI_BASE_URL` | full chat-completions endpoint, default OpenAI |
| `OPENAI_MODEL` | model id, default `gpt-4o` |
| `ANTHROPIC_API_KEY` | key for Anthropic Messages API |
| `ANTHROPIC_MODEL` | default `claude-opus-4-7` |
| `RUST_LOG` | tracing filter, e.g. `info,photo_pick_core=debug` |

Instead of exporting env vars you can keep server settings in a TOML file —
`./photo-pick.toml` next to where you launch, or
`<OS config dir>/photo-pick/config.toml`, or an explicit `PHOTO_PICK_CONFIG`
path. Keys are the env var names minus the `PHOTO_PICK_` prefix, lowercase;
explicitly-set env vars always win over the file:

```toml
bind = "0.0.0.0:7777"
token = "a-long-random-string"
browse_roots = "/home/me/Photos:/mnt/nas"
thumb_disk_max_mb = 1024
```

You can also configure the VLM per-browser via the in-app Settings dialog
(gear icon top-right). Configuration there is saved to localStorage and
overrides the server's env vars on a per-request basis.

A CLI binary is also shipped for headless use:

```bash
./target/release/photo-pick scan <source_dir> -o <output_dir> --k1 3 --k2 1
./target/release/photo-pick scan --help
```

## WSL note

On WSL2, the server's filesystem browser defaults to `/mnt` so Windows
drive letters appear at the top level. External / removable drives may
need explicit mounting:

```bash
sudo mount -t drvfs D: /mnt/d
```

## Project layout

```
crates/
  core/      pipeline, scoring, models, vlm, cache
  cli/       photo-pick (CLI)
  server/    photo-pick-server (axum) + embedded React build
web/         Vite + React + TS (UI source)
scripts/    fetch_onnxruntime.sh, make_fixtures.py
tests/      fixtures (synthetic JPEGs, generated)
```

## Privacy

API keys you enter in the Settings dialog live in your browser's
localStorage. Anyone with access to that browser profile can read them.
Don't enable custom-key mode on shared machines.

## License

MIT OR Apache-2.0 (workspace default).
