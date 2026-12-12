# naslens

> **Offline photo & video search for your NAS.**
> Find images by description, by face, or by the text printed on rack labels and asset tags — all running on your own GPU. Nothing leaves your machine.

---

## Why this exists

Every existing option is missing a piece:

| | Google Photos | PhotoPrism | Immich | **naslens** |
|---|---|---|---|---|
| Data never leaves your machine | ❌ | ✅ | ✅ | ✅ |
| Semantic search by description | ✅ | weak | weak | ✅ **SigLIP2** |
| Face recognition & clustering | ✅ | ✅ | ✅ | ✅ **ArcFace + quality gate** |
| **Search by text in the image** (rack numbers, asset tags, receipts) | ❌ | ❌ | ❌ | ✅ **OCR + structured code parsing** |
| Video search by frame **and by speech** | partial | ❌ | ❌ | ✅ |
| Incremental indexing (moving/renaming costs zero GPU) | — | partial | partial | ✅ **SHA-1 identity** |

**Real-world case**: indexed a data-center photo library of 1,510 files, then searched for *"photos of rack `LA_BD1002_1`"*.
Google Photos and PhotoPrism cannot do that at all.

---

## Quick start

```bash
pip install naslens

# 1. Point it at your media (read-only; naslens never writes there)
export NASLENS_ROOTS="//nas/photos"              # Linux / macOS
set NASLENS_ROOTS=\\nas\photos                   # Windows
export NASLENS_INDEX_DIR="$HOME/naslens-index"   # index must live on local disk

# 2. Build the index (one-time, incremental afterwards)
naslens scan                  # directory walk + SHA-1 change detection
naslens meta                  # EXIF capture time / GPS / thumbnails
naslens embed                 # faces + image-text embeddings
naslens video                 # video keyframes + audio transcription
naslens ocr                   # text printed in the picture

# 3. Search
naslens find text "a black and white cat"
naslens find similar my-photo.jpg
naslens find face person.jpg
naslens find code "LA_BD1002_1"
naslens find audio "birthday"

# 4. Browse the results (originals viewable and downloadable)
naslens serve &               # http://127.0.0.1:8765
# add --html to any find command to emit a clickable gallery
```

---

## Core design (three rules we do not break)

### 1. File identity is SHA-1; the path is just an address

Reorganize your albums, rename folders, move to a new NAS — **the index follows, and no vector is recomputed**.

```
path changed, same SHA-1   → update path only; face labels and embeddings untouched, 0 GPU cost
SHA-1 changed (overwrite)  → delete the old vectors first, then recompute. Never two copies.
file disappeared           → soft-delete; only mark it gone after missing in two consecutive scans
```

**Why it matters**: a million-photo library that triggers a full reindex every time you tidy folders
costs days of GPU time.

### 2. You name people; the model never does

ArcFace answers "do these look alike". `naslens label` only groups faces. **The name is always yours to type.**

```bash
naslens label --list-clusters      # cluster 0: 20 faces / 17 files
naslens label --show-cluster 0     # look at those faces
naslens label --name Alex --cluster 0
```

### 3. Only "reliable faces" count as identity evidence

ArcFace is dependable around a **112×112 frontal face**. Failures we actually hit:

- **Fake face**: the rim of a bowl of congee detected as a face (39×46 px, det=0.569) — it matched itself at **0.897**
- **Tiny faces**: 25–33 px faces in group shots score 0.24–0.5 against the same person, so clustering stitches strangers together
- **Low-resolution detection**: a crisp 3088 px face downscaled to 1024 for detection put the bounding box **on a palm tree in the background**

The guard:

```python
FACE_RELIABLE_PIXELS = 64     # short side of the box in the ORIGINAL image >= 64 px
FACE_RELIABLE_SCORE  = 0.60   # and detection confidence >= 0.60
FACE_DET_LONG_EDGE   = 0      # run face detection at full resolution, never on a thumbnail
```

Small faces **are still indexed** (searchable by time or description) — they just **never participate in identity matching**.
Better to miss than to match the wrong person.

---

## Search by the text in the picture

CLIP/SigLIP2 cannot read digits on a sticker. Rack, asset, and receipt lookups need OCR plus **structured code parsing**:

```bash
naslens find code "LA_BD1002_1"     # rack / optical-module labels
naslens find code "99PP0601"       # equipment IDs (tolerates OCR dropping the last digit)
naslens ocr --find "CAS-"          # work-order numbers
```

Codes are parsed into fields, so lookup no longer depends on the string being complete:

```
LA_BD1002_1  →  {site: LA, kind: BD, rack: 1002, sub: 1}
99PP0602     →  {type: device, prefix: 99PP, block: 06, pos: 02}
0201        →  {type: rack_sign, rack: 0201}
```

**Fuzzy matching is on by default**: separator differences are ignored, `O↔0` / `I↔1` confusions are tolerated,
and for codes of 6+ characters **the last 1–2 characters may be missing**.

### When the label is simply too small: zoom and re-read

Measured: `LA_BD1002_1` occupies only ~100 px (**2% of the frame**) in a 4284×5712 photo.
Even a VLM-grade OCR (PaddleOCR-VL) **cannot read it** — not a model problem, simply not enough pixels.
We verified this with a teacher-forcing test: feeding the tokens in still produced no output.

The fix is not a bigger model:

> **Anchor on the existing detection box → crop a small window → upscale 4× → OCR again**

Measured result: **63.5% of truncated codes completed, and zero regressions when taking the union** of both passes.

```bash
export NASLENS_OCR_BACKEND=rapidocr_zoom    # ~7x slower, large gain in code completion
```

---

## Architecture

```
                     NAS / photo share (read-only — not one byte written)
                                │
                    ┌───────────▼───────────┐
                    │  scanner  SHA-1 delta  │
                    ├───────────┬───────────┤
     metadata ◄─────┤ meta      │ embed     ├──────► faces + image-text vectors
     EXIF/GPS       ├───────────┼───────────┤        (ArcFace / SigLIP2)
     thumbnails     │ ocr       │ video     │
                    │ image text│ frames+ASR│
                    └───────────┴───────────┘
                                │
                    ┌───────────▼───────────┐
                    │ SQLite + vectors (local)│  ← never on the NAS
                    └───────────┬───────────┘
                                │
          find text / face / similar / code / audio
                                │
                    ┌───────────▼───────────┐
                    │ gallery.html + serve   │  ← click a thumb, view/download the original
                    └───────────────────────┘
```

**The index must live on local disk**: SQLite corrupts over SMB, and vector search over the network
turns millisecond lookups into multi-second waits.

---

## Performance (measured, not estimated)

Hardware: RTX 4090 / Windows 11 / NAS over SMB (24 MB/s)

| Stage | 1,510 files | Note |
|---|---|---|
| First scan (full SHA-1) | 208 s | 4.4 GB |
| **Incremental scan (no changes)** | **7.5 s** | fast path, files not read |
| meta (EXIF + thumbnails) | 2.4 files/s | |
| embed (faces) | 1.4 files/s | CUDA |
| embed (SigLIP2 image-text) | **51 files/s** | 4× slower than ViT-B-32 — but **more relevant results in 4 of 5 queries** |
| video (frames + faces + CLIP + ASR) | 109 s / 31 clips | |
| ocr | ~1 image/s (~7 s/image with zoom re-read) | |
| **search** | **sub-second** | |

**Indexing is a one-time cost; querying is nearly free.**

---

## Optional: run as a DSH plugin (`adapters/dsh/`)

naslens is a standalone tool and **needs no host app**. If you happen to use
[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness), `adapters/dsh/` is a thin adapter that mounts the
same `/pvs-file/*` routes onto the DSH web server, so you can skip running `naslens serve`.
**Deleting the adapter does not affect any naslens functionality.**

---

## Known limitations

- **HEIC is not displayable in browsers.** `naslens serve` transcodes to JPEG for preview; "download original" still returns the true HEIC.
- **Cross-time face recall is limited**: June and October photos of the same person may not match if either face is small. By design — miss rather than mismatch.
- **OCR cannot read labels under glare or occlusion**: `LA_B10_1` still reads as `LA EZ_B10_1` after zoom; fuzzy matching is the fallback.
- **Video precision ceiling**: we can point to "the 7th second", not to a specific frame's subtle motion.

---

## License

MIT
