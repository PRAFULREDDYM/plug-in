# Usage Guide

Detailed guide for using unistruct.

## Installation

**Basic (lightweight):**
```bash
pip install -e .
```

**With ML features:**
```bash
pip install -e ".[ml]"
```

**With ASR:**
```bash
pip install -e ".[asr]"
```

**With heavy ASR:**
```bash
pip install -e ".[asr-heavy]"
```

**System deps:**
- macOS: `brew install tesseract libmagic`
- Linux: `apt-get install tesseract-ocr libmagic1` (or equivalent)

## CLI Flags

**Profiles:**
- `--profile tiny`: Minimal resources, regex NER only
- `--profile fast`: Balanced, lightweight models
- `--profile quality`: Best quality, allows heavy models

**Device:**
- `--device auto`: Auto-detect (default)
- `--device cpu`: Force CPU
- `--device mps`: Apple Silicon GPU
- `--device cuda`: NVIDIA GPU

**Download control:**
- `--no-download`: Never download/install, never prompt
- `--yes`: Auto-approve all prompts
- `UNISTRUCT_AUTO_APPROVE_DOWNLOADS=1`: Env var equivalent of `--yes`

**Stage toggles:**
- `--disable-lang`: Skip language detection
- `--disable-intent`: Skip intent detection
- `--disable-ner`: Skip NER
- `--no-embed`: Skip text embeddings
- `--embed-media/--no-embed-media`: Toggle media embeddings (default: on)

**OCR:**
- `--ocr-engine auto`: Auto-select (prefers tesseract)
- `--ocr-engine tesseract`: Force tesseract
- `--ocr-engine paddle`: Force PaddleOCR (requires approval)

**ASR:**
- `--heavy`: Use heavy ASR models (openai-whisper, better quality)
- Default: lightweight (faster-whisper, tiny/base models)

**Output:**
- `-o, --output FILE`: Write JSON to explicit path (also saves to response/)

**Debug:**
- `--ner-raw`: Store raw NER tokens in metadata (for debugging)

## Stage Execution by File Type

**PDF:**
1. `ingest`: Extract text + images
2. `ocr`: Only if no extractable text found (or images present)
3. `embed_media`: If images extracted
4. `clean`, `chunk`, `lang`, `intent`, `ner`, `embed`: If text exists

**Image (PNG/JPG/etc):**
1. `ingest`: Load image
2. `ocr`: Always runs
3. `embed_media`: Always runs (even if OCR finds no text)
4. Text stages: Only if OCR produces text

**Video (MP4/etc):**
1. `ingest`: Load video
2. `ocr`: Optional (default off for video)
3. `asr`: If enabled (lightweight by default)
4. `embed_media`: Always runs (samples frames, mean-pools)
5. Text stages: Only if ASR/OCR produces text

**PPTX:**
1. `ingest`: Extract slide images
2. `ocr`: Runs on extracted images
3. `embed_media`: If images extracted
4. Text stages: If OCR produces text

**Text files:**
1. `ingest`: Extract text
2. `clean`, `chunk`, `lang`, `intent`, `ner`, `embed`: Always runs

## Output JSON Schema

```json
{
  "text": "Full extracted text...",
  "chunks": [
    {
      "text": "Chunk text...",
      "word_count": 150,
      "embedding": [0.1, 0.2, ...]
    }
  ],
  "metadata": {
    "file_path": "/path/to/file.pdf",
    "file_name": "file.pdf",
    "file_size": 12345,
    "file_type": "pdf",
    "detected_language": "en",
    "language_confidence": 0.95,
    "detected_intents": ["inform"],
    "entities": [
      {
        "text": "John Doe",
        "label": "PER",
        "score": 0.98,
        "start": 0,
        "end": 8
      }
    ],
    "embeddings": [
      {
        "type": "text",
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": 384,
        "vector": [0.1, 0.2, ...],
        "text": "Chunk preview..."
      },
      {
        "type": "image",
        "model": "openai/clip-vit-base-patch32",
        "dim": 512,
        "vector": [0.3, 0.4, ...]
      },
      {
        "type": "video",
        "model": "openai/clip-vit-base-patch32",
        "dim": 512,
        "vector": [0.5, 0.6, ...],
        "video": {
          "fps": 1.0,
          "max_frames": 16,
          "frames_used": 10,
          "pooling": "mean"
        }
      }
    ],
    "model_selection": {
      "device": "cpu",
      "ram_total_gb": 16.0,
      "ram_avail_gb": 8.0,
      "selected": {
        "media_model": "openai/clip-vit-base-patch32",
        "text_model": "sentence-transformers/all-MiniLM-L6-v2",
        "video_fps": 1.0,
        "video_max_frames": 16
      },
      "downgrades": []
    }
  },
  "needs_review": false,
  "stage_errors": [],
  "stages_ran": ["ingest", "ocr", "clean", "chunk", "lang", "intent", "ner", "embed", "embed_media"]
}
```

**Key fields:**
- `text`: Full extracted text (from PDF extraction, OCR, or ASR)
- `chunks`: Text split into ~200-word chunks (sentence-aware)
- `metadata.embeddings`: List of all embeddings (text, image, video)
- `metadata.entities`: Named entities (if NER ran)
- `needs_review`: `true` if something critical failed
- `stage_errors`: List of errors (informational or critical)
- `stages_ran`: Which stages executed

## Light vs Heavy ASR

**Light mode (default):**
- Uses `faster-whisper` (ctranslate2 backend)
- Models: `tiny` or `base` (auto-selected based on RAM)
- Fast, low memory
- If deps missing: skips silently (no error, no `needs_review`)

**Heavy mode (`--heavy` flag):**
- Uses `openai-whisper`
- Models: `small` or `medium` (auto-selected based on RAM)
- Better quality, slower, more memory
- If deps missing: errors and sets `needs_review=true`

**When to use heavy:**
- Need better transcription quality
- Have enough RAM (8GB+ recommended)
- Willing to wait longer

**When to use light:**
- Fast processing needed
- Limited RAM
- Good enough quality is fine

## FAQ

**Q: Why does my image file show "ocr: no text found" but needs_review is false?**
A: For image/video files, OCR finding no text is expected. If `embed_media` succeeded, that's the primary output, so `needs_review` stays `false`.

**Q: Video processing is slow. How do I speed it up?**
A: Use `--video-fps 0.5` and `--video-max-frames 8` to sample fewer frames. Or use `--device cpu` if you're on GPU but it's slower than expected.

**Q: Can I process multiple files in parallel?**
A: The CLI processes one file at a time. For parallel processing, write a script that calls the pipeline function directly or use `xargs -P`.

**Q: Models keep downloading. How do I cache them?**
A: Models are cached in `~/.cache/huggingface/`. The prefetch stage downloads them once, then reuses. If you see repeated downloads, check disk space or cache permissions.

**Q: What if I want to use a specific model?**
A: Use `--image-embed-model`, `--text-embed-model`, or `--asr-model` flags. System profile auto-selection is just a convenience.

**Q: How do I know which stages will run before processing?**
A: The execution plan is printed before any heavy imports/downloads. It shows file type, stages, and download status.

**Q: Can I use this in a Python script?**
A: Yes. Import `run_pipeline` from `unistruct.pipeline.pipeline` and `Config` from `unistruct.config`.

**Q: What's the difference between `--no-download` and offline mode?**
A: `--no-download` blocks downloads but doesn't set offline env vars. Offline mode (env vars) also blocks HuggingFace connectivity checks. Both result in graceful skips.

**Q: Why does my PDF skip OCR even though it's scanned?**
A: The planner checks for extractable text first. If it finds >= 100 chars, it assumes OCR isn't needed. To force OCR, you'd need to modify the planner logic (or use a PDF with no text layer).

**Q: How do I batch process files?**
A: Write a simple loop:
```bash
for f in *.pdf; do
    unistruct process "$f"
done
```
Outputs go to `response/0001.json`, `response/0002.json`, etc.

**Q: Can I disable media embeddings for images?**
A: Yes, use `--no-embed-media`. But for image-only files, embeddings are the primary output, so you'll get `needs_review=true` if they're disabled.

**Q: What happens if a stage fails?**
A: The error is added to `stage_errors`, and the pipeline continues. Only critical failures (like video embedding failing) set `needs_review=true`.
