# unistruct

**A lightweight, local-first pipeline for extracting structured text and embeddings from any file.**

Unistruct turns PDFs, images, videos, and presentations into clean, retrieval-ready JSON without brittle assumptions. It automatically detects file types, builds an execution plan based on available system resources, and handles missing dependencies gracefully.

## 🚀 Features

* **Unified Pipeline:** Handles PDF, PPTX, Images, Video, and Text via a single CLI entry point.
* **Local-First & Privacy Focused:** Runs entirely on your machine. No API keys required by default.
* **Smart Degradation:** If optional dependencies (like heavy ASR) are missing, stages skip silently without crashing.
* **Resource Aware:** Auto-selects models based on your hardware capabilities.
* **RAG-Ready Output:** Produces sentence-aware chunks and embeddings automatically.

## 📦 Installation

Unistruct is modular. Install only what you need to keep your environment light.

### 1. Basic Install (Lightweight)

Core text processing and file handling. No heavy ML libraries.

```bash
pip install -e .

```

### 2. Feature-Specific Extras

**For Embeddings & NER (Recommended):**
Includes `torch`, `sentence-transformers`, and `opencv-python`.

```bash
pip install -e ".[ml]"

```

**For Speech Recognition (ASR):**
Adds `faster-whisper` for video transcription.

```bash
pip install -e ".[asr]"

```

**For Heavy ASR:**
Adds `openai-whisper` for higher accuracy (requires more RAM).

```bash
pip install -e ".[asr-heavy]"

```

### 3. System Dependencies

You may need external tools for specific file types:

* **macOS:**
```bash
brew install tesseract libmagic ffmpeg

```


* **Linux (Ubuntu/Debian):**
```bash
sudo apt-get install tesseract-ocr libmagic1 ffmpeg

```



## ⚡ Quickstart

Process a file to generate a JSON report.

```bash
unistruct process document.pdf

```

By default, output is saved to `response/0001.json` (auto-incrementing).

### Examples

```bash
# Image (runs OCR)
unistruct process invoice.png

# Presentation (extracts slide text + images)
unistruct process deck.pptx

# Video (extracts frame embeddings + audio transcript)
unistruct process demo.mp4 --heavy

```

## 📄 Output Structure

The generated JSON contains everything needed for downstream indexing:

```json
{
  "text": "Full extracted text content...",
  "chunks": [
    { "text": "Sentence aware chunk...", "token_count": 45, "embedding": [...] }
  ],
  "metadata": {
    "file_name": "document.pdf",
    "file_type": "application/pdf",
    "language": "en",
    "entities": [...]
  },
  "stages_ran": ["ingest", "ocr", "clean", "embed"],
  "needs_review": false,
  "stage_errors": []
}

```

* **`needs_review`**: Returns `true` only if a *critical* stage failed (e.g., video embedding failed). Non-critical skips (like missing OCR text on an empty image) leave this as `false`.

## 🛠 Usage Patterns

### Batch Processing

Unistruct handles file naming automatically, making loops easy:

```bash
for f in data/*.pdf; do
    unistruct process "$f"
done

```

### Offline Mode

Force the pipeline to use only cached models and skip network calls:

```bash
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
unistruct process file.pdf --no-download

```

### Auto-Approve Downloads

Useful for CI/CD or automated scripts:

```bash
export UNISTRUCT_AUTO_APPROVE_DOWNLOADS=1
# OR
unistruct process file.pdf --yes

```

## ⚠️ Troubleshooting

**`ocr: no text found`**

* *Status:* Informational.
* *Cause:* The image or video frame contained no readable text.
* *Result:* `needs_review` remains `false` if other stages (like embeddings) succeeded.

**`embed_media: missing dependency`**

* *Status:* Critical (for video/image inputs).
* *Cause:* Missing `opencv-python`.
* *Fix:* Run `pip install -e ".[ml]"` or `pip install opencv-python`.

**`asr: ASR deps missing`**

* *Status:* Skipped (Light Mode) or Critical (Heavy Mode).
* *Fix:* Run `pip install -e ".[asr]"` to enable transcription.

## 💻 Development

1. Clone the repository.
2. Install in editable mode: `pip install -e ".[ml,asr]"`
3. Run tests:
```bash
pytest

```



**Project Structure:**

* `src/unistruct/cli.py` - Entry point.
* `src/unistruct/planner.py` - Logic for selecting stages based on file type.
* `src/unistruct/pipeline/` - Individual processing stages (OCR, Embed, NER, etc.).
* `src/unistruct/system_profile.py` - Resource detection logic.

## License

MIT