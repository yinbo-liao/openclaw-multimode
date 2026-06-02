# OpenClawAI Multimodal Skill — User Guide

## What This Skill Does

This skill adds three AI capabilities to your OpenClawAI workspace:

| Capability | What it does | Best for |
|-----------|-------------|----------|
| **Speech-to-Text** | Converts audio files to text | Meeting recordings, voice notes, interviews |
| **Image OCR** | Extracts text from images | Scanned documents, screenshots, signs, menus |
| **Daily Summary** | Summarizes conversations by date | End-of-day recap, catching up after time away |

---

## Installation

### Step 1: Prerequisites

- Python 3.11+
- Node.js 18+
- An OpenAI API key (for Whisper transcription and GPT-4o fallback)

### Step 2: Install the skill

Copy the skill folder into your OpenClawAI skills directory, then:

```bash
cd openclaw-multimodal-skill

# Install Python dependencies
pip install -r requirements.txt

# Install Node.js dependencies (for the plugin bridge)
npm install && npm run build

# Initialize the conversation memory database
python scripts/init_db.py
```

### Step 3: Configure environment

Copy `.env.example` to `.env` and fill in your values:

```bash
# Required for transcription and GPT-4o fallback
OPENAI_API_KEY=sk-your-key-here

# Optional: additional keys for automatic rotation
OPENAI_API_KEY_2=sk-your-backup-key
```

### Step 4: Pre-download OCR models (recommended)

```bash
# Download Chinese models (default)
python scripts/download_paddle_models.py --lang ch

# Or download all language models
python scripts/download_paddle_models.py --lang all
```

This step downloads ~500MB of PaddleOCR models. The models are **private** — all OCR runs locally on your machine, no data leaves your computer.

---

## Commands

### `/transcribe` — Audio to Text

Convert speech in audio files to written text.

```
Command:  /transcribe [audio_file] [language?]
```

| Example | What it does |
|---------|-------------|
| `/transcribe meeting.mp3` | Transcribes meeting.mp3 (auto-detect language) |
| `/transcribe interview.wav en` | Transcribes with English language hint |
| `/transcribe voice_note.m4a zh` | Transcribes with Chinese language hint |

**Supported audio formats:** MP3, WAV, M4A, WEBM, MP4, MPEG, MPGA

**How it works:**
1. Upload your audio file
2. Type `/transcribe filename.mp3`
3. The text appears in your conversation

Behind the scenes, it uses OpenAI Whisper API by default. If you set `WHISPER_MODE=local` in your `.env`, it uses faster-whisper running entirely on your machine — no data sent to OpenAI.

---

### `/ocr` — Extract Text from Images

Pull text out of images, screenshots, scanned documents, and photos.

```
Command:  /ocr [image_file] [provider?] [language?]
```

| Example | What it does |
|---------|-------------|
| `/ocr document.png` | Extracts text using PaddleOCR (default, runs locally) |
| `/ocr scan.jpg paddleocr ch` | PaddleOCR with Chinese language |
| `/ocr menu.jpg paddleocr en` | PaddleOCR with English language |
| `/ocr handwriting.jpg gpt4o` | Uses GPT-4o Vision (better for handwriting) |

**Supported image formats:** PNG, JPG, JPEG, GIF, WEBP

**OCR providers:**

| Provider | Speed | Best for | Privacy |
|----------|-------|----------|---------|
| `paddleocr` *(default)* | ~0.8s CPU / 0.15s GPU | Printed text, documents | **Fully local** — no data sent anywhere |
| `gpt4o` | ~2.5s | Handwriting, complex layouts, tables | Data sent to OpenAI |
| `tesseract` | ~1.2s | Lightweight fallback | Fully local |

**Language codes:** `ch` (Chinese), `en` (English), `japan` (Japanese), `korean` (Korean), `chinese_cht` (Traditional Chinese)

**How it works:**
1. Upload or paste an image
2. Type `/ocr imagename.png`
3. The extracted text appears, along with confidence scores and processing time

The default PaddleOCR engine runs entirely on your computer — fast, private, and free with no API costs.

---

### `/summary` — Daily Conversation Recap

Get an AI-generated summary of everything discussed on a specific day.

```
Command:  /summary [YYYY-MM-DD?] [format?]
```

| Example | What it does |
|---------|-------------|
| `/summary` | Summarizes today's conversations |
| `/summary 2024-06-01` | Summarizes conversations from June 1, 2024 |
| `/summary 2024-06-01 markdown` | Summary in markdown format |

**The summary includes:**
- A concise overview of the day's conversations
- Key topics discussed
- Action items and decisions made
- Overall sentiment (positive/negative/neutral)

**How it works:**
1. Your conversations are automatically stored as you chat
2. Type `/summary` at any time to get a recap
3. The AI reads all of that day's conversations and produces a structured summary
4. Summaries are **cached** — asking for the same date twice returns instantly

---

## Practical Workflows

### Workflow 1: Transcribe a Meeting Recording

```
You:  /transcribe weekly_standup.mp3

Bot:  [Meeting transcript...]
      ---
      Meta: processing_time: 3.2s | mode: api | word_count: 450
```

### Workflow 2: OCR a Scanned Document

```
You:  /ocr contract_scan.png

Bot:  [Extracted text from the scanned contract...]
      ---
      Meta: provider: paddleocr | confidence: 0.92 | processing_time: 0.8s
```

### Workflow 3: OCR with Fallback for Handwriting

```
You:  /ocr handwritten_note.jpg gpt4o

Bot:  [Text extracted from handwriting by GPT-4o...]
      ---
      Meta: provider: gpt4o | processing_time: 2.5s
```

### Workflow 4: End-of-Day Summary

```
You:  /summary

Bot:  {
        "summary": "Discussed Q3 product roadmap, AI agent integration,
                    and budget allocation. Made decisions on tech stack.",
        "key_topics": ["Q3 Roadmap", "AI Integration", "Budget"],
        "action_items": ["Prepare AI integration proposal by Friday",
                         "Share budget spreadsheet with team"],
        "sentiment": "positive",
        "participant_count": 3
      }
```

---

## Configuration Reference

Edit your `.env` file to customize behaviour:

| Setting | Default | What it does |
|---------|---------|-------------|
| `WHISPER_MODE` | `api` | `api` = OpenAI Whisper, `local` = faster-whisper on-device |
| `WHISPER_MODEL_SIZE` | `base` | Local model: `tiny` (fastest) to `large-v3` (most accurate) |
| `PADDLEOCR_LANG` | `ch` | Default OCR language |
| `PADDLEOCR_USE_GPU` | `false` | Set to `true` for ~5x faster OCR (requires NVIDIA GPU) |
| `OCR_FALLBACK_ENABLED` | `true` | If PaddleOCR fails, try GPT-4o then Tesseract |
| `MAX_FILE_SIZE_MB` | `25` | Maximum upload size for audio/image files |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | `60` | How many requests per minute are allowed |
| `DATABASE_URL` | `sqlite:///./openclaw_memory.db` | Where conversation history is stored |

---

## GPU Acceleration (Optional, ~5x faster OCR)

If you have an NVIDIA GPU:

1. Check your GPU:
   ```bash
   python scripts/check_gpu.py
   ```

2. Enable GPU in `.env`:
   ```bash
   PADDLEOCR_USE_GPU=true
   ```

3. Or use the GPU Docker image:
   ```bash
   docker compose up openclaw-multimodal-gpu
   ```

Performance with GPU:
- OCR per image: **0.15s** (vs 0.8s on CPU)
- Throughput: **6.7 images/second** (vs 1.25 on CPU)

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "PaddleOCR not installed" | Run `pip install paddleocr==2.7.3` |
| OCR on Windows fails | Install [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) |
| Chinese characters garbled in output | Install fonts: `apt-get install fonts-noto-cjk` (Linux) |
| "OpenAI API key not configured" | Set `OPENAI_API_KEY` in your `.env` file |
| Transcription very slow | Use `WHISPER_MODE=api` (cloud) instead of local |
| OCR very slow on CPU | Enable MKL-DNN: `PADDLEOCR_ENABLE_MKLDNN=true` |
| "CUDA out of memory" | Reduce image size or lower `rec_batch_num` in paddleocr config |
| "Database is locked" | Only one process can write to SQLite at a time; stop other instances |

---

## Privacy Summary

| Operation | Data leaves your computer? |
|-----------|--------------------------|
| PaddleOCR (default) | **No** — runs entirely locally |
| faster-whisper (local mode) | **No** — runs entirely locally |
| Whisper API | **Yes** — audio sent to OpenAI |
| GPT-4o Vision | **Yes** — image sent to OpenAI |
| Daily Summary | **Yes** — conversation text sent to OpenAI |
| Tesseract | **No** — runs entirely locally |

To maximize privacy: use local Whisper (`WHISPER_MODE=local`) and stick with the default PaddleOCR provider for images. Conversation summaries always use GPT-4o-mini, so that text is sent to OpenAI — if this is a concern, only use `/transcribe` and `/ocr`.
