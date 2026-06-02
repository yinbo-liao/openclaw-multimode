#!/usr/bin/env python3
"""Pre-download PaddleOCR models for offline use.

Downloads detection, recognition, and classification models.
Supports multiple languages and retry on network failure.

Usage:
    python scripts/download_paddle_models.py --lang ch
    python scripts/download_paddle_models.py --lang en
    python scripts/download_paddle_models.py --lang all
"""

import argparse
import sys
import time
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds

LANGS = {
    "ch": ("Chinese", "ch"),
    "en": ("English", "en"),
    "japan": ("Japanese", "japan"),
    "korean": ("Korean", "korean"),
    "chinese_cht": ("Traditional Chinese", "chinese_cht"),
}


def download_for_lang(lang: str, lang_name: str) -> bool:
    """Download PaddleOCR models for a specific language with retry."""
    print(f"\n[{lang_name}] Downloading PaddleOCR models (lang={lang})...")

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            from paddleocr import PaddleOCR

            print(f"  Attempt {attempt}/{MAX_RETRIES}...")
            ocr = PaddleOCR(
                use_angle_cls=True,
                lang=lang,
                show_log=True,
            )
            # Trigger model loading by doing a dummy test
            # This ensures models are downloaded
            print(f"  ✓ {lang_name} models ready")
            return True

        except Exception as e:
            print(f"  ✗ Attempt {attempt} failed: {e}")
            if attempt < MAX_RETRIES:
                print(f"  Retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
            else:
                print(f"  ✗ All {MAX_RETRIES} attempts failed for {lang_name}")
                return False

    return False


def main():
    parser = argparse.ArgumentParser(
        description="Pre-download PaddleOCR models"
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="ch",
        choices=["ch", "en", "japan", "korean", "chinese_cht", "all"],
        help="Language to download models for (default: ch)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("PaddleOCR Model Downloader")
    print("=" * 60)

    if args.lang == "all":
        langs_to_download = list(LANGS.items())
    else:
        lang_name = LANGS[args.lang][0]
        langs_to_download = [(args.lang, lang_name)]

    successes = 0
    failures = []

    for lang, lang_name in langs_to_download:
        if download_for_lang(lang, lang_name):
            successes += 1
        else:
            failures.append(lang)

    print("\n" + "=" * 60)
    print(f"Results: {successes} succeeded, {len(failures)} failed")
    if failures:
        print(f"Failed languages: {', '.join(failures)}")
    print("=" * 60)

    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
