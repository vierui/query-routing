#!/usr/bin/env python3
"""
HotpotQA Dataset Downloader

Downloads the HotpotQA dev distractor dataset from the official source.
"""

import os
import urllib.request
from pathlib import Path

# Configuration
HOTPOT_URL = "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"
OUTPUT_FILE = Path(__file__).parent.parent / "hotpot_dev_distractor_v1.json"


def download_with_progress(url: str, output_path: Path):
    """
    Download file with progress indicator.

    Args:
        url: URL to download
        output_path: Path to save file
    """
    print(f"Downloading: {url}")
    print(f"Saving to: {output_path}")

    # Ensure parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def report_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100, downloaded * 100 / total_size)
            mb_downloaded = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"\r  Progress: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, output_path, reporthook=report_progress)
    print()  # Newline after progress


def main():
    """Main execution."""
    print("=" * 60)
    print("HotpotQA Dataset Downloader")
    print("=" * 60)

    # Check if file already exists
    if OUTPUT_FILE.exists():
        file_size_mb = OUTPUT_FILE.stat().st_size / (1024 * 1024)
        print(f"\nFile already exists: {OUTPUT_FILE}")
        print(f"  Size: {file_size_mb:.1f} MB")

        response = input("\nRe-download? [y/N]: ").strip().lower()
        if response != "y":
            print("Skipping download.")
            return 0

    # Download
    try:
        download_with_progress(HOTPOT_URL, OUTPUT_FILE)
    except Exception as e:
        print(f"\nDownload failed: {e}")
        return 1

    # Verify download
    if OUTPUT_FILE.exists():
        file_size_mb = OUTPUT_FILE.stat().st_size / (1024 * 1024)
        print(f"\nDownload complete!")
        print(f"  File: {OUTPUT_FILE}")
        print(f"  Size: {file_size_mb:.1f} MB")
        return 0
    else:
        print("\nDownload failed: file not created")
        return 1


if __name__ == "__main__":
    exit(main())
