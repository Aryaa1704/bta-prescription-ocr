import os
import zipfile
from pathlib import Path
from collections import Counter

DATA_DIR = Path(r"C:\Users\anshi\.gemini\antigravity\scratch\bta_assessment\data")
ZIP_PATH = DATA_DIR / "dataset.zip"
EXTRACT_DIR = DATA_DIR / "extracted"

if not EXTRACT_DIR.exists():
    print("Extracting dataset.zip...")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)
    print("Extracted.")

print("\n=== Directory Tree (top 3 levels) ===")
for root, dirs, files in os.walk(EXTRACT_DIR):
    rel = Path(root).relative_to(EXTRACT_DIR)
    depth = len(rel.parts)
    if depth <= 2:
        print(f"{'  '*depth}{rel if str(rel) != '.' else 'extracted'}/ ({len(files)} files, {len(dirs)} dirs)")
        for f in sorted(files)[:10]:
            p = Path(root) / f
            print(f"{'  '*(depth+1)}- {f} ({p.stat().st_size} bytes)")
        if len(files) > 10:
            print(f"{'  '*(depth+1)}... and {len(files)-10} more files")
