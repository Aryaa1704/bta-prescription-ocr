"""
Inference entrypoint for BTA Handwritten Prescription Medicine Recognition.

Required CLI interface:
    python predict.py --images <DIR> --lexicon <FILE> --out preds.csv
"""

import argparse
import csv
import zipfile
from pathlib import Path
from typing import List

import gdown
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from postprocess import LexiconMatcher

DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights" / "trocr-base-handwritten"
WEIGHTS_GDRIVE_ID = "1vp8fEkYKKRgiDon9qmcy9rQx85xfyOHr"
WEIGHTS_DRIVE_URL = "https://drive.google.com/drive/folders/1hRDmSoWfYbv2fuLVhXF272SrbYowSIb7"
FALLBACK_MODEL_ID = "microsoft/trocr-base-handwritten"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def ensure_weights(weights_dir: Path) -> str:
    """Ensure fine-tuned SFT+GRPO weights exist locally; download from Google Drive if missing."""
    safetensors_path = weights_dir / "model.safetensors"
    if safetensors_path.exists():
        return str(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    zip_path = weights_dir.parent / "weights_grpo.zip"
    try:
        print(f"Downloading fine-tuned weights from Google Drive ({WEIGHTS_DRIVE_URL}) ...")
        gdown.download(id=WEIGHTS_GDRIVE_ID, output=str(zip_path), quiet=False)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(weights_dir)
        zip_path.unlink(missing_ok=True)
        if safetensors_path.exists():
            return str(weights_dir)
    except Exception as e:
        print(f"Warning: could not download Drive weights ({e}); falling back to {FALLBACK_MODEL_ID}.")
    return FALLBACK_MODEL_ID


def load_lexicon(path: Path) -> List[str]:
    entries: List[str] = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if s:
                entries.append(s)
    return entries


def list_images(images_dir: Path) -> List[Path]:
    files = [
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    files.sort(key=lambda p: p.name)
    return files


def predict_batch(
    image_paths: List[Path],
    lexicon: List[str],
    weights_dir: Path,
    batch_size: int = 16,
    snap_threshold: float = 72.0,
    margin_threshold: float = 4.0,
    min_ocr_conf: float = 0.35,
) -> List[dict]:
    model_source = ensure_weights(weights_dir)
    processor = TrOCRProcessor.from_pretrained(model_source)
    model = VisionEncoderDecoderModel.from_pretrained(model_source)
    model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    matcher = LexiconMatcher(lexicon)
    results: List[dict] = []

    with torch.no_grad():
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            imgs = [Image.open(p).convert("RGB") for p in batch_paths]
            pixel_values = processor(images=imgs, return_tensors="pt").pixel_values.to(device)
            outputs = model.generate(
                pixel_values,
                max_new_tokens=32,
                return_dict_in_generate=True,
                output_scores=True,
            )
            texts = processor.batch_decode(outputs.sequences, skip_special_tokens=True)
            if outputs.scores:
                probs = [torch.softmax(s, dim=-1).max(dim=-1).values for s in outputs.scores]
                seq_confs = torch.stack(probs, dim=1).mean(dim=1).tolist()
            else:
                seq_confs = [1.0] * len(texts)

            for path, raw_txt, conf in zip(batch_paths, texts, seq_confs):
                pred = matcher.match(
                    raw_txt,
                    mode="gated",
                    snap_threshold=snap_threshold,
                    margin_threshold=margin_threshold,
                    ocr_conf=float(conf),
                    min_ocr_conf=min_ocr_conf,
                )
                results.append({"filename": path.name, "prediction": pred})

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Predict handwritten medicine names from prescription image crops."
    )
    parser.add_argument("--images", type=Path, required=True, help="Directory of prescription images")
    parser.add_argument("--lexicon", type=Path, required=True, help="Text file of valid medicine names (one per line)")
    parser.add_argument("--out", type=Path, required=True, help="Output CSV path")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_DIR, help="Local model weights directory")
    parser.add_argument("--batch-size", type=int, default=16, help="Inference batch size")
    args = parser.parse_args()

    image_paths = list_images(args.images)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {args.images}")

    lexicon = load_lexicon(args.lexicon)
    rows = predict_batch(
        image_paths=image_paths,
        lexicon=lexicon,
        weights_dir=args.weights,
        batch_size=args.batch_size,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "prediction"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} predictions to {args.out}")


if __name__ == "__main__":
    main()
