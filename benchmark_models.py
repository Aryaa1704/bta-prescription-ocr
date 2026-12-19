"""
Benchmark multiple open-weight OCR models on the held-out validation split.
Evaluates Raw OCR, Naive Lexicon Snap, and Gated Lexicon + Abstention
using asymmetric clinical-risk metrics.
"""

import csv
import json
import time
from pathlib import Path
from typing import Callable, List, Tuple

from PIL import Image

from metrics import evaluate_predictions
from postprocess import LexiconMatcher

BASE_DIR = Path(r"C:\Users\anshi\.gemini\antigravity\scratch\bta_assessment")
IMG_DIR = BASE_DIR / "data" / "extracted" / "Dataset" / "Train_Set"
SPLITS_DIR = BASE_DIR / "splits"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_val_subset(limit: int = 150) -> List[Tuple[Path, str]]:
    with open(SPLITS_DIR / "val_split.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit and limit < len(rows):
        rows = rows[:limit]
    return [(IMG_DIR / r["Images"], r["Text"]) for r in rows]


def load_lexicon() -> List[str]:
    with open(SPLITS_DIR / "lexicon_train.txt", "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def run_rapidocr(img_paths: List[Path]) -> Tuple[List[Tuple[str, float]], float]:
    from rapidocr_onnxruntime import RapidOCR
    import numpy as np

    engine = RapidOCR()
    preds: List[Tuple[str, float]] = []
    t0 = time.perf_counter()
    for p in img_paths:
        arr = np.array(Image.open(p).convert("RGB"))
        res, _ = engine(arr)
        if not res:
            preds.append(("", 0.0))
        else:
            # Join detected lines left-to-right / top-to-bottom
            text = " ".join(item[1] for item in res)
            conf = sum(float(item[2]) for item in res) / len(res)
            preds.append((text, conf))
    dt = time.perf_counter() - t0
    return preds, dt


def run_easyocr(img_paths: List[Path]) -> Tuple[List[Tuple[str, float]], float]:
    import easyocr
    import numpy as np

    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    preds: List[Tuple[str, float]] = []
    t0 = time.perf_counter()
    for p in img_paths:
        arr = np.array(Image.open(p).convert("RGB"))
        res = reader.readtext(arr, detail=1)
        if not res:
            preds.append(("", 0.0))
        else:
            text = " ".join(item[1] for item in res)
            conf = sum(float(item[2]) for item in res) / len(res)
            preds.append((text, conf))
    dt = time.perf_counter() - t0
    return preds, dt


def run_trocr(model_id: str, img_paths: List[Path]) -> Tuple[List[Tuple[str, float]], float]:
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    processor = TrOCRProcessor.from_pretrained(model_id)
    model = VisionEncoderDecoderModel.from_pretrained(model_id)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    preds: List[Tuple[str, float]] = []
    t0 = time.perf_counter()
    batch_size = 8
    with torch.no_grad():
        for i in range(0, len(img_paths), batch_size):
            batch_paths = img_paths[i : i + batch_size]
            imgs = [Image.open(p).convert("RGB") for p in batch_paths]
            pixel_values = processor(images=imgs, return_tensors="pt").pixel_values.to(device)
            outputs = model.generate(
                pixel_values,
                max_new_tokens=32,
                return_dict_in_generate=True,
                output_scores=True,
            )
            texts = processor.batch_decode(outputs.sequences, skip_special_tokens=True)
            # Compute mean token probability as confidence proxy
            if outputs.scores:
                probs = [torch.softmax(s, dim=-1).max(dim=-1).values for s in outputs.scores]
                seq_confs = torch.stack(probs, dim=1).mean(dim=1).tolist()
            else:
                seq_confs = [1.0] * len(texts)
            for txt, c in zip(texts, seq_confs):
                preds.append((txt, float(c)))
    dt = time.perf_counter() - t0
    return preds, dt


def evaluate_model(
    name: str,
    raw_preds: List[Tuple[str, float]],
    targets: List[str],
    matcher: LexiconMatcher,
    lexicon: List[str],
    elapsed_sec: float,
):
    rows = []
    for mode in ["raw", "naive_snap", "gated"]:
        if mode == "raw":
            final_preds = [matcher.match(txt, mode="raw") for txt, _ in raw_preds]
        elif mode == "naive_snap":
            final_preds = [matcher.match(txt, mode="naive_snap") for txt, _ in raw_preds]
        else:
            final_preds = [
                matcher.match(txt, mode="gated", snap_threshold=78.0, margin_threshold=5.0, ocr_conf=conf, min_ocr_conf=0.35)
                for txt, conf in raw_preds
            ]
        summary = evaluate_predictions(final_preds, targets, lexicon)
        rows.append(
            {
                "model": name,
                "postprocess": mode,
                "exact_match": round(summary.exact_match * 100, 2),
                "mean_cer": round(summary.mean_cer, 4),
                "abstain_pct": round(summary.abstention_rate * 100, 2),
                "invalid_err_pct": round(summary.invalid_misspelling_rate * 100, 2),
                "dangerous_err_pct": round(summary.dangerous_confusion_rate * 100, 2),
                "clinical_risk": round(summary.clinical_risk_score, 4),
                "ms_per_img": round(elapsed_sec * 1000 / len(targets), 1),
            }
        )
    return rows


def main():
    samples = load_val_subset(limit=150)
    img_paths = [p for p, _ in samples]
    targets = [t for _, t in samples]
    lexicon = load_lexicon()
    matcher = LexiconMatcher(lexicon)

    all_results = []
    runners: List[Tuple[str, Callable[[], Tuple[List[Tuple[str, float]], float]]]] = [
        ("RapidOCR-PPOCRv4", lambda: run_rapidocr(img_paths)),
        ("EasyOCR-CRNN", lambda: run_easyocr(img_paths)),
        ("TrOCR-small-handwritten", lambda: run_trocr("microsoft/trocr-small-handwritten", img_paths)),
        ("TrOCR-base-handwritten", lambda: run_trocr("microsoft/trocr-base-handwritten", img_paths)),
    ]

    for name, fn in runners:
        print(f"\nRunning {name} on {len(img_paths)} validation images...")
        try:
            raw_preds, dt = fn()
            rows = evaluate_model(name, raw_preds, targets, matcher, lexicon, dt)
            all_results.extend(rows)
            for r in rows:
                print(
                    f"  [{r['postprocess']:10s}] EM={r['exact_match']:5.2f}% | CER={r['mean_cer']:.3f} | "
                    f"Abst={r['abstain_pct']:5.2f}% | Invalid={r['invalid_err_pct']:5.2f}% | "
                    f"Danger={r['dangerous_err_pct']:5.2f}% | Risk={r['clinical_risk']:.3f} | {r['ms_per_img']}ms/img"
                )
        except Exception as e:
            print(f"  FAILED {name}: {e}")

    out_json = RESULTS_DIR / "benchmark_val150.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved benchmark results to {out_json}")


if __name__ == "__main__":
    main()
