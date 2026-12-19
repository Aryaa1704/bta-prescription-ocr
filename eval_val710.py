"""
Evaluate TrOCR-base-handwritten on the full 710-image validation split,
save local weights for offline reproducibility in predict.py,
and run a clinical-risk vs coverage threshold sweep + Seen/OOV breakdown.
"""

import csv
import json
import time
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from metrics import evaluate_predictions, normalize_text
from postprocess import LexiconMatcher

BASE_DIR = Path(r"C:\Users\anshi\.gemini\antigravity\scratch\bta_assessment")
IMG_DIR = BASE_DIR / "data" / "extracted" / "Dataset" / "Train_Set"
SPLITS_DIR = BASE_DIR / "splits"
RESULTS_DIR = BASE_DIR / "results"
WEIGHTS_DIR = BASE_DIR / "weights" / "trocr-base-handwritten"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "microsoft/trocr-base-handwritten"


def main():
    with open(SPLITS_DIR / "val_split.csv", "r", encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))
    with open(SPLITS_DIR / "train_split.csv", "r", encoding="utf-8") as f:
        train_labels = {normalize_text(r["Text"]) for r in csv.DictReader(f)}
    with open(SPLITS_DIR / "lexicon_train.txt", "r", encoding="utf-8") as f:
        lexicon = [line.strip() for line in f if line.strip()]

    matcher = LexiconMatcher(lexicon)

    print(f"Loading {MODEL_ID} and saving local weights to {WEIGHTS_DIR}...")
    processor = TrOCRProcessor.from_pretrained(MODEL_ID)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID)
    processor.save_pretrained(WEIGHTS_DIR)
    model.save_pretrained(WEIGHTS_DIR)

    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    img_paths = [IMG_DIR / r["Images"] for r in val_rows]
    targets = [r["Text"] for r in val_rows]

    raw_preds = []
    t0 = time.perf_counter()
    batch_size = 16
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
            if outputs.scores:
                probs = [torch.softmax(s, dim=-1).max(dim=-1).values for s in outputs.scores]
                seq_confs = torch.stack(probs, dim=1).mean(dim=1).tolist()
            else:
                seq_confs = [1.0] * len(texts)
            for txt, c in zip(texts, seq_confs):
                raw_preds.append({"raw_text": txt, "conf": float(c)})
            if (i // batch_size) % 10 == 0:
                print(f"  Processed {min(i + batch_size, len(img_paths))}/{len(img_paths)}...", flush=True)

    dt = time.perf_counter() - t0
    print(f"Finished {len(img_paths)} images in {dt:.1f}s ({dt*1000/len(img_paths):.1f} ms/img)")

    # Save raw predictions
    records = []
    for r, pred in zip(val_rows, raw_preds):
        records.append(
            {
                "filename": r["Images"],
                "target": r["Text"],
                "raw_text": pred["raw_text"],
                "conf": round(pred["conf"], 4),
                "seen_in_train": normalize_text(r["Text"]) in train_labels,
            }
        )
    with open(RESULTS_DIR / "val710_raw.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    # Sweep post-processing strategies
    print("\n=== Full Validation Split (N = 710) Strategy Comparison ===")
    configs = [
        ("raw", dict(mode="raw")),
        ("naive_snap", dict(mode="naive_snap")),
        ("gated_t65_m3", dict(mode="gated", snap_threshold=65.0, margin_threshold=3.0, min_ocr_conf=0.35)),
        ("gated_t72_m4", dict(mode="gated", snap_threshold=72.0, margin_threshold=4.0, min_ocr_conf=0.35)),
        ("gated_t78_m5", dict(mode="gated", snap_threshold=78.0, margin_threshold=5.0, min_ocr_conf=0.35)),
    ]
    sweep_out = []
    for label, kw in configs:
        preds = [
            matcher.match(rec["raw_text"], ocr_conf=rec["conf"], **kw)
            for rec in records
        ]
        s = evaluate_predictions(preds, targets, lexicon)
        row = {
            "strategy": label,
            "exact_match_pct": round(s.exact_match * 100, 2),
            "mean_cer": round(s.mean_cer, 4),
            "abstain_pct": round(s.abstention_rate * 100, 2),
            "invalid_err_pct": round(s.invalid_misspelling_rate * 100, 2),
            "dangerous_err_pct": round(s.dangerous_confusion_rate * 100, 2),
            "clinical_risk": round(s.clinical_risk_score, 4),
        }
        sweep_out.append(row)
        print(
            f"  [{label:14s}] EM={row['exact_match_pct']:5.2f}% | CER={row['mean_cer']:.3f} | "
            f"Abst={row['abstain_pct']:5.2f}% | Invalid={row['invalid_err_pct']:5.2f}% | "
            f"Danger={row['dangerous_err_pct']:5.2f}% | Risk={row['clinical_risk']:.3f}"
        )

    # Seen vs Unseen (OOV) breakdown for raw and gated_t72_m4
    print("\n=== Seen vs Unseen (OOV) Breakdown ===")
    for seen_flag in [True, False]:
        sub = [rec for rec in records if rec["seen_in_train"] == seen_flag]
        sub_targets = [rec["target"] for rec in sub]
        for label, kw in [("raw", dict(mode="raw")), ("gated_t72_m4", dict(mode="gated", snap_threshold=72.0, margin_threshold=4.0, min_ocr_conf=0.35))]:
            sub_preds = [matcher.match(rec["raw_text"], ocr_conf=rec["conf"], **kw) for rec in sub]
            s = evaluate_predictions(sub_preds, sub_targets, lexicon)
            print(
                f"  seen={str(seen_flag):5s} (n={len(sub):3d}) [{label:12s}] "
                f"EM={s.exact_match*100:5.2f}% | CER={s.mean_cer:.3f} | Danger={s.dangerous_confusion_rate*100:5.2f}% | Risk={s.clinical_risk_score:.3f}"
            )

    with open(RESULTS_DIR / "val710_sweep.json", "w", encoding="utf-8") as f:
        json.dump(sweep_out, f, indent=2)


if __name__ == "__main__":
    main()
