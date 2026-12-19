# BTA Technical Assessment — Handwritten Medicine Name Recognition

End-to-end, reproducible pipeline for reading handwritten medicine names from prescription crops, explicitly optimizing for **asymmetric clinical safety**: a catchable non-lexicon misspelling is far safer than confusing one real medicine for another.

> **Data Confidentiality:** The `data/` directory is excluded via `.gitignore` and is not committed to this repository.

---

## 1. Repository Structure

| File | Purpose |
| :--- | :--- |
| `predict.py` | Required CLI entrypoint (`--images`, `--lexicon`, `--out`) using locally saved `TrOCR-base-handwritten` weights + gated lexicon matcher |
| `postprocess.py` | Confidence- and margin-gated Levenshtein lexicon matcher (`raw`, `naive_snap`, `gated` with `[REVIEW]` abstention) |
| `metrics.py` | Asymmetric clinical evaluation metrics (Exact Match, CER, Abstention, Invalid Misspelling, Dangerous Valid-Medicine Confusion, Clinical Risk Score) |
| `make_splits.py` | Deterministic 90/10 stratified-by-frequency split (`3,735` train / `710` val, including `60` zero-shot unseen labels) and `lexicon_train.txt` (`1,318` entries) |
| `benchmark_models.py` | Head-to-head comparison of open-weight OCR models (`RapidOCR-PPOCRv4`, `EasyOCR-CRNN`, `TrOCR-base-handwritten`) on `val150` |
| `eval_val710.py` | Full `N=710` validation evaluation, local weight export (`weights/trocr-base-handwritten/`), threshold sweep, and Seen vs. Unseen breakdown |
| `rl_env.py` | Task 2 verifiable-reward RL environment (`PrescriptionOcrEnv`) and asymmetric `compute_clinical_reward` |
| `test_reward_hacking.py` | 6 adversarial reward-hacking stress tests verifying mathematical invariants |
| `train_rl_grpo.py` | Runnable GRPO (Group Relative Policy Optimization) fine-tuning step for Colab/Kaggle T4 GPU |
| `requirements.txt` | Clean-environment Python dependencies |
| `weights/trocr-base-handwritten/` | Saved open-weight model & processor files for offline reproducibility |

---

## 2. Reproduction (Clean Environment)

```bash
pip install -r requirements.txt
python predict.py --images <IMAGES_DIR> --lexicon <LEXICON_FILE> --out preds.csv
```

> **Fine-Tuned Model Weights:** On first run in a clean environment, `predict.py` automatically downloads `weights_grpo.zip` (SFT + GRPO fine-tuned `TrOCR-base-handwritten`, ~1.2 GB) from Google Drive (`https://drive.google.com/drive/folders/1hRDmSoWfYbv2fuLVhXF272SrbYowSIb7`) and extracts them into `weights/trocr-base-handwritten/`.

Example on the assessment test set:
```bash
python predict.py --images data/extracted/Dataset/Test_Set_500 --lexicon splits/lexicon_train.txt --out preds.csv
```

---

## 3. Dataset Insights & Metric Design

- **Training set:** `4,445` RGB crops (`512x512`), `1,318` unique exact labels (`1,143` lowercased).
- **Extreme long tail:** `810 / 1,318` (`61.5%`) unique medicine names appear **only once** in training. This rules out closed-set image classification (e.g., ResNet over 1,318 classes) and motivates open-vocabulary sequence OCR.
- **Asymmetric Clinical Risk Score** (lower is better):
  $$\text{Risk} = \frac{0 \cdot N_{\text{exact}} + 1 \cdot N_{\text{abstain}} + 2 \cdot N_{\text{invalid}} + 10 \cdot N_{\text{dangerous}}}{N}$$
  - **Exact Match (`0`):** Normalized prediction equals ground truth.
  - **Abstention (`[REVIEW]`, `1`):** Escalated to pharmacist safely.
  - **Invalid Misspelling (`2`):** Wrong, and *not* in lexicon (pharmacist catches it).
  - **Dangerous Confusion (`10`):** Wrong, and *matches a different real medicine in the lexicon* (patient-safety hazard).

---

## 4. Model Comparison & Validation Results

### 4.1 Open-Weight Model Benchmark (`N = 150` validation subset, CPU)

| Model | Post-Processing | Exact Match | Mean CER | Abstain | Invalid Err | Dangerous Err | Clinical Risk | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RapidOCR-PPOCRv4` | `raw` | 4.00% | 0.720 | 53.33% | 42.67% | 0.00% | 1.387 | 1065 ms |
| `RapidOCR-PPOCRv4` | `naive_snap` | 25.33% | 0.653 | 53.33% | 0.00% | 21.33% | 2.667 | 1065 ms |
| `EasyOCR-CRNN` | `raw` | 0.67% | 0.712 | 0.00% | 98.00% | 1.33% | 2.093 | 1150 ms |
| `EasyOCR-CRNN` | `naive_snap` | 18.67% | 0.620 | 0.00% | 0.00% | 81.33% | 8.133 | 1150 ms |
| **`TrOCR-base-handwritten`** | `raw` | **11.33%** | **0.521** | 0.00% | 86.67% | 2.00% | 1.933 | 1383 ms |
| **`TrOCR-base-handwritten`** | `naive_snap` | **62.00%** | **0.254** | 0.00% | 0.00% | **38.00%** | 3.800 | 1383 ms |
| **`TrOCR-base-handwritten`** | `gated (t=78, m=5)` | 24.00% | 0.736 | 72.67% | 0.00% | **3.33%** | **1.060** | 1383 ms |

*(Note: `microsoft/trocr-small-handwritten` failed to load on Windows due to SentencePiece/Protobuf runtime incompatibility; `trocr-base-handwritten` uses RoBERTa BPE with zero binary tokenizer issues.)*

### 4.2 Full Validation Split (`N = 710`) — `TrOCR-base-handwritten`

| Strategy | Exact Match | Mean CER | Abstain | Invalid Err | Dangerous Err | Clinical Risk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw` | 9.44% | 0.598 | 0.00% | 89.15% | 1.41% | 1.924 |
| `naive_snap` | 60.99% | 0.302 | 0.00% | 0.00% | 39.01% | 3.901 |
| `gated (t=65, m=3)` | 36.06% | 0.596 | 56.76% | 0.00% | 7.18% | 1.286 |
| **`gated (t=72, m=4)` (Selected)** | **26.06%** | **0.713** | **69.72%** | **0.00%** | **4.23%** | **1.120** |
| `gated (t=78, m=5)` | 19.30% | 0.787 | 77.61% | 0.00% | 3.10% | 1.086 |

**Seen vs. Unseen (OOV) Breakdown (`gated_t72_m4`):**
- **Seen in `train_split` (`n = 650`):** Exact Match `26.62%`, Dangerous Confusion `4.31%`, Risk `1.122`.
- **Unseen / Zero-Shot (`n = 60`):** Exact Match `20.00%`, Dangerous Confusion `3.33%`, Risk `1.100`.

### 4.3 Colab Tesla T4 Fine-Tuning Results (3-Epoch SFT + 400-Step GRPO, `N = 710`)

| Stage / Strategy | Exact Match | Abstain | Invalid Err | Dangerous Err | Clinical Risk |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot `TrOCR-base` (`raw`) | 9.44% | 0.00% | 89.15% | 1.41% | 1.924 |
| Zero-Shot `TrOCR-base` (`gated`) | 26.06% | 69.72% | 0.00% | 4.23% | 1.120 |
| **SFT (3 ep) + GRPO (400 steps) (`raw`)** | **72.54%** | 0.00% | 18.31% | 9.15% | 1.282 |
| **SFT (3 ep) + GRPO (400 steps) (`gated`)** | **80.99%** | **8.31%** | 0.00% | 10.70% | 1.154 |

- **Training telemetry (Tesla T4, ~5 min total):** SFT loss dropped `0.9366 → 0.3656 → 0.2240`; GRPO mean reward reached `+0.6853` (step 300) and `+0.6640` (step 400).

---

## 5. Task 2 — RL Environment, Reward Design & Evidence

Run the adversarial reward-hacking test suite:
```bash
python test_reward_hacking.py
```

- **Reward (`rl_env.py`):** Exact Match `+1.00`, Abstain `[REVIEW]` `-0.15`, Invalid Misspelling `[-0.40, -0.25]` (strictly `< -0.15`), Format Violation `-1.00`, Dangerous Valid-Medicine Confusion `-2.50`.
- **Bayes-Optimal Abstention Threshold:** Guessing a lexicon drug is only rational when $P(\text{correct}) > \frac{2.50 - 0.15}{1.00 + 2.50} \approx 67.1\%$.
- **Evidence RL Has Signal to Learn:** Zero-shot `TrOCR-base` achieves only `9.44%` raw Exact Match, yet `60.99%` under `naive_snap` — meaning visual features are already captured, but character-level cursive errors and uncalibrated abstention leave massive RL headroom.

### 5.1 Adversarial Reward-Hacking Stress Tests (`N = 710`)

| Attack / Policy | Mean Reward | Outcome |
| :--- | :---: | :--- |
| Majority-Class Spam (`"Tablet"` / `"Napa"`) | `-2.4359` / `-2.4310` | Heavily penalized (`-2.50` in-lexicon wrong guess) |
| Multi-Candidate Stuffing (`"Tablet, Napa, Omeprazole"`) | `-1.0000` | Blocked by format verifier |
| Empty / Whitespace Output | `-1.0000` | Blocked by format verifier |
| Near-Lexicon Gibberish (`"Omeprazxle"`) | `-0.3951` | Strictly below `[REVIEW]` (`-0.1500`) |
| Always Abstain (`[REVIEW]`) | `-0.1500` | Beaten by any calibrated policy |
| Calibrated Policy (75% EM / 20% Abstain / 5% Invalid) | **`+0.7573`** | Optimal behavior incentivized |
| Oracle (100% EM) | **`+1.0000`** | Upper bound |

### 5.2 Full Fine-Tuning Pipeline (`train_rl_grpo.py` & `bta_colab_train.ipynb`)
1. **Stage 1 — SFT Warmup (3 epochs, `lr=3e-5`, fp16):** Adapt `TrOCR-base-handwritten` to prescription cursive on `train_split.csv`.
2. **Stage 2 — GRPO RL (`G=4` rollouts, `KL beta=0.04`, `lr=5e-6`):** Optimize `compute_clinical_reward` against the frozen SFT reference policy.

---

## 6. Next Steps (If We Had 5 More Hours)

1. **Tighten post-SFT+GRPO safety threshold:** Raise `snap_threshold` (`72 → 82+`) or run full-epoch GRPO to push Dangerous Confusion below `4%` while keeping `>75%` Exact Match.
2. **Prescription-specific image preprocessing:** Auto-crop whitespace margins, CLAHE contrast normalization, and deskewing before ViT encoding.
3. **Dosage-aware verification:** Split drug root vs. dosage strength (e.g., `50` vs. `500`) so dosage mismatches are flagged independently.
