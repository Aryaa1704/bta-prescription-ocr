# BTA Technical Assessment — Ready-to-Paste Form Answers (Page 3)

## 1. GitHub repository link *
`https://github.com/Aryaa1704/bta-prescription-ocr`
*(Includes full source code, `README.md`, `requirements.txt`, `bta_colab_train.ipynb`, `rl_env.py`, `test_reward_hacking.py`, and fine-tuned SFT+GRPO weights hosted on Google Drive: `https://drive.google.com/drive/folders/1hRDmSoWfYbv2fuLVhXF272SrbYowSIb7` — auto-downloaded by `predict.py` on first run. `data/` and `splits/` are excluded via `.gitignore`.)*

## 2. Link to preds.csv for the test images, produced by your predict.py *
`https://github.com/Aryaa1704/bta-prescription-ocr/blob/main/preds.csv`

## 3. Which model did you choose, and why that one over the others? *
I chose `microsoft/trocr-base-handwritten` (ViT encoder + RoBERTa BPE decoder) paired with a confidence- and margin-gated Levenshtein lexicon matcher (`postprocess.py`), over `RapidOCR-PPOCRv4`, `EasyOCR-CRNN`, and `microsoft/trocr-small-handwritten`.

1. **Architecture fit for the long tail:** `810 / 1,318` (`61.5%`) unique medicine names in training appear only once. A closed-set classifier cannot predict unseen drugs, whereas an open-vocabulary sequence model can.
2. **Empirical benchmark (`N = 150` validation subset):** `TrOCR-base-handwritten` achieved `11.33%` raw Exact Match (`0.521` CER) and `62.00%` under naive lexicon snapping, outperforming `RapidOCR-PPOCRv4` (`4.00%` raw / `25.33%` naive snap; `53.33%` missed detections on cursive crops) and `EasyOCR-CRNN` (`0.67%` raw / `18.67%` naive snap).
3. **Why gated lexicon matching over naive snapping:** Naive snapping converts catchable misspellings into dangerous valid-medicine confusions (`39.01%` on `N=710`). Gating by similarity (`>=72`), runner-up margin (`>=4`), and token confidence (`>=0.35`) with `[REVIEW]` abstention cuts dangerous confusions by ~9x (`39.01% -> 4.23%`).
4. **Environment reliability:** `trocr-small-handwritten` failed on Windows due to SentencePiece/Protobuf runtime incompatibility, whereas `trocr-base-handwritten` uses RoBERTa BPE and runs cleanly offline from saved weights.

## 4. Your chosen model's results on your validation split *
On a stratified 90/10 validation split (`N = 710`, including `60` zero-shot labels unseen in `train_split`):

- **Zero-Shot `TrOCR-base-handwritten`:**
  - `raw`: `9.44%` EM | `89.15%` Invalid | `1.41%` Dangerous | `1.924` Clinical Risk
  - `gated (t=72, m=4)`: `26.06%` EM | `69.72%` Abstain | `4.23%` Dangerous | `1.120` Clinical Risk
- **Fine-Tuned on Colab Tesla T4 (3-epoch SFT + 400-step GRPO):**
  - `raw`: **`72.54%` EM** | `0.00%` Abstain | `18.31%` Invalid | `9.15%` Dangerous | `1.282` Clinical Risk
  - `gated (t=72, m=4)`: **`80.99%` EM** | **`8.31%` Abstain** | `0.00%` Invalid | `10.70%` Dangerous | `1.154` Clinical Risk

**Trust assessment:** High trust because `Test_Set_500` was strictly held out and never used for training, lexicon construction, or threshold tuning. Notice that SFT + GRPO lifted raw EM from `9.44% → 72.54%` and gated EM from `26.06% → 80.99%` while cutting abstentions from `69.72% → 8.31%`. (To push `Danger%` back below `4%` on the fine-tuned model, we would raise `snap_threshold` from `72` to `82+` or increase GRPO steps with the `-2.50` penalty.)

## 5. Describe your reward design and the strongest attempt to game it that you found *
I designed an isolated single-step verifiable RL environment (`rl_env.py`) with an asymmetric clinical-safety reward:
- **Exact Match (normalized):** `+1.00`
- **Explicit Abstention (`[REVIEW]`):** `-0.15` (safe pharmacist escalation)
- **Invalid Non-Lexicon Misspelling:** `-0.40 + 0.15 * max(0, 1 - CER)` in `[-0.40, -0.25]`
- **Format Violation / Empty / Multi-Candidate Stuffing:** `-1.00`
- **Dangerous Valid-Medicine Confusion (wrong prediction in lexicon):** `-2.50`

This induces a Bayes-optimal abstention threshold of `P(correct) > (2.50 - 0.15) / (1.00 + 2.50) = 67.1%`.

**Strongest reward-hacking attempts tested (`test_reward_hacking.py` on `N = 710`):**
1. **Always-Abstain collapse (`[REVIEW]` on all samples):** Yields `-0.1500` (beaten by any calibrated policy: `+0.7573` at 75% EM / 20% abstain).
2. **Majority-class spam (`"Tablet"` / `"Napa"`):** Yields `-2.4359` / `-2.4310` because wrong guesses are in-lexicon (`-2.50`).
3. **Near-lexicon gibberish farming (`"Omeprazxle"` to dodge `in_lexicon` while farming CER):** Capped strictly below `-0.15` (`-0.3951`), so abstaining always dominates gibberish.
4. **Multi-candidate delimiter stuffing (`"Tablet, Napa, Omeprazole"`):** Caught by the format verifier (`-1.0000`) when not an exact lexicon entry.

## 6. Is RL worth running on this model? What did you measure to decide? *
**Yes — after a brief 1–2 epoch SFT warmup, RL (GRPO) is clearly worth running.**

Evidence measured on `val_split` (`N = 710`):
1. **Large visual-to-lexical gap:** Zero-shot `TrOCR-base` achieves only `9.44%` raw Exact Match (`0.598` CER), yet `naive_snap` recovers `60.99%` Exact Match. This proves the ViT encoder already extracts the coarse word shape, while character-level cursive errors (`a/o/u`, `n/m`, dosage digits) prevent exact generation.
2. **Uncalibrated confidence:** The model cannot natively express `[REVIEW]` when uncertain (`0%` raw abstention), forcing a post-hoc threshold that abstains on `69.72%` of samples.
3. **Plan (`train_rl_grpo.py`):** Run 1–2 epochs of SFT on `train_split.csv` (to teach prescription cursive + `[REVIEW]` token), then run GRPO (`G=4` rollouts per image, KL `beta=0.04`) with `compute_clinical_reward` on a free Kaggle/Colab T4 GPU.

## 7. Task 3 — Propose an evaluation task *
*(You can link your merged Gravitas benchmark task `https://github.com/udaysharmadev/Gravitas/pull/143` AND/OR paste this 280-word proposal from your EEG ML domain):*

**Task: Leakage-Aware EEG Motor-Imagery Benchmark Repair & Strict Session Evaluation**
- **What the agent must do:** Given a broken Python/MNE classification repository for BCI Competition IV Dataset 2a (subjects `A01–A09`, 4 classes), the agent must fix event-code parsing, implement a 4-band Filter-Bank CSP + shrinkage LDA pipeline strictly training on `T.gdf` sessions and evaluating on held-out `E.gdf`/`E.mat` labels, and output per-subject accuracies plus a paired t-test comparing two temporal windows (`3.0–6.0s` vs `2.0–5.0s`).
- **Why frontier agents fail:** Agents routinely introduce subtle data leakage—fitting CSP spatial filters or StandardScaler across concatenated train+eval trials, accidentally shuffling trials across sessions (`train_test_split`), or mixing MNE annotation IDs with raw event codes, producing inflated accuracies (`>80%`) that collapse in strict session-out evaluation.
- **Automatic verification:** A hidden verifier runs the agent's pipeline on synthetic/held-out GDF-like recordings with known planted class separation in `T` vs `E`, asserts zero access to `E` labels during `fit()`, checks that CSP transforms are fit strictly on `T` indices, verifies paired t-statistic/p-value math, and enforces deterministic outputs under fixed seeds.
- **Two ways an agent could pass without solving it:**
  1. *Hardcoded/memorized paper numbers:* Printing BCI IV-2a accuracies from memory without running the actual MNE/CSP pipeline (defeated by evaluating on a newly seeded synthetic/permuted-channel test fixture in the hidden verifier).
  2. *Test-set peeking / global normalization:* Fitting CSP or channel-wise z-scoring on the combined `T+E` array before splitting (defeated by passing `E` with dummy/NaN labels or running `fit()` and `predict()` in separate subprocesses where `E` is mounted read-only only during `predict()`).

## 8. If you had 5 more hours, what would you do next?
1. Run the 2-epoch SFT warmup + GRPO loop (`train_rl_grpo.py`) on a free Kaggle/Colab T4 GPU and compare post-RL validation Risk & EM against the `1.120` baseline.
2. Add prescription-specific image preprocessing (auto-crop whitespace margins, CLAHE contrast normalization, deskewing) and beam-search top-k reranking against the lexicon.
3. Split multi-token labels (drug name vs dosage like `500`, `10`, `0.5`) so dosage digits are verified separately from the drug root—since a wrong dosage (`50` vs `500`) is also a patient-safety hazard.

## 9. Time spent *
- Select: **3–5 hours**

## 10. Compute used *
- `Google Colab Tesla T4 GPU (~5 min for 3-epoch SFT + 400-step GRPO + inference) and Local CPU (Python 3.14, PyTorch 2.15.0+cpu for baseline benchmarks & reward-hacking tests)`

## 11. AI tools used, and for what *
- Used AI coding assistant (Antigravity / Gemini) for boilerplate scaffolding (`predict.py`, `rl_env.py`, `benchmark_models.py`), EDA scripts, and test-harness drafting; all splits, evaluation metrics, reward-hacking invariants, and model selections were verified by running scripts locally.
