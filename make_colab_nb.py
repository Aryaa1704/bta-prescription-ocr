import json
from pathlib import Path

OUT_NB = Path(r"C:\Users\anshi\.gemini\antigravity\scratch\bta_assessment\bta_colab_train.ipynb")


def md_cell(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def code_cell(code):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


cells = [
    md_cell(
        "# BTA Technical Assessment — Colab T4 SFT + GRPO Fine-Tuning\n"
        "Before running: **Runtime → Change runtime type → T4 GPU → Save**."
    ),
    code_cell(
        "!pip install -q gdown transformers accelerate torch pillow\n"
        "import torch\n"
        "print('CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
    ),
    code_cell(
        "# 1. Download & extract dataset directly in Colab\n"
        "import gdown, zipfile\n"
        "from pathlib import Path\n\n"
        "Path('data').mkdir(exist_ok=True)\n"
        "if not Path('data/dataset.zip').exists():\n"
        "    gdown.download(id='1xwg89Djbd6pVpwXZvYLmEBImqAB_Vqg0', output='data/dataset.zip', quiet=False)\n"
        "if not Path('data/extracted').exists():\n"
        "    with zipfile.ZipFile('data/dataset.zip', 'r') as zf:\n"
        "        zf.extractall('data/extracted')\n"
        "print('Dataset ready.')"
    ),
    code_cell(
        "# 2. Create deterministic 90/10 validation split (seed=42) & lexicon_train.txt\n"
        "import csv, random\n"
        "from collections import Counter, defaultdict\n"
        "from pathlib import Path\n\n"
        "DATASET_DIR = Path('data/extracted/Dataset')\n"
        "with open(DATASET_DIR / 'Train_Label.csv', 'r', encoding='utf-8-sig') as f:\n"
        "    rows = [{'Images': r['Images'].strip(), 'Text': r['Text'].strip()} for r in csv.DictReader(f)]\n\n"
        "counts = Counter(r['Text'] for r in rows)\n"
        "rng = random.Random(42)\n"
        "by_label = defaultdict(list)\n"
        "for r in rows:\n"
        "    by_label[r['Text']].append(r)\n\n"
        "train_split, val_split = [], []\n"
        "for label, items in sorted(by_label.items()):\n"
        "    rng.shuffle(items)\n"
        "    if len(items) == 1:\n"
        "        (val_split if rng.random() < 0.10 else train_split).extend(items)\n"
        "    else:\n"
        "        n_val = max(1, round(len(items) * 0.10))\n"
        "        val_split.extend(items[:n_val])\n"
        "        train_split.extend(items[n_val:])\n\n"
        "rng.shuffle(train_split)\n"
        "rng.shuffle(val_split)\n"
        "lexicon = sorted(counts.keys(), key=str.lower)\n"
        "Path('lexicon_train.txt').write_text('\\n'.join(lexicon) + '\\n', encoding='utf-8')\n"
        "print(f'Train: {len(train_split)} | Val: {len(val_split)} | Lexicon: {len(lexicon)}')"
    ),
    code_cell(
        "# 3. Clinical-Safety Metrics, Lexicon Gating & RL Reward\n"
        "import re\n\n"
        "def normalize_text(s):\n"
        "    return ' '.join((s or '').strip().lower().split())\n\n"
        "def levenshtein(a, b):\n"
        "    if a == b: return 0\n"
        "    if not a: return len(b)\n"
        "    if not b: return len(a)\n"
        "    prev = list(range(len(b) + 1))\n"
        "    for i, ca in enumerate(a, 1):\n"
        "        curr = [i]\n"
        "        for j, cb in enumerate(b, 1):\n"
        "            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1)))\n"
        "        prev = curr\n"
        "    return prev[-1]\n\n"
        "lex_norm_to_canon = {}\n"
        "for item in lexicon:\n"
        "    c = ' '.join(item.split())\n"
        "    if c.lower() not in lex_norm_to_canon:\n"
        "        lex_norm_to_canon[c.lower()] = c\n"
        "lex_norms = list(lex_norm_to_canon.keys())\n"
        "lex_set = set(lex_norms)\n\n"
        "def gated_match(raw_text, conf=1.0, snap_t=72.0, margin_t=4.0, min_conf=0.35):\n"
        "    q = normalize_text(raw_text)\n"
        "    if not q or conf < min_conf:\n"
        "        return '[REVIEW]'\n"
        "    if q in lex_norm_to_canon:\n"
        "        return lex_norm_to_canon[q]\n"
        "    scored = sorted(((lex_norm_to_canon[n], 100.0*(1 - levenshtein(q, n)/max(len(q), len(n)))) for n in lex_norms), key=lambda x: x[1], reverse=True)\n"
        "    best_c, best_s = scored[0]\n"
        "    sec_s = scored[1][1] if len(scored) > 1 else 0.0\n"
        "    return best_c if (best_s >= snap_t and (best_s - sec_s) >= margin_t) else '[REVIEW]'\n\n"
        "def compute_reward(pred_raw, gt_raw):\n"
        "    raw = (pred_raw or '').strip()\n"
        "    gt = normalize_text(gt_raw)\n"
        "    if raw.upper() == '[REVIEW]': return -0.15\n"
        "    pred = normalize_text(raw)\n"
        "    if not pred or len(raw) > 64: return -1.00\n"
        "    if pred == gt: return 1.00\n"
        "    if pred in lex_set: return -2.50\n"
        "    cer = levenshtein(pred, gt) / max(1, len(gt))\n"
        "    return -0.40 + 0.15 * max(0.0, 1.0 - cer)\n\n"
        "def eval_preds(preds, targets):\n"
        "    em = abst = inv = dang = 0\n"
        "    for p_raw, t_raw in zip(preds, targets):\n"
        "        p, t = normalize_text(p_raw), normalize_text(t_raw)\n"
        "        if p == '[review]' or not p: abst += 1\n"
        "        elif p == t: em += 1\n"
        "        elif p in lex_set: dang += 1\n"
        "        else: inv += 1\n"
        "    n = len(targets)\n"
        "    risk = (abst + 2*inv + 10*dang) / n\n"
        "    return {'EM%': round(em/n*100, 2), 'Abstain%': round(abst/n*100, 2), 'Invalid%': round(inv/n*100, 2), 'Danger%': round(dang/n*100, 2), 'Risk': round(risk, 3)}"
    ),
    code_cell(
        "# 4. SFT Warmup (3 epochs on T4 GPU, ~6-8 mins)\n"
        "from PIL import Image\n"
        "from torch.utils.data import Dataset, DataLoader\n"
        "from transformers import TrOCRProcessor, VisionEncoderDecoderModel\n\n"
        "MODEL_ID = 'microsoft/trocr-base-handwritten'\n"
        "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
        "processor = TrOCRProcessor.from_pretrained(MODEL_ID)\n"
        "model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID).to(device)\n"
        "model.config.decoder_start_token_id = processor.tokenizer.cls_token_id\n"
        "model.config.pad_token_id = processor.tokenizer.pad_token_id\n\n"
        "class PrescriptionDataset(Dataset):\n"
        "    def __init__(self, rows, img_dir):\n"
        "        self.rows = rows\n"
        "        self.img_dir = img_dir\n"
        "    def __len__(self): return len(self.rows)\n"
        "    def __getitem__(self, idx):\n"
        "        r = self.rows[idx]\n"
        "        img = Image.open(self.img_dir / r['Images']).convert('RGB')\n"
        "        pv = processor(images=img, return_tensors='pt').pixel_values.squeeze(0)\n"
        "        labels = processor.tokenizer(r['Text'], padding='max_length', max_length=24, truncation=True).input_ids\n"
        "        labels = [l if l != processor.tokenizer.pad_token_id else -100 for l in labels]\n"
        "        return pv, torch.tensor(labels, dtype=torch.long)\n\n"
        "train_ds = PrescriptionDataset(train_split, DATASET_DIR / 'Train_Set')\n"
        "train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2)\n"
        "optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)\n"
        "scaler = torch.amp.GradScaler('cuda', enabled=(device=='cuda'))\n\n"
        "for epoch in range(3):\n"
        "    model.train()\n"
        "    total_loss = 0.0\n"
        "    for step, (pv, labels) in enumerate(train_loader):\n"
        "        pv, labels = pv.to(device), labels.to(device)\n"
        "        optimizer.zero_grad()\n"
        "        with torch.amp.autocast('cuda', enabled=(device=='cuda')):\n"
        "            loss = model(pixel_values=pv, labels=labels).loss\n"
        "        scaler.scale(loss).backward()\n"
        "        scaler.step(optimizer)\n"
        "        scaler.update()\n"
        "        total_loss += loss.item()\n"
        "    print(f'Epoch {epoch+1}/3 | Train Loss: {total_loss/len(train_loader):.4f}')\n\n"
        "Path('weights_sft').mkdir(exist_ok=True)\n"
        "processor.save_pretrained('weights_sft')\n"
        "model.save_pretrained('weights_sft')\n"
        "print('Saved SFT weights to weights_sft/')"
    ),
    code_cell(
        "# 5. GRPO RL Fine-Tuning (Asymmetric Clinical-Safety Reward)\n"
        "import copy\n"
        "ref_model = copy.deepcopy(model).eval()\n"
        "for p in ref_model.parameters(): p.requires_grad = False\n\n"
        "rl_opt = torch.optim.AdamW(model.parameters(), lr=5e-6)\n"
        "GROUP_SIZE = 4\n"
        "KL_BETA = 0.04\n\n"
        "def seq_logprobs(m, pv, seqs):\n"
        "    out = m(pixel_values=pv, decoder_input_ids=seqs[:, :-1])\n"
        "    lp = torch.log_softmax(out.logits, dim=-1).gather(-1, seqs[:, 1:].unsqueeze(-1)).squeeze(-1)\n"
        "    mask = (seqs[:, 1:] != processor.tokenizer.pad_token_id).float()\n"
        "    return (lp * mask).sum(-1)\n\n"
        "rl_rewards = []\n"
        "for idx, r in enumerate(train_split[:400]):  # 400-step GRPO pass (~5 mins on T4)\n"
        "    img = Image.open(DATASET_DIR / 'Train_Set' / r['Images']).convert('RGB')\n"
        "    pv = processor(images=img, return_tensors='pt').pixel_values.to(device).repeat(GROUP_SIZE, 1, 1, 1)\n"
        "    model.eval()\n"
        "    with torch.no_grad():\n"
        "        seqs = model.generate(pv, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=24)\n"
        "        ref_lp = seq_logprobs(ref_model, pv, seqs)\n"
        "    texts = processor.batch_decode(seqs, skip_special_tokens=True)\n"
        "    rewards = torch.tensor([compute_reward(t, r['Text']) for t in texts], dtype=torch.float32, device=device)\n"
        "    rl_rewards.append(rewards.mean().item())\n"
        "    if rewards.std() > 1e-6:\n"
        "        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)\n"
        "        model.train()\n"
        "        pol_lp = seq_logprobs(model, pv, seqs)\n"
        "        loss = -(adv.detach() * pol_lp).mean() + KL_BETA * (pol_lp - ref_lp).mean()\n"
        "        rl_opt.zero_grad(); loss.backward(); rl_opt.step()\n"
        "    if (idx + 1) % 100 == 0:\n"
        "        print(f'GRPO step {idx+1}/400 | Mean Reward (last 100): {sum(rl_rewards[-100:])/100:+.4f}')\n\n"
        "Path('weights_grpo').mkdir(exist_ok=True)\n"
        "processor.save_pretrained('weights_grpo')\n"
        "model.save_pretrained('weights_grpo')\n"
        "print('Saved SFT+GRPO weights to weights_grpo/')"
    ),
    code_cell(
        "# 6. Evaluate on Val (N=710) & Generate Test preds.csv\n"
        "def run_infer(rows, img_dir):\n"
        "    model.eval()\n"
        "    raw_out = []\n"
        "    with torch.no_grad():\n"
        "        for i in range(0, len(rows), 32):\n"
        "            b = rows[i:i+32]\n"
        "            imgs = [Image.open(img_dir / r['Images']).convert('RGB') for r in b]\n"
        "            pv = processor(images=imgs, return_tensors='pt').pixel_values.to(device)\n"
        "            out = model.generate(pv, max_new_tokens=24, return_dict_in_generate=True, output_scores=True)\n"
        "            txts = processor.batch_decode(out.sequences, skip_special_tokens=True)\n"
        "            probs = [torch.softmax(s, dim=-1).max(-1).values for s in out.scores]\n"
        "            confs = torch.stack(probs, dim=1).mean(dim=1).tolist() if probs else [1.0]*len(txts)\n"
        "            raw_out.extend(zip(txts, confs))\n"
        "    return raw_out\n\n"
        "val_raw = run_infer(val_split, DATASET_DIR / 'Train_Set')\n"
        "val_targets = [r['Text'] for r in val_split]\n"
        "print('Val RAW:', eval_preds([t for t, _ in val_raw], val_targets))\n"
        "print('Val GATED:', eval_preds([gated_match(t, c) for t, c in val_raw], val_targets))\n\n"
        "# Test predictions\n"
        "test_files = sorted([p for p in (DATASET_DIR / 'Test_Set_500').iterdir() if p.suffix.lower() in {'.jpg', '.png', '.jpeg'}], key=lambda p: p.name)\n"
        "test_rows = [{'Images': p.name} for p in test_files]\n"
        "test_raw = run_infer(test_rows, DATASET_DIR / 'Test_Set_500')\n"
        "with open('preds_colab.csv', 'w', newline='', encoding='utf-8') as f:\n"
        "    w = csv.writer(f)\n"
        "    w.writerow(['filename', 'prediction'])\n"
        "    for r, (t, c) in zip(test_rows, test_raw):\n"
        "        w.writerow([r['Images'], gated_match(t, c)])\n"
        "print('Wrote preds_colab.csv:', len(test_rows), 'rows')"
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Created Colab notebook: {OUT_NB}")
