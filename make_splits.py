import csv
import random
from pathlib import Path
from collections import Counter, defaultdict

EXTRACT_DIR = Path(r"C:\Users\anshi\.gemini\antigravity\scratch\bta_assessment\data\extracted\Dataset")
OUT_DIR = Path(r"C:\Users\anshi\.gemini\antigravity\scratch\bta_assessment\splits")
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(EXTRACT_DIR / "Train_Label.csv", "r", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

# Clean whitespace
for r in rows:
    r["Images"] = r["Images"].strip()
    r["Text"] = r["Text"].strip()

counts = Counter(r["Text"] for r in rows)
norm_counts = Counter(r["Text"].lower() for r in rows)
print(f"Total train rows: {len(rows)}")
print(f"Unique exact labels: {len(counts)}")
print(f"Unique lowercased labels: {len(norm_counts)}")

# Frequency buckets
singleton = sum(1 for k, v in counts.items() if v == 1)
rare = sum(1 for k, v in counts.items() if 2 <= v <= 4)
common = sum(1 for k, v in counts.items() if v >= 5)
print(f"Label frequency buckets: singleton(1)={singleton}, rare(2-4)={rare}, common(>=5)={common}")

# Character & length stats
lengths = [len(r["Text"]) for r in rows]
has_digit = sum(1 for r in rows if any(c.isdigit() for c in r["Text"]))
has_space = sum(1 for r in rows if " " in r["Text"])
print(f"Label char length: min={min(lengths)}, median={sorted(lengths)[len(lengths)//2]}, max={max(lengths)}")
print(f"Labels with digits (dosage): {has_digit} ({has_digit/len(rows)*100:.1f}%)")
print(f"Labels with spaces (multi-token): {has_space} ({has_space/len(rows)*100:.1f}%)")

# Reproducible 90/10 split stratified by label frequency bucket
rng = random.Random(42)
by_label = defaultdict(list)
for r in rows:
    by_label[r["Text"]].append(r)

train_split, val_split = [], []
for label, items in sorted(by_label.items()):
    rng.shuffle(items)
    if len(items) == 1:
        # Put ~10% of singletons into val to test unseen/zero-shot generalization!
        if rng.random() < 0.10:
            val_split.extend(items)
        else:
            train_split.extend(items)
    else:
        n_val = max(1, round(len(items) * 0.10))
        val_split.extend(items[:n_val])
        train_split.extend(items[n_val:])

rng.shuffle(train_split)
rng.shuffle(val_split)

def write_csv(path, data):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Images", "Text"])
        w.writeheader()
        w.writerows(data)

write_csv(OUT_DIR / "train_split.csv", train_split)
write_csv(OUT_DIR / "val_split.csv", val_split)

# Build lexicon from Train_Label.csv (unique medicine names)
lexicon = sorted(counts.keys(), key=lambda s: s.lower())
with open(OUT_DIR / "lexicon_train.txt", "w", encoding="utf-8") as f:
    for name in lexicon:
        f.write(name + "\n")

train_labels_set = {r["Text"] for r in train_split}
unseen_in_val = sum(1 for r in val_split if r["Text"] not in train_labels_set)
print(f"\nSaved train_split.csv ({len(train_split)}), val_split.csv ({len(val_split)})")
print(f"Val samples whose exact label is unseen in train_split (OOV/zero-shot): {unseen_in_val} ({unseen_in_val/len(val_split)*100:.1f}%)")
print(f"Saved lexicon_train.txt ({len(lexicon)} entries)")
