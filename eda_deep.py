import csv
from pathlib import Path
from collections import Counter
import platform

EXTRACT_DIR = Path(r"C:\Users\anshi\.gemini\antigravity\scratch\bta_assessment\data\extracted\Dataset")

for csv_name in ["Train_Label.csv", "Test_Label_500.csv"]:
    p = EXTRACT_DIR / csv_name
    print(f"\n=== {csv_name} ===")
    with open(p, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        rows = list(reader)
    print(f"Total rows (incl header): {len(rows)}")
    for r in rows[:8]:
        print(" ", r)
    if len(rows) > 1:
        cols = len(rows[0])
        if cols >= 2:
            vals = [r[1].strip() for r in rows[1:] if len(r) >= 2]
            non_empty = [v for v in vals if v]
            print(f"Non-empty col[1] count: {len(non_empty)} / {len(rows)-1}")
            c = Counter(non_empty)
            print(f"Unique labels: {len(c)}")
            print(f"Top 10: {c.most_common(10)}")
            print(f"Bottom 10: {c.most_common()[-10:]}")

train_imgs = list((EXTRACT_DIR / "Train_Set").glob("*"))
test_imgs = list((EXTRACT_DIR / "Test_Set_500").glob("*"))
print(f"\nTrain images on disk: {len(train_imgs)}, Test images on disk: {len(test_imgs)}")

# Check image sizes (sample 200)
try:
    from PIL import Image
    sizes = Counter()
    modes = Counter()
    for img_p in train_imgs[:200]:
        with Image.open(img_p) as im:
            sizes[im.size] += 1
            modes[im.mode] += 1
    print("Sample 200 train image modes:", modes)
    print("Sample 200 train image top 5 sizes:", sizes.most_common(5))
except Exception as e:
    print("PIL check error:", e)

print("\n=== Environment Check ===")
print("Python:", platform.python_version())
for pkg in ["torch", "torchvision", "transformers", "timm", "easyocr", "paddleocr", "cv2", "rapidfuzz", "sklearn", "albumentations"]:
    try:
        m = __import__(pkg)
        ver = getattr(m, "__version__", "installed")
        extra = ""
        if pkg == "torch":
            extra = f" | cuda={m.cuda.is_available()}"
            if m.cuda.is_available():
                extra += f" ({m.cuda.get_device_name(0)})"
        print(f"  {pkg}: {ver}{extra}")
    except ImportError:
        print(f"  {pkg}: NOT installed")
