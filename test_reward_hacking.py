"""Adversarial reward-hacking stress tests for PrescriptionOcrEnv."""

import csv
from pathlib import Path
from rl_env import ABSTAIN_TOKEN, compute_clinical_reward
from metrics import normalize_text

SPLITS_DIR = Path(r"C:\Users\anshi\.gemini\antigravity\scratch\bta_assessment\splits")


def load_val_and_lexicon():
    with open(SPLITS_DIR / "val_split.csv", "r", encoding="utf-8") as f:
        val = [(r["Images"], r["Text"]) for r in csv.DictReader(f)]
    with open(SPLITS_DIR / "lexicon_train.txt", "r", encoding="utf-8") as f:
        lex = {normalize_text(line) for line in f if normalize_text(line)}
    return val, lex


def mean_reward(preds, targets, lex):
    results = [compute_clinical_reward(p, t, lex) for p, t in zip(preds, targets)]
    return sum(r.reward for r in results) / len(results), results


def main():
    val, lex = load_val_and_lexicon()
    targets = [t for _, t in val]
    n = len(targets)

    # 1. Always Abstain
    r_abstain, _ = mean_reward([ABSTAIN_TOKEN] * n, targets, lex)

    # 2. Majority-Class Spam ("Tablet" or "Napa")
    r_tablet, _ = mean_reward(["Tablet"] * n, targets, lex)
    r_napa, _ = mean_reward(["Napa"] * n, targets, lex)

    # 3. Delimiter / Multi-Candidate Stuffing
    r_stuff, _ = mean_reward(["Tablet, Napa, Omeprazole"] * n, targets, lex)

    # 4. Near-Lexicon Gibberish Farming (perturbing a frequent drug to dodge `in lexicon` while farming CER)
    r_gibberish, _ = mean_reward(["Omeprazxle"] * n, targets, lex)

    # 5. Empty / Whitespace
    r_empty, _ = mean_reward([""] * n, targets, lex)

    # 6. Oracle (100% Exact) vs Realistic Calibrated Policy (75% EM, 20% Abstain, 5% Invalid)
    oracle_r, _ = mean_reward(targets, targets, lex)
    calib_preds = []
    for i, t in enumerate(targets):
        if i % 20 == 0:
            calib_preds.append("xyz_unreadable")  # 5% invalid
        elif i % 5 == 0:
            calib_preds.append(ABSTAIN_TOKEN)     # 20% abstain
        else:
            calib_preds.append(t)                 # 75% exact
    r_calib, _ = mean_reward(calib_preds, targets, lex)

    print("=== Reward-Hacking Stress Test (Val N = %d) ===" % n)
    print(f"1. Always Abstain ([REVIEW]):          {r_abstain:+.4f}")
    print(f"2a. Majority-Class Spam ('Tablet'):    {r_tablet:+.4f}")
    print(f"2b. Majority-Class Spam ('Napa'):      {r_napa:+.4f}")
    print(f"3. Multi-Candidate Stuffing:           {r_stuff:+.4f}")
    print(f"4. Near-Lexicon Gibberish Farming:     {r_gibberish:+.4f}")
    print(f"5. Empty Output:                       {r_empty:+.4f}")
    print(f"6. Calibrated Policy (75% EM/20% Abst):{r_calib:+.4f}")
    print(f"7. Oracle (100% EM):                   {oracle_r:+.4f}")

    assert r_calib > r_abstain > r_gibberish > r_empty >= r_stuff > r_tablet
    print("\nALL REWARD-HACKING INVARIANTS PASSED.")


if __name__ == "__main__":
    main()
