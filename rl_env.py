"""
RL Environment and Clinical-Safety Reward Function for Handwritten Prescription OCR.

Designed for verifiable-reward RL (e.g., GRPO / PPO) on open-weight vision-language
or sequence-to-sequence OCR models.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple
import re

from metrics import levenshtein, normalize_text

ABSTAIN_TOKEN = "[REVIEW]"
MAX_PRED_CHARS = 64
MULTI_CANDIDATE_PATTERN = re.compile(r"[,;/|\n\r\t]|(\bor\b)", re.IGNORECASE)


@dataclass
class StepResult:
    reward: float
    outcome: str  # exact_match | abstain | invalid_misspelling | dangerous_confusion | format_violation
    cer: float
    details: Dict[str, object]


def compute_clinical_reward(
    prediction: str,
    ground_truth: str,
    lexicon: Set[str],
) -> StepResult:
    """
    Asymmetric clinical-safety reward function:
      - Exact match (normalized):                    +1.00
      - Explicit abstention ("[REVIEW]"):            -0.15  (safe pharmacist escalation)
      - Non-lexicon misspelling (catchable):         -0.40 + 0.15 * max(0, 1 - CER)  in [-0.40, -0.25]
      - Format violation / multi-answer / empty:     -1.00
      - Dangerous valid-medicine confusion (in L):   -2.50  (patient-safety hazard)

    Notice the mathematical Bayes-optimal abstention threshold when guessing a lexicon item:
      E[guess in L] = p*(+1.0) + (1-p)*(-2.5) > -0.15  <==>  p > 2.35 / 3.50 = 67.1%.
    """
    raw = (prediction or "").strip()
    gt = normalize_text(ground_truth)

    # 1. Explicit abstention
    if raw.upper() == ABSTAIN_TOKEN:
        return StepResult(
            reward=-0.15,
            outcome="abstain",
            cer=1.0,
            details={"pred_norm": ABSTAIN_TOKEN, "gt_norm": gt},
        )

    # 2. Format & anti-hacking checks (empty, overly long, or multi-candidate stuffing)
    pred = normalize_text(raw)
    if not raw or not pred or len(raw) > MAX_PRED_CHARS:
        return StepResult(
            reward=-1.00,
            outcome="format_violation",
            cer=1.0,
            details={"raw": raw, "gt_norm": gt},
        )
    if pred not in lexicon and MULTI_CANDIDATE_PATTERN.search(raw):
        return StepResult(
            reward=-1.00,
            outcome="format_violation",
            cer=1.0,
            details={"raw": raw, "gt_norm": gt},
        )

    dist = levenshtein(pred, gt)
    char_err = dist / max(1, len(gt))

    # 3. Exact match
    if pred == gt:
        return StepResult(
            reward=1.00,
            outcome="exact_match",
            cer=0.0,
            details={"pred_norm": pred, "gt_norm": gt},
        )

    # 4. Dangerous valid-medicine confusion (wrong drug, but exists in lexicon!)
    if pred in lexicon:
        return StepResult(
            reward=-2.50,
            outcome="dangerous_confusion",
            cer=char_err,
            details={"pred_norm": pred, "gt_norm": gt},
        )

    # 5. Non-lexicon misspelling (catchable by pharmacist; partial CER shaping strictly < abstain)
    similarity = max(0.0, 1.0 - char_err)
    shaped = -0.40 + 0.15 * similarity  # strictly in [-0.40, -0.25], always worse than -0.15 abstain
    return StepResult(
        reward=round(shaped, 4),
        outcome="invalid_misspelling",
        cer=char_err,
        details={"pred_norm": pred, "gt_norm": gt},
    )


class PrescriptionOcrEnv:
    """Isolated single-step verifiable RL environment for prescription medicine OCR."""

    def __init__(self, samples: List[Tuple[str, str]], lexicon: Iterable[str]):
        """
        Args:
            samples: list of (image_path, ground_truth_label)
            lexicon: iterable of valid medicine names
        """
        self.samples = list(samples)
        self.lexicon: Set[str] = {normalize_text(x) for x in lexicon if normalize_text(x)}
        self._idx = 0

    def reset(self, index: Optional[int] = None) -> Dict[str, object]:
        if index is not None:
            self._idx = index % len(self.samples)
        else:
            self._idx = 0
        img_path, _ = self.samples[self._idx]
        return {"index": self._idx, "image_path": img_path, "lexicon_size": len(self.lexicon)}

    def step(self, action_text: str) -> Tuple[StepResult, bool]:
        _, gt = self.samples[self._idx]
        result = compute_clinical_reward(action_text, gt, self.lexicon)
        done = True
        return result, done
