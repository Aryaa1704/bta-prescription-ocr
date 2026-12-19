"""
Confidence- and Margin-Gated Lexicon Matching for Prescription OCR.

Prevents naive fuzzy-matching from converting catchable misspellings
into dangerous valid-medicine confusions.
"""

from typing import Dict, Iterable, List, Optional, Tuple
from metrics import levenshtein, normalize_text


def _similarity(a: str, b: str) -> float:
    """Normalized Levenshtein similarity in [0, 100]."""
    if not a and not b:
        return 100.0
    if not a or not b:
        return 0.0
    dist = levenshtein(a, b)
    return 100.0 * (1.0 - dist / max(len(a), len(b)))


class LexiconMatcher:
    def __init__(self, lexicon: Iterable[str]):
        # Map normalized -> canonical form (first seen)
        self.norm_to_canon: Dict[str, str] = {}
        for item in lexicon:
            canon = " ".join((item or "").strip().split())
            norm = canon.lower()
            if norm and norm not in self.norm_to_canon:
                self.norm_to_canon[norm] = canon
        self.norms: List[str] = list(self.norm_to_canon.keys())

    def top_k(self, raw_text: str, k: int = 2) -> List[Tuple[str, float]]:
        q = normalize_text(raw_text)
        if not q or not self.norms:
            return []
        if q in self.norm_to_canon:
            # Exact match; still find runner-up for margin inspection if needed
            scored = [(self.norm_to_canon[q], 100.0)]
            return scored
        scored = [
            (self.norm_to_canon[n], _similarity(q, n))
            for n in self.norms
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def match(
        self,
        raw_text: str,
        mode: str = "gated",
        snap_threshold: float = 80.0,
        margin_threshold: float = 5.0,
        ocr_conf: float = 1.0,
        min_ocr_conf: float = 0.0,
    ) -> str:
        """
        Modes:
          - 'raw': return cleaned raw OCR output
          - 'naive_snap': always snap to top-1 lexicon entry
          - 'gated': snap only if exact match OR (score >= snap_threshold and margin >= margin_threshold);
                     otherwise return '[REVIEW]' if ocr_conf < min_ocr_conf or ambiguous, else '[REVIEW]'
        """
        cleaned = " ".join((raw_text or "").strip().split())
        q = cleaned.lower()

        if mode == "raw":
            return cleaned if cleaned else "[REVIEW]"

        if not q or ocr_conf < min_ocr_conf:
            return "[REVIEW]"

        if q in self.norm_to_canon:
            return self.norm_to_canon[q]

        top = self.top_k(q, k=2)
        if not top:
            return "[REVIEW]"

        best_canon, best_score = top[0]
        second_score = top[1][1] if len(top) > 1 else 0.0

        if mode == "naive_snap":
            return best_canon

        if mode == "gated":
            if best_score >= snap_threshold and (best_score - second_score) >= margin_threshold:
                return best_canon
            return "[REVIEW]"

        raise ValueError(f"Unknown mode: {mode}")
