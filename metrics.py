import csv
from dataclasses import dataclass
from typing import Iterable, List, Set


def normalize_text(s: str) -> str:
    return " ".join((s or "").strip().lower().split())


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def cer(pred: str, target: str) -> float:
    p = normalize_text(pred)
    t = normalize_text(target)
    if not t:
        return 0.0 if not p else 1.0
    return levenshtein(p, t) / len(t)


@dataclass
class EvalSummary:
    total: int
    exact_match: float
    mean_cer: float
    abstention_rate: float
    invalid_misspelling_rate: float
    dangerous_confusion_rate: float
    clinical_risk_score: float  # Lower is better: 0*EM + 1*Abstain + 2*Invalid + 10*Dangerous


def evaluate_predictions(
    preds: Iterable[str],
    targets: Iterable[str],
    lexicon: Iterable[str],
    abstain_tokens: Set[str] = frozenset({"", "[review]", "review", "[abstain]", "uncertain"}),
) -> EvalSummary:
    lex_norm = {normalize_text(x) for x in lexicon if normalize_text(x)}
    preds_l = list(preds)
    targets_l = list(targets)
    assert len(preds_l) == len(targets_l), "Length mismatch"
    n = len(preds_l)

    em = 0
    abstain = 0
    invalid_err = 0
    dangerous_err = 0
    cer_sum = 0.0

    for p_raw, t_raw in zip(preds_l, targets_l):
        p = normalize_text(p_raw)
        t = normalize_text(t_raw)
        if p in abstain_tokens:
            abstain += 1
            cer_sum += 1.0
            continue
        cer_sum += cer(p, t)
        if p == t:
            em += 1
        elif p in lex_norm:
            dangerous_err += 1
        else:
            invalid_err += 1

    risk = (1.0 * abstain + 2.0 * invalid_err + 10.0 * dangerous_err) / n
    return EvalSummary(
        total=n,
        exact_match=em / n,
        mean_cer=cer_sum / n,
        abstention_rate=abstain / n,
        invalid_misspelling_rate=invalid_err / n,
        dangerous_confusion_rate=dangerous_err / n,
        clinical_risk_score=risk,
    )
