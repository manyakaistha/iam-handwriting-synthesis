"""Text-only recognition scores. No ML framework imports."""
import re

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


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def score_text(pred: str, ref: str) -> dict:
    cer_raw = levenshtein(pred.strip(), ref.strip()) / max(1, len(ref.strip()))
    p_norm, r_norm = normalize_text(pred), normalize_text(ref)
    cer_norm = levenshtein(p_norm, r_norm) / max(1, len(r_norm))
    p_words, r_words = p_norm.split(), r_norm.split()
    # word-level Levenshtein
    prev = list(range(len(r_words) + 1))
    for i, pw in enumerate(p_words, 1):
        curr = [i]
        for j, rw in enumerate(r_words, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (0 if pw == rw else 1)))
        prev = curr
    wer_norm = prev[-1] / max(1, len(r_words))
    return dict(cer_raw=float(cer_raw), cer_norm=float(cer_norm), wer_norm=float(wer_norm))

