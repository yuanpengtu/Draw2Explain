"""Text matching shared by the verifier and the self-distillation data filter."""

from __future__ import annotations

from difflib import SequenceMatcher


def norm(text: str) -> str:
    return "".join(ch for ch in text.upper() if ch.isalnum() or ch == " ").strip()


def same_text(a: str, b: str) -> bool:
    a, b = norm(a), norm(b)
    return bool(a) and bool(b) and (a == b or SequenceMatcher(None, a, b).ratio() >= 0.85)


def best_match(text: str, requested: list[str], exact: bool = False) -> str | None:
    """The requested label a drawn string realises: an exact (case/punctuation-insensitive) match, else, unless
    exact, the most similar label above the same_text threshold. Taking the first fuzzy match instead would read
    LOW-PRESSURE TURBINE as HIGH-PRESSURE TURBINE when both are requested."""
    key = norm(text)
    if not key:
        return None
    for r in requested:
        if norm(r) == key:
            return r
    if exact:
        return None
    scored = [(SequenceMatcher(None, key, norm(r)).ratio(), r) for r in requested if norm(r)]
    ratio, best = max(scored, default=(0.0, None))
    return best if ratio >= 0.85 else None


def label_quality(graph: dict, requested: list[str]) -> dict[str, float]:
    """How faithfully an image's observed labels realise the requested label list."""
    observed = graph.get("labels", [])
    hits = {r: [l for l in observed if same_text(l["text"], r)] for r in requested}
    found = [r for r in requested if hits[r]]
    grounded = [r for r in found if any(l.get("target") for l in hits[r])]
    return {
        "recall": len(found) / max(1, len(requested)),
        "duplicates": sum(1 for r in found if len(hits[r]) > 1),
        "extra": sum(1 for l in observed if not any(same_text(l["text"], r) for r in requested)) / max(1, len(observed)),
        "grounded": len(grounded) / max(1, len(found)),
    }


def selection_score(observed: dict | None, requested: list[str] | None, plan: dict | None) -> float:
    """Best-of-N score aligned with the benchmark definition: label F1 against the request's own label
    list (all legible text counts against precision), no repeated labels, planned parts present.
    Requests without a label list are judged on parts only, as the benchmark skips label fidelity there."""
    if not observed:
        return 0.0
    names = [c["name"] for c in observed.get("components", [])]

    def overlap(a: str, b: str) -> float:
        wa = {w for w in a.lower().replace("-", " ").split() if len(w) > 2}
        wb = {w for w in b.lower().replace("-", " ").split() if len(w) > 2}
        return len(wa & wb) / max(1, len(wa | wb))

    planned = [c["name"] for c in (plan or {}).get("components", [])]
    parts = sum(1 for p in planned if any(overlap(p, n) >= 0.3 for n in names)) / len(planned) if planned else 0.0
    if not requested:
        return parts
    texts = [l["text"] for l in observed.get("labels", [])]
    matched = [r for r in requested if any(same_text(t, r) for t in texts)]
    recall = len(matched) / len(requested)
    precision = sum(1 for t in texts if any(same_text(t, r) for r in requested)) / max(1, len(texts))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    repeated = sum(1 for r in matched if sum(same_text(t, r) for t in texts) > 1) / max(1, len(matched))
    return 0.5 * f1 + 0.2 * (1 - repeated) + 0.3 * parts
