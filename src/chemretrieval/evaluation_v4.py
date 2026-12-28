"""V4 evaluation definitions: deterministic tie order and multi-positive metrics."""

from __future__ import annotations

from typing import Iterable, Sequence


def rank_candidates(scores: Sequence[float], candidate_ids: Sequence[str]) -> list[int]:
    """Return candidate indices by descending score, tie-break ascending entity_id."""
    if len(scores) != len(candidate_ids):
        raise ValueError("scores and candidate_ids must have equal length")
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), candidate_ids[i]))


def hit_at_k(order: Sequence[int], positives: Iterable[str], candidate_ids: Sequence[str], k: int = 1) -> bool:
    """Multi-positive Hit@k: at least one correct candidate in top-k."""
    if k < 1:
        raise ValueError("k must be >= 1")
    pos = set(positives)
    if not pos:
        raise ValueError("positives must not be empty")
    return any(candidate_ids[i] in pos for i in order[:k])


def set_recall_at_k(order: Sequence[int], positives: Iterable[str], candidate_ids: Sequence[str], k: int = 1) -> float:
    """Set Recall@k for a query: |top-k ∩ positives| / |positives|."""
    if k < 1:
        raise ValueError("k must be >= 1")
    pos = set(positives)
    if not pos:
        raise ValueError("positives must not be empty")
    return len({candidate_ids[i] for i in order[:k]} & pos) / len(pos)


def tie_any_hit(scores: Sequence[float], candidate_ids: Sequence[str], positives: Iterable[str]) -> bool:
    """Sensitivity only: hit if any candidate tied at the maximum score is positive."""
    if not scores:
        return False
    best = max(float(s) for s in scores)
    pos = set(positives)
    return any(float(s) == best and cid in pos for s, cid in zip(scores, candidate_ids))


def validate_query_manifest(manifest: dict, candidate_ids: Iterable[str]) -> list[str]:
    """Return problems that would silently omit or invent positives."""
    errors: list[str] = []
    cand = set(candidate_ids)
    qid = list(manifest.get("query_ids", []))
    pos = manifest.get("positives", {})
    if len(qid) != len(set(qid)):
        errors.append("duplicate_query_ids")
    if not isinstance(pos, dict) or not pos:
        return errors + ["missing_or_empty_positives"]
    for q, p in pos.items():
        if q not in set(qid):
            errors.append(f"positive_query_not_in_queries:{q}")
        if not p:
            errors.append(f"empty_positives:{q}")
        if not set(p) <= cand:
            errors.append(f"positive_outside_candidates:{q}")
    if len(pos) != manifest.get("valid_query_count"):
        errors.append("valid_query_count_mismatch")
    return errors


def required_macro(values: dict[str, float], required: Sequence[str]) -> float:
    """Macro average only if every required direction is present."""
    missing = [d for d in required if d not in values]
    if missing:
        raise ValueError(f"missing required directions: {missing}")
    return sum(float(values[d]) for d in required) / len(required)
