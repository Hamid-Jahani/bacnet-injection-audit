"""Explanation-quality evaluation: do the top-K attributed features match the known
attack-affected features (direct / indirect) from the ground-truth matrix?

Metrics (averaged over explained windows):
  * direct_hit@K   - a direct feature appears in the top-K
  * indirect_hit@K - a direct-or-indirect feature appears in the top-K
  * direct_mrr     - reciprocal rank of the first direct feature
  * precision@K    - fraction of top-K that are direct-or-indirect
"""
from __future__ import annotations

import numpy as np


def top_k_names(scores: np.ndarray, feature_names: list[str], k: int,
                use_abs: bool = True) -> list[list[str]]:
    s = np.abs(scores) if use_abs else scores
    order = np.argsort(-s, axis=1)[:, :k]
    return [[feature_names[j] for j in row] for row in order]


def evaluate(topk_lists: list[list[str]], direct: list[str], indirect: list[str], k: int) -> dict:
    direct_s, relevant_s = set(direct), set(direct) | set(indirect)
    dhits, ihits, mrr, prec = [], [], [], []
    for row in topk_lists:
        dhits.append(any(f in direct_s for f in row))
        ihits.append(any(f in relevant_s for f in row))
        rank = next((i + 1 for i, f in enumerate(row) if f in direct_s), None)
        mrr.append(1.0 / rank if rank else 0.0)
        prec.append(np.mean([f in relevant_s for f in row]) if row else 0.0)
    return {
        "direct_hit@K": round(float(np.mean(dhits)), 3),
        "indirect_hit@K": round(float(np.mean(ihits)), 3),
        "direct_mrr": round(float(np.mean(mrr)), 3),
        "precision@K": round(float(np.mean(prec)), 3),
        "n": len(topk_lists),
    }
