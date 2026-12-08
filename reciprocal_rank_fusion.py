"""Reciprocal Rank Fusion helpers for combining retrieval result lists."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from math import isfinite
from typing import Generic, Hashable, NamedTuple, TypeVar

ResultT = TypeVar("ResultT")


class FusedResult(NamedTuple, Generic[ResultT]):
    """A retrieved item and its combined RRF score."""

    item: ResultT
    rrf_score: float


def _default_key(item: object) -> Hashable:
    if isinstance(item, Mapping):
        for field in ("id", "doc_id", "chunk_id"):
            value = item.get(field)
            if value is not None:
                return value
        metadata = item.get("metadata")
    else:
        value = getattr(item, "id", None)
        if value is not None:
            return value
        metadata = getattr(item, "metadata", None)

    if isinstance(metadata, Mapping):
        for field in ("id", "doc_id", "chunk_id"):
            value = metadata.get(field)
            if value is not None:
                return value

    content = getattr(item, "page_content", None)
    if content is None and isinstance(item, Mapping):
        content = item.get("page_content")
    if isinstance(content, str):
        return content

    raise TypeError(
        "Each result needs an id, doc_id, chunk_id, or page_content; "
        "otherwise pass a key function."
    )


def reciprocal_rank_fusion(
    rankings: Sequence[Iterable[ResultT]],
    *,
    key: Callable[[ResultT], Hashable] | None = None,
    weights: Sequence[float] | None = None,
    k: int = 60,
    top_k: int | None = 10,
) -> list[FusedResult[ResultT]]:
    """Fuse ranked lists using weighted Reciprocal Rank Fusion.

    Each item contributes ``weight / (k + rank)`` to its score, where rank
    starts at 1. Duplicate items in one list only contribute their first rank.
    By default, IDs or page content are used to recognize the same item across
    lists; pass ``key`` when your corpus has a more suitable stable identifier.
    """
    if not isfinite(k) or k <= 0:
        raise ValueError("k must be a finite number greater than zero.")
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0
    ):
        raise ValueError("top_k must be a non-negative integer or None.")

    lists = [list(ranking) for ranking in rankings]
    if weights is None:
        ranking_weights = [1.0] * len(lists)
    else:
        ranking_weights = list(weights)
        if len(ranking_weights) != len(lists):
            raise ValueError("weights must contain one value per ranking.")
        if any(not isfinite(weight) or weight < 0 for weight in ranking_weights):
            raise ValueError("weights must be finite non-negative numbers.")
        if ranking_weights and not any(weight > 0 for weight in ranking_weights):
            raise ValueError("At least one weight must be greater than zero.")

    get_key = key or _default_key
    scores: dict[Hashable, float] = {}
    items: dict[Hashable, ResultT] = {}

    for ranking, weight in zip(lists, ranking_weights):
        seen: set[Hashable] = set()
        for rank, item in enumerate(ranking, start=1):
            result_key = get_key(item)
            try:
                hash(result_key)
            except TypeError as exc:
                raise TypeError("The key function must return a hashable value.") from exc

            if result_key in seen:
                continue
            seen.add(result_key)
            scores[result_key] = scores.get(result_key, 0.0) + weight / (k + rank)
            items.setdefault(result_key, item)

    ordered_keys = sorted(scores, key=scores.__getitem__, reverse=True)
    if top_k is not None:
        ordered_keys = ordered_keys[:top_k]
    return [FusedResult(items[result_key], scores[result_key]) for result_key in ordered_keys]


__all__ = ["FusedResult", "reciprocal_rank_fusion"]
