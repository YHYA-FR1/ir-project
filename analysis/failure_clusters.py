"""Deterministic failure-pattern clustering for query diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from analysis.config import MEANINGFUL_MAP_DELTA, UNCHANGED_METRIC_EPSILON
from benchmark.ablation_config import ABLATION_STAGE_ORDER, AblationConditionName

FailureClusterId = str


@dataclass
class FailureCluster:
    """A named bucket of queries sharing a failure or improvement pattern."""

    cluster_id: FailureClusterId
    label: str
    description: str
    members: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "label": self.label,
            "description": self.description,
            "members": list(self.members),
            "member_count": len(self.members),
        }


def _metric(record: dict[str, Any], key: str) -> float:
    return float(record.get(key, 0.0))


def _delta(current: dict[str, Any], baseline: dict[str, Any], key: str) -> float:
    return _metric(current, key) - _metric(baseline, key)


def _expansion_ratio(original: str, refined: str) -> float:
    orig_tokens = len(original.split())
    new_tokens = len(refined.split())
    if orig_tokens == 0:
        return 1.0
    return new_tokens / orig_tokens


def assign_failure_clusters(
    *,
    model: str,
    query_id: str,
    by_condition: dict[AblationConditionName, dict[str, Any]],
    meaningful_delta: float = MEANINGFUL_MAP_DELTA,
) -> list[FailureClusterId]:
    """Return cluster ids for one query under one model (deterministic)."""
    clusters: list[FailureClusterId] = []
    baseline = by_condition.get("baseline")
    if baseline is None:
        return clusters

    baseline_map = _metric(baseline, "map_score")
    all_maps = [_metric(rec, "map_score") for rec in by_condition.values()]
    if all(abs(value - baseline_map) <= UNCHANGED_METRIC_EPSILON for value in all_maps):
        clusters.append("no_measurable_change")

    for condition_name in ABLATION_STAGE_ORDER:
        record = by_condition.get(condition_name)
        if record is None or condition_name == "baseline":
            continue
        map_delta = _delta(record, baseline, "map_score")
        recall_delta = _delta(record, baseline, "recall_at_k")
        if recall_delta > meaningful_delta and map_delta < -meaningful_delta:
            clusters.append("recall_up_map_down")

        ratio = _expansion_ratio(
            str(record.get("original_query", "")),
            str(record.get("refined_query", "")),
        )
        if ratio > 1.4 and map_delta < -meaningful_delta:
            clusters.append("over_expansion_harm")

    emb = by_condition.get("rule_wordnet_embedding")
    prf = by_condition.get("rule_wordnet_embedding_prf")
    prev = by_condition.get("rule_wordnet")
    if emb is not None and prev is not None:
        if _delta(emb, prev, "map_score") > meaningful_delta:
            clusters.append("embedding_improves_over_wordnet")
    if emb is not None and prf is not None:
        if _delta(emb, prf, "map_score") > meaningful_delta:
            clusters.append("embedding_up_prf_down")
    wordnet = by_condition.get("rule_wordnet")
    rule = by_condition.get("rule_based")
    if wordnet is not None and rule is not None and prf is not None:
        if (
            _delta(wordnet, rule, "map_score") > meaningful_delta
            and _delta(prf, wordnet, "map_score") < -meaningful_delta
        ):
            clusters.append("wordnet_helps_prf_hurts")

    if baseline.get("qrel_overlap", 0) == 0 and baseline.get("relevant_count", 0) > 0:
        clusters.append("lexical_mismatch_at_baseline")

    return sorted(set(clusters))


CLUSTER_DEFINITIONS: dict[FailureClusterId, tuple[str, str]] = {
    "no_measurable_change": (
        "No measurable change",
        "MAP unchanged across all refinement conditions vs baseline.",
    ),
    "recall_up_map_down": (
        "Recall up, MAP down",
        "A condition improved recall but reduced average precision.",
    ),
    "over_expansion_harm": (
        "Over-expansion harm",
        "Query grew substantially and MAP decreased vs baseline.",
    ),
    "embedding_improves_over_wordnet": (
        "Embedding helps",
        "Embedding stack outperformed WordNet-only for this query.",
    ),
    "embedding_up_prf_down": (
        "PRF hurts after embedding",
        "Embedding helped but full PRF stack scored lower.",
    ),
    "wordnet_helps_prf_hurts": (
        "WordNet helps, PRF hurts",
        "WordNet improved MAP but PRF degraded it afterward.",
    ),
    "lexical_mismatch_at_baseline": (
        "Lexical mismatch",
        "Baseline retrieved no relevant documents despite available qrels.",
    ),
}


def build_cluster_index(
  member_assignments: dict[tuple[str, str], list[FailureClusterId]],
) -> list[FailureCluster]:
    """Aggregate per-(model, query) cluster assignments into cluster objects."""
    buckets: dict[FailureClusterId, list[dict[str, str]]] = {}
    for (model, query_id), cluster_ids in sorted(member_assignments.items()):
        for cluster_id in cluster_ids:
            buckets.setdefault(cluster_id, []).append(
                {"model": model, "query_id": query_id}
            )

    clusters: list[FailureCluster] = []
    for cluster_id in sorted(buckets):
        label, description = CLUSTER_DEFINITIONS.get(
            cluster_id,
            (cluster_id, "Heuristic failure pattern."),
        )
        clusters.append(
            FailureCluster(
                cluster_id=cluster_id,
                label=label,
                description=description,
                members=buckets[cluster_id],
            )
        )
    return clusters
