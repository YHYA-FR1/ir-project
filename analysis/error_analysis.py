"""Per-query error analysis and baseline comparison logic."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from analysis.config import MEANINGFUL_MAP_DELTA, UNCHANGED_METRIC_EPSILON
from analysis.failure_clusters import assign_failure_clusters
from analysis.query_taxonomy import classify_query_profile
from benchmark.ablation_config import ABLATION_STAGE_ORDER, AblationConditionName


@dataclass
class QueryConditionDiagnostic:
    """Diagnostics for one query under one model and ablation condition."""

    query_id: str
    original_query: str
    refined_query: str
    model: str
    condition: AblationConditionName
    retrieved_doc_ids: list[str]
    relevant_doc_ids: list[str]
    qrel_overlap: int
    relevant_count: int
    precision_at_k: float
    recall_at_k: float
    map_score: float
    ndcg_at_k: float
    delta_precision_at_k: float = 0.0
    delta_recall_at_k: float = 0.0
    delta_map: float = 0.0
    delta_ndcg_at_k: float = 0.0
    refinement_metadata: dict[str, Any] = field(default_factory=dict)
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QueryBestConditionSummary:
    """Best-performing condition for a single query."""

    query_id: str
    model: str
    baseline_map: float
    best_map: float
    best_condition: AblationConditionName
    delta_map: float
    meaningful_improvement: bool
    profile_tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["profile_tags"] = list(self.profile_tags)
        return payload


@dataclass
class ConditionDeltaSummary:
    """Aggregated per-condition deltas vs baseline across queries."""

    model: str
    condition: AblationConditionName
    queries_improved: int
    queries_degraded: int
    queries_unchanged: int
    avg_delta_precision_at_k: float
    avg_delta_recall_at_k: float
    avg_delta_map: float
    avg_delta_ndcg_at_k: float
    queries_improved_by_stage: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StageAttributionSummary:
    """Queries whose MAP improved at a specific refinement stage."""

    model: str
    stage: str
    improved_query_ids: list[str] = field(default_factory=list)
    harmed_query_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _relevant_doc_ids(qrels_for_query: dict[str, int]) -> list[str]:
    return sorted(doc_id for doc_id, rel in qrels_for_query.items() if rel > 0)


def _qrel_overlap(retrieved: list[str], relevant: set[str]) -> int:
    return sum(1 for doc_id in retrieved if doc_id in relevant)


def attach_baseline_deltas(
    records: list[QueryConditionDiagnostic],
    *,
    meaningful_delta: float = MEANINGFUL_MAP_DELTA,
) -> list[QueryConditionDiagnostic]:
    """Fill per-record deltas vs baseline for each (model, query_id) group."""
    baselines: dict[tuple[str, str], QueryConditionDiagnostic] = {}
    for record in records:
        if record.condition == "baseline":
            baselines[(record.model, record.query_id)] = record

    for record in records:
        baseline = baselines.get((record.model, record.query_id))
        if baseline is None:
            continue
        record.delta_precision_at_k = record.precision_at_k - baseline.precision_at_k
        record.delta_recall_at_k = record.recall_at_k - baseline.recall_at_k
        record.delta_map = record.map_score - baseline.map_score
        record.delta_ndcg_at_k = record.ndcg_at_k - baseline.ndcg_at_k
        record.failure_reasons = infer_failure_reasons(record, baseline, meaningful_delta)
    return records


def infer_failure_reasons(
    record: QueryConditionDiagnostic,
    baseline: QueryConditionDiagnostic,
    meaningful_delta: float = MEANINGFUL_MAP_DELTA,
) -> list[str]:
    """Conservative heuristic explanations when a query underperforms."""
    if record.condition == "baseline":
        return []

    reasons: list[str] = []
    orig_len = len(record.original_query.split())
    new_len = len(record.refined_query.split())
    growth = new_len / orig_len if orig_len else 1.0

    if record.delta_map >= -UNCHANGED_METRIC_EPSILON:
        return reasons

    if growth > 1.5 and record.refined_query != record.original_query:
        reasons.append("possible over-expansion")

    meta = record.refinement_metadata
    emb_status = str(meta.get("embedding_status", ""))
    if emb_status in {"anti_drift_rejected", "growth_limit_exceeded"}:
        reasons.append("embedding expansion drift rejected")
    elif emb_status == "applied" and record.delta_map < -meaningful_delta:
        reasons.append("possible embedding noise")

    prf_status = str(meta.get("prf_status", ""))
    if prf_status == "anti_drift_rejected":
        reasons.append("PRF anti-drift rejected weak terms")
    elif prf_status == "applied" and record.delta_map < -meaningful_delta:
        reasons.append("possible PRF noise")

    if record.qrel_overlap == 0 and record.relevant_count > 0:
        reasons.append("too few relevant documents in top-K")

    if "ambiguous_query" in classify_query_profile(record.original_query):
        reasons.append("ambiguous intent (heuristic)")

    if "short_query" in classify_query_profile(record.original_query):
        reasons.append("query may be too short for stable expansion")

    if "broad_query" in classify_query_profile(record.original_query):
        reasons.append("query may be too broad")

    if (
        record.delta_recall_at_k > meaningful_delta
        and record.delta_map < -meaningful_delta
    ):
        reasons.append("recall improved but precision-oriented metrics fell")

    if not reasons:
        reasons.append("unclear; inspect retrieved docs and qrels manually")

    return reasons


def summarize_best_conditions(
    records: list[QueryConditionDiagnostic],
    *,
    meaningful_delta: float = MEANINGFUL_MAP_DELTA,
) -> list[QueryBestConditionSummary]:
    """Pick the best MAP condition per (model, query_id)."""
    grouped: dict[tuple[str, str], list[QueryConditionDiagnostic]] = {}
    for record in records:
        grouped.setdefault((record.model, record.query_id), []).append(record)

    summaries: list[QueryBestConditionSummary] = []
    for (model, query_id), group in sorted(grouped.items()):
        baseline = next((r for r in group if r.condition == "baseline"), None)
        if baseline is None:
            continue
        best = max(group, key=lambda item: (item.map_score, item.condition))
        delta = best.map_score - baseline.map_score
        original = baseline.original_query
        summaries.append(
            QueryBestConditionSummary(
                query_id=query_id,
                model=model,
                baseline_map=baseline.map_score,
                best_map=best.map_score,
                best_condition=best.condition,
                delta_map=delta,
                meaningful_improvement=delta >= meaningful_delta,
                profile_tags=classify_query_profile(original),
            )
        )
    return summaries


def summarize_condition_deltas(
    records: list[QueryConditionDiagnostic],
    *,
    meaningful_delta: float = MEANINGFUL_MAP_DELTA,
) -> list[ConditionDeltaSummary]:
    """Aggregate baseline deltas per model and condition."""
    grouped: dict[tuple[str, AblationConditionName], list[QueryConditionDiagnostic]] = {}
    for record in records:
        if record.condition == "baseline":
            continue
        grouped.setdefault((record.model, record.condition), []).append(record)

    summaries: list[ConditionDeltaSummary] = []
    for (model, condition), group in sorted(grouped.items()):
        improved = degraded = unchanged = 0
        for item in group:
            if item.delta_map > meaningful_delta:
                improved += 1
            elif item.delta_map < -meaningful_delta:
                degraded += 1
            else:
                unchanged += 1
        count = len(group) or 1
        summaries.append(
            ConditionDeltaSummary(
                model=model,
                condition=condition,
                queries_improved=improved,
                queries_degraded=degraded,
                queries_unchanged=unchanged,
                avg_delta_precision_at_k=sum(r.delta_precision_at_k for r in group) / count,
                avg_delta_recall_at_k=sum(r.delta_recall_at_k for r in group) / count,
                avg_delta_map=sum(r.delta_map for r in group) / count,
                avg_delta_ndcg_at_k=sum(r.delta_ndcg_at_k for r in group) / count,
            )
        )
    return summaries


_STAGE_PAIRS: tuple[tuple[AblationConditionName, AblationConditionName, str], ...] = (
    ("rule_based", "baseline", "rule_based"),
    ("rule_wordnet", "rule_based", "wordnet"),
    ("rule_wordnet_embedding", "rule_wordnet", "embedding"),
    ("rule_wordnet_embedding_prf", "rule_wordnet_embedding", "prf"),
)


def summarize_stage_attribution(
    records: list[QueryConditionDiagnostic],
    *,
    meaningful_delta: float = MEANINGFUL_MAP_DELTA,
) -> list[StageAttributionSummary]:
    """Attribute MAP improvements/harms to each refinement stage."""
    by_key: dict[tuple[str, str, AblationConditionName], QueryConditionDiagnostic] = {}
    for record in records:
        by_key[(record.model, record.query_id, record.condition)] = record

    models = sorted({record.model for record in records})
    attributions: list[StageAttributionSummary] = []
    for model in models:
        for current, previous, stage in _STAGE_PAIRS:
            improved: list[str] = []
            harmed: list[str] = []
            query_ids = sorted(
                {
                    qid
                    for (m, qid, _) in by_key
                    if m == model
                }
            )
            for query_id in query_ids:
                curr = by_key.get((model, query_id, current))
                prev = by_key.get((model, query_id, previous))
                if curr is None or prev is None:
                    continue
                delta = curr.map_score - prev.map_score
                if delta > meaningful_delta:
                    improved.append(query_id)
                elif delta < -meaningful_delta:
                    harmed.append(query_id)
            attributions.append(
                StageAttributionSummary(
                    model=model,
                    stage=stage,
                    improved_query_ids=improved,
                    harmed_query_ids=harmed,
                )
            )
    return attributions


def build_per_query_cluster_input(
    records: list[QueryConditionDiagnostic],
) -> dict[tuple[str, str], list[str]]:
    """Prepare inputs for failure cluster assignment."""
    grouped: dict[tuple[str, str], dict[AblationConditionName, dict[str, Any]]] = {}
    for record in records:
        key = (record.model, record.query_id)
        grouped.setdefault(key, {})[record.condition] = record.to_dict()

    assignments: dict[tuple[str, str], list[str]] = {}
    for (model, query_id), by_condition in sorted(grouped.items()):
        assignments[(model, query_id)] = assign_failure_clusters(
            model=model,
            query_id=query_id,
            by_condition=by_condition,
        )
    return assignments


def top_movers(
    summaries: list[QueryBestConditionSummary],
    *,
    limit: int = 10,
) -> tuple[list[QueryBestConditionSummary], list[QueryBestConditionSummary]]:
    """Return top improved and top degraded queries by MAP delta."""
    improved = sorted(
        [item for item in summaries if item.delta_map > 0],
        key=lambda item: (-item.delta_map, item.query_id),
    )[:limit]
    degraded = sorted(
        [item for item in summaries if item.delta_map < 0],
        key=lambda item: (item.delta_map, item.query_id),
    )[:limit]
    return improved, degraded
