"""Ablation study configuration — explicit refinement-stage conditions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from query_refinement.refinement_config import RefinementConfig

AblationConditionName = Literal[
    "baseline",
    "rule_based",
    "rule_wordnet",
    "rule_wordnet_embedding",
    "rule_wordnet_embedding_prf",
]

DEFAULT_ABLATION_CONDITIONS: tuple[AblationConditionName, ...] = (
    "baseline",
    "rule_based",
    "rule_wordnet",
    "rule_wordnet_embedding",
    "rule_wordnet_embedding_prf",
)

# Fixed stage order for delta comparisons (baseline → … → full stack).
ABLATION_STAGE_ORDER: tuple[AblationConditionName, ...] = DEFAULT_ABLATION_CONDITIONS


@dataclass(frozen=True)
class AblationCondition:
    """One ablation arm: which refinement phases are active."""

    name: AblationConditionName
    enable_rule_based: bool
    enable_wordnet: bool
    enable_embedding: bool
    enable_prf: bool
    description: str = ""

    @staticmethod
    def baseline() -> AblationCondition:
        return AblationCondition(
            name="baseline",
            enable_rule_based=False,
            enable_wordnet=False,
            enable_embedding=False,
            enable_prf=False,
            description="No query refinement (raw queries)",
        )

    @staticmethod
    def rule_based() -> AblationCondition:
        return AblationCondition(
            name="rule_based",
            enable_rule_based=True,
            enable_wordnet=False,
            enable_embedding=False,
            enable_prf=False,
            description="Phase 1 rule-based (spell, static synonyms, rewrite)",
        )

    @staticmethod
    def rule_wordnet() -> AblationCondition:
        return AblationCondition(
            name="rule_wordnet",
            enable_rule_based=True,
            enable_wordnet=True,
            enable_embedding=False,
            enable_prf=False,
            description="Phase 1 rule-based + Phase 2 WordNet",
        )

    @staticmethod
    def rule_wordnet_embedding() -> AblationCondition:
        return AblationCondition(
            name="rule_wordnet_embedding",
            enable_rule_based=True,
            enable_wordnet=True,
            enable_embedding=True,
            enable_prf=False,
            description="Phases 1–2 + Phase 4 embedding semantic expansion",
        )

    @staticmethod
    def rule_wordnet_embedding_prf() -> AblationCondition:
        return AblationCondition(
            name="rule_wordnet_embedding_prf",
            enable_rule_based=True,
            enable_wordnet=True,
            enable_embedding=True,
            enable_prf=True,
            description="Full stack: Phases 1–2 + embedding + PRF",
        )

    def to_refinement_config(self, *, top_k: int = 10) -> RefinementConfig:
        """Map this ablation arm to a ``RefinementConfig`` (deterministic)."""
        synonym_source: Literal["static", "wordnet", "both"] = "static"
        if self.enable_wordnet and self.enable_rule_based:
            synonym_source = "both"
        elif self.enable_wordnet:
            synonym_source = "wordnet"

        return RefinementConfig(
            enable_spell_correction=self.enable_rule_based,
            enable_synonym_expansion=self.enable_rule_based,
            enable_wordnet_expansion=self.enable_wordnet,
            enable_embedding_expansion=self.enable_embedding,
            enable_prf=self.enable_prf,
            synonym_source=synonym_source,
            enable_rewriting=self.enable_rule_based,
            lowercase=True,
            prf_top_k=top_k,
        )

    def enabled_phases(self) -> tuple[str, ...]:
        """Human-readable list of active phases."""
        phases: list[str] = []
        if not any(
            (
                self.enable_rule_based,
                self.enable_wordnet,
                self.enable_embedding,
                self.enable_prf,
            )
        ):
            return ("none",)
        if self.enable_rule_based:
            phases.append("phase1_rule_based")
        if self.enable_wordnet:
            phases.append("phase2_wordnet")
        if self.enable_embedding:
            phases.append("phase4_embedding")
        if self.enable_prf:
            phases.append("phase3_prf")
        return tuple(phases)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "enable_rule_based": self.enable_rule_based,
            "enable_wordnet": self.enable_wordnet,
            "enable_embedding": self.enable_embedding,
            "enable_prf": self.enable_prf,
            "enabled_phases": list(self.enabled_phases()),
            "description": self.description,
        }


def get_ablation_condition(name: AblationConditionName) -> AblationCondition:
    """Resolve a named ablation condition."""
    factories = {
        "baseline": AblationCondition.baseline,
        "rule_based": AblationCondition.rule_based,
        "rule_wordnet": AblationCondition.rule_wordnet,
        "rule_wordnet_embedding": AblationCondition.rule_wordnet_embedding,
        "rule_wordnet_embedding_prf": AblationCondition.rule_wordnet_embedding_prf,
    }
    return factories[name]()


def all_ablation_conditions(
    names: list[AblationConditionName] | None = None,
) -> list[AblationCondition]:
    """Return ablation conditions in canonical stage order."""
    selected = names or list(DEFAULT_ABLATION_CONDITIONS)
    ordered = [name for name in ABLATION_STAGE_ORDER if name in selected]
    return [get_ablation_condition(name) for name in ordered]


@dataclass
class AblationStudyConfig:
    """Controlled settings for a reproducible ablation study."""

    dataset_name: str
    doc_limit: int = 1000
    query_limit: int = 50
    top_k: int = 10
    models: list[str] = field(default_factory=list)
    conditions: list[AblationConditionName] = field(
        default_factory=lambda: list(DEFAULT_ABLATION_CONDITIONS)
    )
    output_dir: str | None = None
    seed: int = 42
    verbose: bool = True

    def resolved_conditions(self) -> list[AblationCondition]:
        return all_ablation_conditions(self.conditions)
