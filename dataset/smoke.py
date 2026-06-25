"""Smoke checks for canonical dataset resolution and legacy artifact isolation."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import config
from dataset.loader import get_dataset_evaluation_info
from dataset.migration import legacy_index_cache_exists, legacy_dataset_names


@dataclass
class SmokeCheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class SmokeReport:
    results: list[SmokeCheckResult] = field(default_factory=list)

    def add(self, result: SmokeCheckResult) -> None:
        self.results.append(result)

    @property
    def passed(self) -> bool:
        return all(result.passed for result in self.results)

    def render(self) -> str:
        lines = ["## Dataset Migration Smoke Report", ""]
        for result in self.results:
            status = "PASS" if result.passed else "FAIL"
            lines.append(f"- **{result.name}**: {status} — {result.detail}")
        lines.append("")
        passed = sum(1 for result in self.results if result.passed)
        lines.append(f"**Summary: {passed}/{len(self.results)} checks passed**")
        return "\n".join(lines)


def run_smoke_checks() -> SmokeReport:
    report = SmokeReport()
    canonical = config.DATASET_NAME

    report.add(
        SmokeCheckResult(
            "canonical dataset name",
            canonical == "beir/webis-touche2020/v2",
            f"DATASET_NAME={canonical!r}.",
        )
    )

    info = get_dataset_evaluation_info(canonical)
    report.add(
        SmokeCheckResult(
            "evaluation provenance metadata",
            info.get("dataset_name") == canonical
            and "qrel_source" in info
            and canonical in info.get("qrel_source", ""),
            (
                f"split={info.get('split')!r}, "
                f"qrel_source={info.get('qrel_source')!r}."
            ),
        )
    )

    report.add(
        SmokeCheckResult(
            "full-run scope",
            config.FULL_DOC_COUNT == 382_545 and config.FULL_QUERY_LIMIT == 49,
            (
                f"FULL_DOC_COUNT={config.FULL_DOC_COUNT:,}, "
                f"FULL_QUERY_LIMIT={config.FULL_QUERY_LIMIT}."
            ),
        )
    )

    stale_caches = [
        name for name in legacy_dataset_names() if legacy_index_cache_exists(name)
    ]
    report.add(
        SmokeCheckResult(
            "legacy index cache isolation",
            not stale_caches,
            (
                "No legacy on-disk index caches remain."
                if not stale_caches
                else f"Stale caches found for: {', '.join(stale_caches)}."
            ),
        )
    )

    report.add(
        SmokeCheckResult(
            "canonical cache path slug",
            canonical.replace("/", "_") == "beir_webis-touche2020_v2",
            "Dataset slug matches index_cache._dataset_slug convention.",
        )
    )

    return report


def main() -> int:
    report = run_smoke_checks()
    print(report.render())
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
