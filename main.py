"""Single entry point for the IR system."""

from __future__ import annotations

import config
from pipeline.search_pipeline import SearchPipeline, create_default_pipeline
from utils.contract_validation import validate_all_contracts


def main() -> None:
    """Run contract validation and a minimal end-to-end pipeline check."""
    print("IR Project — contract validation")
    validate_all_contracts()
    print("All day-1 contracts validated.")
    print()

    print("IR Project — end-to-end pipeline")
    print(f"Dataset: {config.DATASET_NAME}")
    print(f"Default model: {config.MODEL_NAMES['tfidf']}")
    print()

    pipeline: SearchPipeline = create_default_pipeline()
    result = pipeline.run()

    print()
    print("Pipeline completed successfully.")
    print(f"Model used: {result.model}")
    print(f"Ranked results: {len(result.ranked_results)}")
    print(f"Metrics keys: {', '.join(result.metrics.keys())}")


if __name__ == "__main__":
    main()
