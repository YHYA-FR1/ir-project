"""Download and cache the full dataset locally via ir_datasets."""

from __future__ import annotations

import config
from dataset.loader import download_dataset


def main() -> None:
    print(f"Downloading dataset: {config.DATASET_NAME}")
    print("This may take a while (beir/webis-touche2020/v2 is ~227 MB)...")
    print()

    counts = download_dataset()

    print("Download complete.")
    for name, count in counts.items():
        print(f"  {name}: {count:,}")


if __name__ == "__main__":
    main()
