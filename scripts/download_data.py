"""Download the Paris 2024 Olympic Summer Games dataset from Kaggle."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv


DATASET_SLUG = "piterfm/paris-2024-olympic-summer-games"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"


def download_dataset(
    dataset: str = DATASET_SLUG,
    output_dir: Path = DEFAULT_RAW_DIR,
    force: bool = False,
) -> list[Path]:
    """Authenticate with Kaggle via environment variables and download CSV files."""
    load_dotenv(PROJECT_ROOT / ".env")

    has_token = bool(os.getenv("KAGGLE_API_TOKEN")) or (
        bool(os.getenv("KAGGLE_USERNAME")) and bool(os.getenv("KAGGLE_KEY"))
    )
    if not has_token:
        raise RuntimeError(
            "Kaggle credentials not found. Set KAGGLE_API_TOKEN in .env."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    existing_csvs = sorted(output_dir.glob("*.csv"))
    if existing_csvs and not force:
        print(f"Dataset already present ({len(existing_csvs)} CSV files) in {output_dir}.")
        return existing_csvs

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    print(f"Downloading '{dataset}' into {output_dir}...")
    api.dataset_download_files(dataset, path=str(output_dir), unzip=True, quiet=False)

    downloaded = sorted(output_dir.glob("*.csv"))
    print(f"Downloaded {len(downloaded)} CSV files.")
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Paris 2024 Kaggle dataset.")
    parser.add_argument("--force", action="store_true", help="Re-download even if CSVs exist.")
    args = parser.parse_args()
    files = download_dataset(force=args.force)
    for path in files:
        print(f" - {path.name}")


if __name__ == "__main__":
    main()
