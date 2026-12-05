"""Download, verify, load, and minimally validate the public Telco churn data."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

from churnlab.config import (
    DATASET_FILENAME,
    DATASET_SHA256,
    DATASET_URL,
    EXPECTED_COLUMNS,
    RAW_DATA_DIR,
)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest without loading the entire file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_dataset(destination: Path | None = None, force: bool = False) -> Path:
    """Download the canonical CSV and verify its checksum."""
    destination = destination or (RAW_DATA_DIR / DATASET_FILENAME)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not force:
        actual = sha256_file(destination)
        if actual == DATASET_SHA256:
            return destination
        raise ValueError(
            f"Existing dataset checksum mismatch: {actual}. Remove the file or pass force=True."
        )

    request = Request(DATASET_URL, headers={"User-Agent": "telco-churn-ds-lab/1.0"})
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(request, timeout=30) as response, temporary_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        actual = sha256_file(temporary_path)
        if actual != DATASET_SHA256:
            raise ValueError(
                "Downloaded dataset checksum did not match the documented IBM sample. "
                f"Expected {DATASET_SHA256}; received {actual}."
            )
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)

    return destination


def validate_raw_frame(frame: pd.DataFrame) -> None:
    """Fail early when the expected dataset contract is not present."""
    missing = EXPECTED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Dataset contains no rows.")
    if frame["Churn"].isna().any():
        raise ValueError("Target column Churn contains null values.")
    unexpected_targets = set(frame["Churn"].dropna().unique()).difference({"Yes", "No"})
    if unexpected_targets:
        raise ValueError(f"Unexpected target labels: {sorted(unexpected_targets)}")


def load_raw_dataset(path: Path | None = None, download_if_missing: bool = True) -> pd.DataFrame:
    """Load the raw CSV as text-first data, preserving the source for auditability."""
    path = path or (RAW_DATA_DIR / DATASET_FILENAME)
    if not path.exists():
        if not download_if_missing:
            raise FileNotFoundError(f"Dataset not found at {path}")
        download_dataset(path)
    frame = pd.read_csv(path)
    validate_raw_frame(frame)
    return frame


if __name__ == "__main__":
    local_path = download_dataset()
    frame = load_raw_dataset(local_path, download_if_missing=False)
    print(f"Dataset ready: {local_path}")
    print(f"Rows: {len(frame):,} | Columns: {len(frame.columns)}")
    print(f"SHA-256: {sha256_file(local_path)}")
