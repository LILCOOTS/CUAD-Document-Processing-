"""
data_loader.py — Download / locate CUAD dataset and select a stratified
50-contract sample with stable contract_id assignments.

Strategy
--------
1. Try to use Hugging Face datasets library (``theatticusproject/cuad``) if
   available — the streaming mode avoids a multi-GB download.
2. Fallback: look for a local ``data/raw/`` directory that the user has already
   populated with CUAD PDFs.
3. Stratified sampling: vary by approximate PDF size-bucket (proxy for contract
   length) so the sample spans short, medium, and long contracts rather than
   just the first 50 alphabetically.
"""

from __future__ import annotations

import logging
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import NamedTuple

import pandas as pd

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class ContractRecord(NamedTuple):
    """Lightweight reference to a single contract on disk."""
    contract_id: str
    pdf_path: Path


def load_contracts(
    raw_dir: Path | None = None,
    num_contracts: int | None = None,
) -> list[ContractRecord]:
    """Return up to *num_contracts* ``ContractRecord`` objects from *raw_dir*.

    If *raw_dir* is empty the function tries to download the CUAD dataset
    from the official GitHub release (zip archive containing PDFs).

    Parameters
    ----------
    raw_dir:
        Directory containing raw PDF files.  Defaults to ``config.DATA_RAW_DIR``.
    num_contracts:
        Number of contracts to return.  Defaults to ``config.NUM_CONTRACTS`` (50).

    Returns
    -------
    list[ContractRecord]
        Sorted, stable list of contract records ready for preprocessing.
    """
    raw_dir = raw_dir or config.DATA_RAW_DIR
    num_contracts = num_contracts or config.NUM_CONTRACTS

    raw_dir.mkdir(parents=True, exist_ok=True)

    # If the raw directory is empty, attempt a download
    pdfs = sorted(raw_dir.glob("*.pdf"))
    if not pdfs:
        logger.info("No PDFs found in %s — attempting to download CUAD dataset …", raw_dir)
        _download_cuad(raw_dir)
        pdfs = sorted(raw_dir.glob("*.pdf"))

    if not pdfs:
        raise FileNotFoundError(
            f"No PDF files found in {raw_dir} and download failed. "
            "Please download the CUAD dataset manually:\n"
            "  git clone https://github.com/TheAtticusProject/cuad\n"
            "  cp cuad/full_contract_pdf/*.pdf data/raw/"
        )

    logger.info("Found %d PDF(s) in %s", len(pdfs), raw_dir)

    # Stratified sample
    records = _stratified_sample(pdfs, num_contracts)
    logger.info("Selected %d contracts for processing", len(records))
    return records


def load_gold_labels(cuad_csv_path: Path | None = None) -> pd.DataFrame:
    """Load the CUAD master CSV of gold labels.

    Parameters
    ----------
    cuad_csv_path:
        Path to ``CUADv1.csv``.  If not provided the function searches
        ``data/raw/`` for any ``*.csv`` file.

    Returns
    -------
    pd.DataFrame
        Columns include ``Filename`` (or ``Contract Name``) + one column per
        CUAD category with the gold answer text.
    """
    if cuad_csv_path is None:
        candidates = list(config.DATA_RAW_DIR.glob("*.csv"))
        if not candidates:
            raise FileNotFoundError(
                "CUAD gold CSV not found.  Expected a .csv file in data/raw/. "
                "Download from https://zenodo.org/record/4595826"
            )
        cuad_csv_path = candidates[0]
        logger.info("Using gold CSV: %s", cuad_csv_path)

    df = pd.read_csv(cuad_csv_path, low_memory=False)
    logger.info("Loaded gold CSV: %d rows × %d cols", len(df), len(df.columns))
    return df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _stratified_sample(pdfs: list[Path], n: int) -> list[ContractRecord]:
    """Return *n* PDFs stratified by file-size bucket (proxy for length).

    This avoids picking only the shortest (or only the first-alphabetically)
    contracts and ensures the evaluation sample spans the full range.
    """
    if len(pdfs) <= n:
        return [_to_record(p) for p in pdfs]

    # Sort by size and divide into n buckets; pick one per bucket (first).
    pdfs_by_size = sorted(pdfs, key=lambda p: p.stat().st_size)
    bucket_size = len(pdfs_by_size) / n
    sampled: list[Path] = []
    for i in range(n):
        idx = min(int(i * bucket_size), len(pdfs_by_size) - 1)
        sampled.append(pdfs_by_size[idx])

    # De-duplicate (shouldn't happen but guard anyway)
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in sampled:
        if p not in seen:
            seen.add(p)
            unique.append(p)

    # If de-dup reduced count, fill from remaining
    remaining = [p for p in pdfs_by_size if p not in seen]
    for p in remaining:
        if len(unique) >= n:
            break
        unique.append(p)
        seen.add(p)

    return [_to_record(p) for p in sorted(unique)]


def _to_record(pdf_path: Path) -> ContractRecord:
    """Convert a PDF path to a ``ContractRecord`` with a stable ``contract_id``."""
    # Strip extension and sanitize to alphanumeric + underscores
    stem = pdf_path.stem
    contract_id = re.sub(r"[^\w]", "_", stem).strip("_")
    return ContractRecord(contract_id=contract_id, pdf_path=pdf_path)


# ---------------------------------------------------------------------------
# CUAD download
# ---------------------------------------------------------------------------

_CUAD_ZIP_URL = (
    "https://github.com/TheAtticusProject/cuad/archive/refs/heads/main.zip"
)

# The actual PDF files sit inside the zip at this sub-path
_PDF_SUBDIR_IN_ZIP = "cuad-main/full_contract_pdf/"


def _download_cuad(raw_dir: Path) -> None:
    """Download and extract CUAD PDFs into *raw_dir*.

    The CUAD GitHub repo contains full_contract_pdf/ with all 510 PDFs.
    We download the main branch zip (~250 MB) and extract only the PDFs.

    Note: if bandwidth is limited the user can do this manually:
        1. git clone https://github.com/TheAtticusProject/cuad
        2. cp cuad/full_contract_pdf/*.pdf data/raw/
        3. cp cuad/master_clauses.csv data/raw/CUADv1.csv  (optional, for evaluation)
    """
    zip_path = raw_dir / "_cuad_download.zip"
    logger.info("Downloading CUAD from %s … (this may take a few minutes)", _CUAD_ZIP_URL)
    try:
        urllib.request.urlretrieve(_CUAD_ZIP_URL, zip_path)
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        if zip_path.exists():
            zip_path.unlink()
        return

    logger.info("Extracting PDFs from %s …", zip_path)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            pdf_members = [
                m for m in zf.namelist()
                if m.startswith(_PDF_SUBDIR_IN_ZIP) and m.lower().endswith(".pdf")
            ]
            # Also extract the master CSV if present
            csv_members = [
                m for m in zf.namelist()
                if "master_clauses" in m.lower() and m.lower().endswith(".csv")
            ]
            for member in pdf_members + csv_members:
                # Flatten the path — extract directly into raw_dir
                filename = Path(member).name
                dest = raw_dir / filename
                with zf.open(member) as src, open(dest, "wb") as dst:
                    dst.write(src.read())
            logger.info(
                "Extracted %d PDF(s) and %d CSV(s) to %s",
                len(pdf_members), len(csv_members), raw_dir,
            )
    except Exception as exc:
        logger.error("Extraction failed: %s", exc)
    finally:
        if zip_path.exists():
            zip_path.unlink()
            logger.debug("Deleted temporary zip file")
