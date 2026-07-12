"""
preprocessor.py — PDF → normalized text → overlapping chunks.

Processing pipeline per contract
---------------------------------
1. **Extract** raw text from the PDF using ``pdfplumber`` (primary).
   Falls back to ``PyMuPDF`` (fitz) for scanned / complex-layout PDFs.
2. **Normalize** the extracted text:
   - Collapse whitespace / fix soft-hyphenation.
   - Strip repeated page headers / footers (detected heuristically).
   - Remove null bytes and other control characters.
3. **Chunk** the normalized text:
   - Primary strategy: split on detected section headers (numbered sections,
     ALL-CAPS headings, "Section N." patterns).
   - Fallback: fixed-size token chunks (~1800 tokens) with 150-token overlap.
4. **Cache** the result to ``data/processed/<contract_id>.json`` so reruns
   skip re-parsing PDFs (unless the cache is missing or stale).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """A single text segment ready for LLM processing."""
    chunk_id: str
    text: str
    start_char: int
    end_char: int
    section_heading: str = ""

    def word_count(self) -> int:
        return len(self.text.split())


@dataclass
class ProcessedContract:
    """Full pre-processing output for one contract."""
    contract_id: str
    source_pdf: str
    raw_text: str
    normalized_text: str
    chunks: list[Chunk] = field(default_factory=list)

    # ---------------------------------------------------------------------------
    # Serialization helpers
    # ---------------------------------------------------------------------------

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ProcessedContract":
        chunks = [Chunk(**c) for c in d.pop("chunks", [])]
        return cls(**d, chunks=chunks)

    def save(self, processed_dir: Path) -> Path:
        """Persist this contract to ``processed_dir/<contract_id>.json``."""
        processed_dir.mkdir(parents=True, exist_ok=True)
        out_path = processed_dir / f"{self.contract_id}.json"
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)
        logger.debug("Saved processed contract to %s", out_path)
        return out_path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def process_contract(
    pdf_path: Path,
    contract_id: str,
    *,
    processed_dir: Path | None = None,
    force: bool = False,
) -> ProcessedContract:
    """Extract, normalize, and chunk a single PDF.

    Checks the cache first (unless *force* is True).

    Parameters
    ----------
    pdf_path:
        Absolute path to the source PDF file.
    contract_id:
        Stable identifier for this contract.
    processed_dir:
        Directory to cache the processed JSON.  Defaults to
        ``config.DATA_PROCESSED_DIR``.
    force:
        Re-process even if a cache file exists.

    Returns
    -------
    ProcessedContract
        Fully populated processed contract (text + chunks).

    Raises
    ------
    RuntimeError
        If text extraction fails completely (both pdfplumber and PyMuPDF).
    """
    processed_dir = processed_dir or config.DATA_PROCESSED_DIR
    cache_path = processed_dir / f"{contract_id}.json"

    if not force and cache_path.exists():
        try:
            logger.debug("Loading cached contract %s from %s", contract_id, cache_path)
            return load_processed(cache_path)
        except Exception as exc:
            logger.warning("Cache load failed (%s), re-processing: %s", cache_path, exc)

    # --- Step 1: Extract raw text ---
    raw_text = _extract_text(pdf_path, contract_id)

    # --- Step 2: Normalize ---
    normalized_text = _normalize(raw_text)

    # --- Step 3: Chunk ---
    chunks = _chunk(normalized_text, contract_id)

    contract = ProcessedContract(
        contract_id=contract_id,
        source_pdf=str(pdf_path),
        raw_text=raw_text,
        normalized_text=normalized_text,
        chunks=chunks,
    )

    # --- Step 4: Cache ---
    try:
        contract.save(processed_dir)
    except Exception as exc:
        logger.warning("Could not save cache for %s: %s", contract_id, exc)

    return contract


def load_processed(processed_path: Path) -> ProcessedContract:
    """Deserialize a cached ``ProcessedContract`` from JSON.

    Parameters
    ----------
    processed_path:
        Path to the cached ``.json`` file.

    Returns
    -------
    ProcessedContract
    """
    with open(processed_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return ProcessedContract.from_dict(data)


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def _extract_text(pdf_path: Path, contract_id: str) -> str:
    """Extract raw text from *pdf_path*.

    Tries ``pdfplumber`` first; falls back to ``PyMuPDF`` (fitz) if the
    primary extractor returns too little text (likely a scanned/image-only PDF).

    Returns
    -------
    str
        The raw, un-normalized extracted text.

    Raises
    ------
    RuntimeError
        If both extractors fail to produce usable text.
    """
    text = _try_pdfplumber(pdf_path)

    # If pdfplumber returned almost nothing, try PyMuPDF
    if len(text.strip()) < 200:
        logger.warning(
            "[%s] pdfplumber returned very little text (%d chars); trying PyMuPDF",
            contract_id, len(text.strip()),
        )
        text_fitz = _try_pymupdf(pdf_path)
        if len(text_fitz.strip()) > len(text.strip()):
            text = text_fitz
            logger.info("[%s] Using PyMuPDF extraction (%d chars)", contract_id, len(text))
        else:
            logger.warning(
                "[%s] Both extractors returned sparse text — PDF may be scanned/image-only",
                contract_id,
            )

    if not text.strip():
        raise RuntimeError(
            f"[{contract_id}] Text extraction produced no usable content. "
            "The PDF may be image-only (scanned). "
            "Consider pre-processing with an OCR tool (e.g. tesseract)."
        )

    logger.debug("[%s] Extracted %d chars of raw text", contract_id, len(text))
    return text


def _try_pdfplumber(pdf_path: Path) -> str:
    """Attempt text extraction via pdfplumber."""
    try:
        import pdfplumber
        pages: list[str] = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                pages.append(page_text)
        return "\n".join(pages)
    except Exception as exc:
        logger.warning("pdfplumber failed on %s: %s", pdf_path.name, exc)
        return ""


def _try_pymupdf(pdf_path: Path) -> str:
    """Attempt text extraction via PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(pdf_path))
        pages: list[str] = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        return "\n".join(pages)
    except Exception as exc:
        logger.warning("PyMuPDF failed on %s: %s", pdf_path.name, exc)
        return ""


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

# Patterns for header/footer detection: short lines that repeat verbatim
_HEADER_FOOTER_MIN_REPEATS = 3


def _normalize(text: str) -> str:
    """Normalize extracted PDF text.

    Steps
    -----
    1. Remove null bytes and other control characters (except newlines/tabs).
    2. Fix soft-hyphenation (``word-\\n`` → ``word``).
    3. Collapse excessive whitespace within lines.
    4. Remove repeated page-header / page-footer lines.
    5. Collapse excessive blank lines (≥ 3 → 2).
    """
    # 1. Remove control characters except \\t and \\n
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # 2. Fix soft-hyphenation: "word-\nword" → "wordword" (legal text often wraps)
    text = re.sub(r"-\n(\w)", r"\1", text)

    # 3. Collapse horizontal whitespace (spaces/tabs) within each line
    lines = text.split("\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in lines]

    # 4. Remove repeated lines (page headers / footers)
    lines = _strip_repeated_lines(lines)

    # 5. Collapse excessive blank lines
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def _strip_repeated_lines(lines: list[str]) -> list[str]:
    """Remove lines that appear ≥ N times throughout the document (likely headers/footers)."""
    from collections import Counter
    # Count non-empty short lines (< 120 chars — typical header/footer length)
    short_lines = [l for l in lines if 1 < len(l) < 120]
    freq = Counter(short_lines)
    repeated = {line for line, count in freq.items() if count >= _HEADER_FOOTER_MIN_REPEATS}
    if repeated:
        logger.debug("Stripping %d repeated header/footer pattern(s)", len(repeated))
    return [l for l in lines if l not in repeated]


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

# Regex patterns for section headings in legal contracts
_SECTION_HEADING_RE = re.compile(
    r"^("
    r"\d{1,2}[\.\)]\s+[A-Z]"          # "1. TERM", "2) TERMINATION"
    r"|Section\s+\d"                    # "Section 3."
    r"|ARTICLE\s+[IVX\d]"              # "ARTICLE IV"
    r"|[A-Z][A-Z\s]{4,50}$"            # "CONFIDENTIALITY" (all-caps lines ≥ 5 chars)
    r")",
    re.IGNORECASE,
)

# Approximate chars per token (rough heuristic for English legal text)
_CHARS_PER_TOKEN = 4


def _chunk(text: str, contract_id: str) -> list[Chunk]:
    """Split *text* into overlapping chunks for LLM processing.

    Strategy
    --------
    1. Try splitting on detected section headings.
    2. If that produces too few chunks (long document, sparse headings) or
       any chunk is over the token limit, fall back to / augment with
       fixed-size token chunks with overlap.

    Returns
    -------
    list[Chunk]
        Ordered list of chunks.
    """
    # Primary: section-heading splits
    chunks = _split_by_headings(text, contract_id)

    # If primary produced no chunks or any chunk exceeds 2× the target size,
    # use fixed-size chunking instead
    max_chars = config.CHUNK_SIZE_TOKENS * _CHARS_PER_TOKEN * 2
    if not chunks or any(len(c.text) > max_chars for c in chunks):
        logger.debug("[%s] Using token-based chunking (section split inadequate)", contract_id)
        chunks = _split_by_tokens(text, contract_id)

    logger.debug("[%s] Produced %d chunk(s)", contract_id, len(chunks))
    return chunks


def _split_by_headings(text: str, contract_id: str) -> list[Chunk]:
    """Split text on detected section headings."""
    lines = text.split("\n")
    sections: list[tuple[str, str]] = []  # (heading, body)
    current_heading = ""
    current_lines: list[str] = []

    for line in lines:
        if _SECTION_HEADING_RE.match(line.strip()):
            if current_lines:
                sections.append((current_heading, "\n".join(current_lines)))
            current_heading = line.strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_heading, "\n".join(current_lines)))

    if len(sections) < 2:
        return []  # Trigger fallback

    chunks: list[Chunk] = []
    pos = 0
    for idx, (heading, body) in enumerate(sections):
        chunk_text = (f"{heading}\n{body}" if heading else body).strip()
        if not chunk_text:
            continue
        end_pos = pos + len(chunk_text)
        chunks.append(Chunk(
            chunk_id=f"{contract_id}_c{idx}",
            text=chunk_text,
            start_char=pos,
            end_char=end_pos,
            section_heading=heading,
        ))
        pos = end_pos + 1  # +1 for the newline separator

    return chunks


def _split_by_tokens(text: str, contract_id: str) -> list[Chunk]:
    """Fixed-size token-approximate chunks with overlap.

    Uses character counts as a token approximation (4 chars ≈ 1 token for
    English legal text) to avoid requiring ``tiktoken`` at chunking time.
    """
    chunk_size_chars = config.CHUNK_SIZE_TOKENS * _CHARS_PER_TOKEN
    overlap_chars = config.CHUNK_OVERLAP_TOKENS * _CHARS_PER_TOKEN

    chunks: list[Chunk] = []
    start = 0
    idx = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size_chars, text_len)

        # Try to end at a sentence/newline boundary to avoid mid-word cuts
        if end < text_len:
            # Walk backwards up to 200 chars for a newline
            for boundary_char in ("\n\n", "\n", ". ", "! ", "? "):
                bound_idx = text.rfind(boundary_char, start, end)
                if bound_idx != -1 and bound_idx > start + chunk_size_chars // 2:
                    end = bound_idx + len(boundary_char)
                    break

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(Chunk(
                chunk_id=f"{contract_id}_c{idx}",
                text=chunk_text,
                start_char=start,
                end_char=end,
                section_heading="",
            ))
            idx += 1

        next_start = end - overlap_chars
        if next_start <= start:
            next_start = end  # Safety: always advance
        start = next_start

    return chunks
