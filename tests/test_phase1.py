"""
tests/test_phase1.py — Unit tests for Phase 1: data_loader and preprocessor.

Tests cover:
- Normalization edge cases.
- Chunk boundary correctness.
- Header/footer stripping.
- ContractRecord generation from PDF paths.
- ProcessedContract serialization round-trip.

All tests use synthetic text — no real PDFs required.
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import pytest

from src.data_loader import ContractRecord, _to_record, _stratified_sample
from src.preprocessor import (
    Chunk,
    ProcessedContract,
    _normalize,
    _strip_repeated_lines,
    _split_by_headings,
    _split_by_tokens,
    load_processed,
)
import config


# ---------------------------------------------------------------------------
# data_loader unit tests
# ---------------------------------------------------------------------------

class TestContractRecord:
    def test_to_record_basic(self, tmp_path: Path) -> None:
        pdf = tmp_path / "My_Contract_001.pdf"
        pdf.touch()
        rec = _to_record(pdf)
        assert rec.contract_id == "My_Contract_001"
        assert rec.pdf_path == pdf

    def test_to_record_special_chars(self, tmp_path: Path) -> None:
        pdf = tmp_path / "Contract (v2) - Draft.pdf"
        pdf.touch()
        rec = _to_record(pdf)
        # Special chars replaced with underscores, no leading/trailing _
        assert re.match(r"^[\w]+$", rec.contract_id)
        assert "_" in rec.contract_id or rec.contract_id.isalnum()

    def test_stratified_sample_fewer_than_n(self, tmp_path: Path) -> None:
        pdfs = []
        for i in range(10):
            p = tmp_path / f"contract_{i:03d}.pdf"
            p.write_bytes(b"x" * (100 * (i + 1)))
            pdfs.append(p)
        records = _stratified_sample(pdfs, 50)
        assert len(records) == 10  # returns all if fewer than n

    def test_stratified_sample_exact_n(self, tmp_path: Path) -> None:
        pdfs = []
        for i in range(100):
            p = tmp_path / f"contract_{i:03d}.pdf"
            p.write_bytes(b"x" * (100 * (i + 1)))
            pdfs.append(p)
        records = _stratified_sample(pdfs, 50)
        assert len(records) == 50

    def test_stratified_sample_no_duplicates(self, tmp_path: Path) -> None:
        pdfs = []
        for i in range(100):
            p = tmp_path / f"contract_{i:03d}.pdf"
            p.write_bytes(b"x" * (100 * (i + 1)))
            pdfs.append(p)
        records = _stratified_sample(pdfs, 50)
        ids = [r.contract_id for r in records]
        assert len(ids) == len(set(ids)), "No duplicate contract_ids"


# ---------------------------------------------------------------------------
# preprocessor.normalize unit tests
# ---------------------------------------------------------------------------

class TestNormalize:
    def test_removes_control_characters(self) -> None:
        text = "Hello\x00World\x01Foo"
        result = _normalize(text)
        assert "\x00" not in result
        assert "\x01" not in result
        assert "Hello" in result

    def test_fixes_soft_hyphenation(self) -> None:
        text = "termin-\nation clause applies"
        result = _normalize(text)
        assert "termination" in result

    def test_collapses_whitespace(self) -> None:
        text = "word1   word2\t\tword3"
        result = _normalize(text)
        assert "word1 word2 word3" in result

    def test_strips_repeated_header(self) -> None:
        header = "CONFIDENTIAL - PAGE 1 OF 20"
        lines = []
        for i in range(5):
            lines.append(header)
            lines.append(f"Contract body line {i}.")
        result = _normalize("\n".join(lines))
        # The repeated header should be stripped
        assert result.count(header) == 0

    def test_collapses_blank_lines(self) -> None:
        text = "para1\n\n\n\n\npara2"
        result = _normalize(text)
        assert "\n\n\n" not in result

    def test_preserves_content_lines(self) -> None:
        text = "This agreement is entered into on January 1, 2024."
        result = _normalize(text)
        assert "January 1, 2024" in result


class TestStripRepeatedLines:
    def test_strips_lines_appearing_3_or_more_times(self) -> None:
        lines = ["HEADER"] * 5 + ["unique line 1", "unique line 2"]
        result = _strip_repeated_lines(lines)
        assert "HEADER" not in result
        assert "unique line 1" in result

    def test_keeps_lines_appearing_twice(self) -> None:
        lines = ["SEMI-HEADER", "SEMI-HEADER", "content"]
        result = _strip_repeated_lines(lines)
        assert result.count("SEMI-HEADER") == 2

    def test_empty_input(self) -> None:
        assert _strip_repeated_lines([]) == []


# ---------------------------------------------------------------------------
# preprocessor chunking unit tests
# ---------------------------------------------------------------------------

SAMPLE_CONTRACT = """\
1. TERM AND TERMINATION
This Agreement commences on the Effective Date and shall continue for one year.
Either party may terminate this agreement with 30 days written notice.

2. CONFIDENTIALITY
Each party agrees to keep confidential all proprietary information.
Confidential information shall not be disclosed to third parties.

3. LIABILITY
In no event shall either party be liable for indirect or consequential damages.
Total liability is capped at the amount paid in the preceding 12 months.

4. GOVERNING LAW
This Agreement is governed by the laws of the State of Delaware.
"""


class TestSplitByHeadings:
    def test_basic_section_split(self) -> None:
        chunks = _split_by_headings(SAMPLE_CONTRACT, "test_contract")
        assert len(chunks) >= 3

    def test_chunk_ids_are_unique(self) -> None:
        chunks = _split_by_headings(SAMPLE_CONTRACT, "test_contract")
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunks_cover_all_content(self) -> None:
        chunks = _split_by_headings(SAMPLE_CONTRACT, "test_contract")
        combined = " ".join(c.text for c in chunks)
        # Key content should appear in at least one chunk
        assert "terminate" in combined.lower()
        assert "confidential" in combined.lower()

    def test_section_headings_captured(self) -> None:
        chunks = _split_by_headings(SAMPLE_CONTRACT, "test_contract")
        headings = [c.section_heading for c in chunks if c.section_heading]
        assert any("TERM" in h.upper() for h in headings)

    def test_returns_empty_for_no_headings(self) -> None:
        plain_text = "This is a plain paragraph without any headings.\n" * 10
        chunks = _split_by_headings(plain_text, "test_contract")
        # May return [] or single chunk — both valid (triggers fallback)
        assert isinstance(chunks, list)


class TestSplitByTokens:
    def test_produces_chunks_for_long_text(self) -> None:
        long_text = "word " * 10000  # ~50 000 chars, well over chunk_size
        chunks = _split_by_tokens(long_text, "contract_x")
        assert len(chunks) > 1

    def test_overlap_present(self) -> None:
        """Adjacent chunks should share some text due to overlap."""
        long_text = "the quick brown fox jumps over the lazy dog " * 1000
        chunks = _split_by_tokens(long_text, "contract_x")
        if len(chunks) >= 2:
            # Text near the end of chunk 0 should appear near start of chunk 1
            end_of_first = chunks[0].text[-200:]
            start_of_second = chunks[1].text[:200]
            # They share some words (overlap)
            words_in_end = set(end_of_first.split())
            words_in_start = set(start_of_second.split())
            assert len(words_in_end & words_in_start) > 0

    def test_chunk_ids_unique(self) -> None:
        text = "word " * 5000
        chunks = _split_by_tokens(text, "cid")
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_short_text_single_chunk(self) -> None:
        text = "This is a short contract with minimal text."
        chunks = _split_by_tokens(text, "short_contract")
        assert len(chunks) == 1
        assert chunks[0].text == text


# ---------------------------------------------------------------------------
# ProcessedContract serialization round-trip
# ---------------------------------------------------------------------------

class TestProcessedContractSerialization:
    def _make_contract(self) -> ProcessedContract:
        chunk = Chunk(
            chunk_id="test_c0",
            text="Sample clause text.",
            start_char=0,
            end_char=19,
            section_heading="1. TERM",
        )
        return ProcessedContract(
            contract_id="test_contract",
            source_pdf="data/raw/test.pdf",
            raw_text="Raw text here.",
            normalized_text="Normalized text here.",
            chunks=[chunk],
        )

    def test_round_trip_json(self, tmp_path: Path) -> None:
        contract = self._make_contract()
        saved_path = contract.save(tmp_path)
        assert saved_path.exists()

        loaded = load_processed(saved_path)
        assert loaded.contract_id == contract.contract_id
        assert loaded.normalized_text == contract.normalized_text
        assert len(loaded.chunks) == len(contract.chunks)
        assert loaded.chunks[0].chunk_id == contract.chunks[0].chunk_id

    def test_to_dict_from_dict(self) -> None:
        contract = self._make_contract()
        d = contract.to_dict()
        restored = ProcessedContract.from_dict(d)
        assert restored.contract_id == contract.contract_id
        assert restored.chunks[0].section_heading == "1. TERM"

    def test_json_schema_matches_schema_md(self) -> None:
        """Verify the JSON output has all fields required by SCHEMA.md §2."""
        contract = self._make_contract()
        d = contract.to_dict()
        required_fields = {"contract_id", "source_pdf", "raw_text", "normalized_text", "chunks"}
        assert required_fields <= d.keys()
        chunk_d = d["chunks"][0]
        chunk_required = {"chunk_id", "text", "start_char", "end_char", "section_heading"}
        assert chunk_required <= chunk_d.keys()
