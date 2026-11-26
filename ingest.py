"""KrishiSahayak - document ingestion (Phase 2: extraction, cleaning, chunking).

This module reads PDF and TXT files, extracts their text, cleans it lightly,
splits it into overlapping chunks, and saves the chunks plus metadata to
``data/processed/`` so they can be inspected.

The Marathi government PDFs are extracted page by page with PyMuPDF. Some of
them were made with a legacy (non-Unicode) Devanagari font, so their text layer
is scrambled (the vowel sign ``ि`` and letters such as ``व``/``प`` are swapped).
The extraction code detects that and repairs the text from the embedded font's
glyph table, then reports any pages that still need a human to review them
(scanned/image-only pages, or legacy fonts that could not be repaired).

What this phase does NOT do (on purpose):

  * it does not create embeddings,
  * it does not write to ChromaDB,
  * it does not call the language model.

Those belong to the next phase.

Supported input formats:

  * ``.pdf`` - text is extracted with PyMuPDF, page by page, so the original
    PDF page number is preserved for every chunk.
  * ``.txt`` - read directly (TXT files have no page numbers).

Quick start (with the virtual environment active, from the project folder):

    python ingest.py
    python ingest.py --input-dir data/pdfs --output-dir data/processed
    python ingest.py --chunk-size 800 --chunk-overlap 120
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

try:
    # PyMuPDF 1.24 and newer provide the "pymupdf" import name.
    import pymupdf
except ImportError:  # pragma: no cover - fallback for older PyMuPDF releases
    import fitz as pymupdf  # type: ignore

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------

# The real government PDFs live in ``data/pdfs``; the fictional samples used for
# early development live in ``data/sample_docs``. The default is the real
# folder, but both can be chosen with ``--input-dir``.
DEFAULT_INPUT_DIR = Path("data/pdfs")
DEFAULT_OUTPUT_DIR = Path("data/processed")
DEFAULT_CHUNK_SIZE = 1000      # characters per chunk
DEFAULT_CHUNK_OVERLAP = 150    # characters shared between neighbouring chunks

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


# ---------------------------------------------------------------------------
# Marathi / Devanagari text repair
# ---------------------------------------------------------------------------
#
# Some Maharashtra government PDFs are produced with a legacy (non-Unicode)
# Devanagari font. Their text layer still contains Devanagari, but the
# characters are scrambled: the "i" vowel sign (ि) and letters such as व / प
# are swapped and some marks are duplicated. For example the correct word
# "ठरविणे" is stored as "ठरपिणे", and "कांदा" as "काांदा".
#
# The glyphs drawn on the page are usually correct, so the real text can be
# recovered by reading each glyph's ID and mapping it back to Unicode through
# the embedded font's own "cmap" table (the PDF's ToUnicode table is the part
# that is wrong). This is a best-effort repair: whenever anything looks
# unreliable we fall back to the normal PyMuPDF extraction, and pages that
# still cannot be trusted are reported for manual review.

_DEVANAGARI_START = 0x0900
_DEVANAGARI_END = 0x097F
_DEVANAGARI_CONSONANTS = frozenset(range(0x0915, 0x093A)) | frozenset(range(0x0958, 0x0960))
_DEVANAGARI_VIRAMA = 0x094D
_DEVANAGARI_I_MATRA = 0x093F
_DEVANAGARI_MARKS = frozenset(range(0x0900, 0x0904)) | frozenset(range(0x093A, 0x0950))

# Font-name snippets that indicate a legacy (non-Unicode) Marathi font. Pages
# that use one of these are reported so a human can double-check them.
LEGACY_FONT_HINTS = (
    "dvot", "surekh", "kruti", "devlys", "shree", "shivaji", "kiran", "agra", "walkman",
)

# A page with fewer cleaned characters than this is treated as having no usable
# text (for example a scanned, image-only page) and is reported for review.
MIN_USABLE_TEXT_CHARS = 5


def _read_sfnt_tables(data: bytes) -> dict:
    """Return the table directory of a TrueType/OpenType font."""
    if len(data) < 12:
        return {}
    table_count = int.from_bytes(data[4:6], "big")
    tables: dict = {}
    for index in range(table_count):
        base = 12 + index * 16
        if base + 16 > len(data):
            break
        tag = data[base:base + 4].decode("latin-1", errors="replace")
        offset = int.from_bytes(data[base + 8:base + 12], "big")
        length = int.from_bytes(data[base + 12:base + 16], "big")
        tables[tag] = (offset, length)
    return tables


def _parse_cmap_format_4(data: bytes, sub: int) -> list:
    """Parse a cmap format-4 sub-table into ``[(code_point, glyph_id), ...]``."""
    if sub + 14 > len(data):
        return []
    seg_count = int.from_bytes(data[sub + 6:sub + 8], "big") // 2
    end_codes = sub + 14
    start_codes = end_codes + seg_count * 2 + 2
    deltas = start_codes + seg_count * 2
    ranges = deltas + seg_count * 2
    pairs: list = []
    for index in range(seg_count):
        end = int.from_bytes(data[end_codes + index * 2:end_codes + index * 2 + 2], "big")
        start = int.from_bytes(data[start_codes + index * 2:start_codes + index * 2 + 2], "big")
        delta = int.from_bytes(data[deltas + index * 2:deltas + index * 2 + 2], "big", signed=True)
        range_offset = int.from_bytes(data[ranges + index * 2:ranges + index * 2 + 2], "big")
        if start == 0xFFFF:
            continue
        for code_point in range(start, end + 1):
            if range_offset == 0:
                glyph_id = (code_point + delta) & 0xFFFF
            else:
                address = ranges + index * 2 + range_offset + (code_point - start) * 2
                if address + 2 > len(data):
                    continue
                glyph_id = int.from_bytes(data[address:address + 2], "big")
                if glyph_id != 0:
                    glyph_id = (glyph_id + delta) & 0xFFFF
            if glyph_id != 0:
                pairs.append((code_point, glyph_id))
    return pairs


def _parse_cmap_format_12(data: bytes, sub: int) -> list:
    """Parse a cmap format-12 sub-table into ``[(code_point, glyph_id), ...]``."""
    if sub + 16 > len(data):
        return []
    group_count = int.from_bytes(data[sub + 12:sub + 16], "big")
    pairs: list = []
    for index in range(group_count):
        base = sub + 16 + index * 12
        if base + 12 > len(data):
            break
        start = int.from_bytes(data[base:base + 4], "big")
        end = int.from_bytes(data[base + 4:base + 8], "big")
        glyph_id = int.from_bytes(data[base + 8:base + 12], "big")
        for code_point in range(start, min(end, start + 0xFFFF) + 1):
            pairs.append((code_point, glyph_id + (code_point - start)))
    return pairs


def parse_cmap_glyph_map(data: bytes) -> dict:
    """Build ``{glyph_id: code_point}`` from an embedded font's cmap table.

    Only the common Unicode sub-tables (formats 4 and 12) are read, which is
    enough for the subset fonts used by these PDFs.
    """
    tables = _read_sfnt_tables(data)
    if "cmap" not in tables:
        return {}

    offset = tables["cmap"][0]
    if offset + 4 > len(data):
        return {}
    subtable_count = int.from_bytes(data[offset + 2:offset + 4], "big")

    pairs: list = []
    for index in range(subtable_count):
        record = offset + 4 + index * 8
        if record + 8 > len(data):
            break
        sub_offset = int.from_bytes(data[record + 4:record + 8], "big")
        sub = offset + sub_offset
        if sub + 2 > len(data):
            continue
        fmt = int.from_bytes(data[sub:sub + 2], "big")
        if fmt == 4:
            pairs.extend(_parse_cmap_format_4(data, sub))
        elif fmt == 12:
            pairs.extend(_parse_cmap_format_12(data, sub))

    glyph_map: dict = {}
    for code_point, glyph_id in pairs:
        glyph_map.setdefault(glyph_id, code_point)
    return glyph_map


def build_font_glyph_maps(document, page, cache: dict) -> tuple[dict, dict]:
    """Return ``(maps_by_font_name, merged_map)`` for the fonts on a page.

    ``maps_by_font_name`` lets each text span be decoded with the font that
    actually drew it, which avoids mixing up glyph IDs from different fonts.
    """
    per_font: dict = {}
    merged: dict = {}
    for font in page.get_fonts(full=True):
        xref = font[0]
        basefont = font[3]
        if xref not in cache:
            table: dict = {}
            try:
                _name, _ext, _subtype, buffer = document.extract_font(xref)
                if buffer:
                    table = parse_cmap_glyph_map(buffer)
            except Exception:  # noqa: BLE001 - a missing font must not stop extraction
                table = {}
            cache[xref] = table
        name = basefont.split("+", 1)[-1]
        target = per_font.setdefault(name, {})
        for glyph_id, code_point in cache[xref].items():
            target.setdefault(glyph_id, code_point)
            merged.setdefault(glyph_id, code_point)
    return per_font, merged


def find_legacy_fonts(document) -> list:
    """Return the legacy (non-Unicode) font names used anywhere in a PDF."""
    names = set()
    for page in document:
        for font in page.get_fonts(full=True):
            names.add(font[3])
    return sorted(name for name in names if any(hint in name.lower() for hint in LEGACY_FONT_HINTS))


def _has_devanagari(text: str) -> bool:
    return any(_DEVANAGARI_START <= ord(character) <= _DEVANAGARI_END for character in text)


def repair_devanagari_codes(codes: list) -> list:
    """Reorder/clean Devanagari code points recovered from glyph IDs.

    The legacy layout stores the ``ि`` vowel sign *before* its consonant, so it
    is moved back after the consonant cluster. Duplicated combining marks are
    collapsed. Text without Devanagari is returned unchanged.
    """
    reordered: list = []
    index = 0
    length = len(codes)
    while index < length:
        code = codes[index]
        if code == _DEVANAGARI_I_MATRA and index + 1 < length and codes[index + 1] in _DEVANAGARI_CONSONANTS:
            cursor = index + 1
            cluster = [codes[cursor]]
            cursor += 1
            while (
                cursor + 1 < length
                and codes[cursor] == _DEVANAGARI_VIRAMA
                and codes[cursor + 1] in _DEVANAGARI_CONSONANTS
            ):
                cluster.extend([codes[cursor], codes[cursor + 1]])
                cursor += 2
            reordered.extend(cluster)
            reordered.append(_DEVANAGARI_I_MATRA)
            index = cursor
        else:
            reordered.append(code)
            index += 1

    deduped: list = []
    for code in reordered:
        if deduped and deduped[-1] == code and code in _DEVANAGARI_MARKS:
            continue
        deduped.append(code)
    return deduped


def _span_glyph_map(span: dict, per_font: dict, merged: dict) -> dict:
    return per_font.get(span.get("font"), merged)


def _count_glyph_mismatches(trace: list, per_font: dict, merged: dict) -> int:
    """Count characters whose glyph ID maps to a different Unicode value."""
    mismatches = 0
    for span in trace:
        glyph_map = _span_glyph_map(span, per_font, merged)
        if not glyph_map:
            continue
        for char in span.get("chars", []):
            unicode_value, glyph_id = char[0], char[1]
            mapped = glyph_map.get(glyph_id)
            if mapped is not None and mapped != unicode_value:
                mismatches += 1
    return mismatches


def _repaired_text_from_trace(trace: list, per_font: dict, merged: dict) -> str:
    """Rebuild page text from glyph IDs, preferring fill runs over stroke runs."""
    by_bbox: dict = {}
    for span in trace:
        chars = span.get("chars", [])
        if not chars:
            continue
        bbox = span.get("bbox", (0, 0, 0, 0))
        key = (round(bbox[0]), round(bbox[1]), round(bbox[2]), round(bbox[3]))
        existing = by_bbox.get(key)
        if existing is None or (existing.get("type") != 0 and span.get("type") == 0):
            by_bbox[key] = span

    spans: list = []
    for span in by_bbox.values():
        glyph_map = _span_glyph_map(span, per_font, merged)
        codes = []
        for char in span["chars"]:
            unicode_value, glyph_id = char[0], char[1]
            codes.append(glyph_map.get(glyph_id, unicode_value))
        text = "".join(chr(code) for code in repair_devanagari_codes(codes))
        bbox = span.get("bbox", (0, 0, 0, 0))
        spans.append((round(bbox[3], 1), bbox[0], text))

    if not spans:
        return ""

    spans.sort(key=lambda item: (item[0], item[1]))
    lines: list = []
    current: list = []
    current_y = None
    for y, _x, text in spans:
        if current_y is None or abs(y - current_y) < 2.0:
            current.append(text)
            if current_y is None:
                current_y = y
        else:
            lines.append("".join(current))
            current = [text]
            current_y = y
    if current:
        lines.append("".join(current))
    return "\n".join(lines)


def extract_pdf_page_text(document, page, font_cache: dict, stats: dict | None = None) -> str:
    """Return one PDF page's text, repairing scrambled Devanagari when needed."""
    normal = page.get_text("text")
    if not _has_devanagari(normal):
        return normal  # nothing to repair; keep PyMuPDF's output untouched

    per_font, merged = build_font_glyph_maps(document, page, font_cache)
    if not merged:
        return normal

    try:
        trace = page.get_texttrace()
    except Exception:  # noqa: BLE001 - fall back to the normal extraction
        return normal

    if _count_glyph_mismatches(trace, per_font, merged) < 3:
        return normal

    repaired = _repaired_text_from_trace(trace, per_font, merged)
    # Only accept the repair when it keeps most of the page's content.
    if repaired and len(repaired) >= 0.5 * len(normal):
        if stats is not None:
            stats["repaired_pages"] = stats.get("repaired_pages", 0) + 1
        return repaired
    return normal


class UnsupportedFormatError(Exception):
    """Raised when a file is neither a supported PDF nor a TXT file."""


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def read_text_file(path: Path) -> str:
    """Read a text file, trying a few common encodings before giving up."""
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    # Last resort: never crash on unusual bytes, just replace them.
    return path.read_text(encoding="utf-8", errors="replace")


def extract_pages_from_pdf(path: Path, stats: dict | None = None) -> list[tuple[int, str]]:
    """Return ``[(page_number, text), ...]`` for a PDF.

    Page numbers are 1-based and match the real PDF pages, so every chunk can
    later be traced back to the page it came from.

    When ``stats`` is given, the legacy fonts found in the document are recorded
    under ``stats["legacy_fonts"]``.
    """
    pages: list[tuple[int, str]] = []
    with pymupdf.open(str(path)) as document:
        if stats is not None:
            stats["legacy_fonts"] = find_legacy_fonts(document)
        font_cache: dict = {}
        for page_number, page in enumerate(document, start=1):
            pages.append(
                (page_number, extract_pdf_page_text(document, page, font_cache, stats))
            )
    return pages


def extract_pages_from_txt(path: Path) -> list[tuple[int | None, str]]:
    """Return ``[(None, text)]`` for a TXT file (TXT files have no pages)."""
    return [(None, read_text_file(path))]


def extract_pages(path: Path, stats: dict | None = None) -> list[tuple[int | None, str]]:
    """Dispatch to the correct extractor, or raise ``UnsupportedFormatError``."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pages_from_pdf(path, stats)
    if suffix == ".txt":
        return extract_pages_from_txt(path)
    raise UnsupportedFormatError(f"Unsupported file format: {path.name}")


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Lightly normalise text without losing meaning.

    Only whitespace and invisible characters are changed. The following are
    deliberately preserved because they matter for farmer advisories:

      * dates (``15 August 2025``),
      * numbers and amounts (``2 hectares``, ``Rs. 6000``),
      * eligibility conditions,
      * negations and mandatory words (``not``, ``no``, ``only``, ``must``),
      * punctuation and letter case.
    """
    if not text:
        return ""

    # Uniform line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace non-breaking spaces with normal spaces.
    text = text.replace("\u00a0", " ")

    # Replace tabs with a single space.
    text = text.replace("\t", " ")

    # Drop invisible control characters, keeping normal text and newlines.
    text = "".join(
        character if (character == "\n" or character >= " ") else " "
        for character in text
    )

    # Collapse runs of spaces and strip each line, but keep line breaks.
    lines = [re.sub(r" {2,}", " ", line).strip() for line in text.split("\n")]

    # Collapse three or more blank lines into a single blank line.
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))

    return text.strip()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split ``text`` into overlapping chunks of roughly ``chunk_size`` chars.

    ``chunk_overlap`` characters are repeated at the start of the next chunk so
    that a sentence split across a boundary is not lost. Chunks are trimmed to
    whole words where possible.

    Raises ``ValueError`` for invalid settings.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must not be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    length = len(text)
    start = 0

    while start < length:
        end = min(start + chunk_size, length)

        # Prefer to end at a space so words are not cut in half.
        if end < length:
            space = text.rfind(" ", start, end)
            if space > start:
                end = space

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        # Move forward, keeping a small overlap and always making progress.
        next_start = end - chunk_overlap
        start = next_start if next_start > start else end

    return chunks


# ---------------------------------------------------------------------------
# Processing one file
# ---------------------------------------------------------------------------

def build_chunks_for_file(
    path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    stats: dict | None = None,
) -> list[dict]:
    """Extract, clean and chunk one file.

    Returns a list of chunk dictionaries. Each dictionary records:

      * ``document``    - the source file name,
      * ``page``        - 1-based PDF page number, or ``None`` for TXT files,
      * ``chunk_index`` - 0-based position of the chunk within the document,
      * ``char_count``  - length of the chunk text,
      * ``text``        - the chunk text itself.

    When ``stats`` is given it is filled in with extraction-quality details:

      * ``pages_total``       - PDF pages seen,
      * ``pages_without_text``- page numbers with no usable text (scanned/
                                image-only pages),
      * ``legacy_fonts``      - legacy (non-Unicode) font names found,
      * ``repaired_pages``    - pages whose scrambled Devanagari was repaired.

    Reading/extraction errors are allowed to propagate; the batch runner catches
    them so one bad file cannot stop everything else.
    """
    if stats is not None:
        stats.setdefault("pages_total", 0)
        stats.setdefault("pages_without_text", [])
        stats.setdefault("legacy_fonts", [])
        stats.setdefault("repaired_pages", 0)

    chunks: list[dict] = []
    chunk_index = 0

    for page_number, raw_text in extract_pages(path, stats):
        if stats is not None and page_number is not None:
            stats["pages_total"] = stats.get("pages_total", 0) + 1

        cleaned_page = clean_text(raw_text)
        if not cleaned_page or len(cleaned_page) < MIN_USABLE_TEXT_CHARS:
            # Empty page, or a page without usable extractable text (for
            # example a scanned/image-only page). Report it, do not chunk it.
            if stats is not None and page_number is not None:
                stats.setdefault("pages_without_text", []).append(page_number)
            continue

        for piece in chunk_text(cleaned_page, chunk_size, chunk_overlap):
            chunks.append(
                {
                    "document": path.name,
                    "page": page_number,
                    "chunk_index": chunk_index,
                    "char_count": len(piece),
                    "text": piece,
                }
            )
            chunk_index += 1

    return chunks


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def find_document_files(input_dir: Path) -> tuple[list[Path], list[Path]]:
    """Return ``(supported_files, unsupported_files)`` found in ``input_dir``.

    Hidden files (for example ``.gitkeep``) are ignored completely.
    """
    supported: list[Path] = []
    unsupported: list[Path] = []

    for path in sorted(input_dir.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() in SUPPORTED_EXTENSIONS:
            supported.append(path)
        else:
            unsupported.append(path)

    return supported, unsupported


def write_chunks_jsonl(chunks: list[dict], output_path: Path) -> None:
    """Write chunks as JSON Lines (one JSON object per line)."""
    with Path(output_path).open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def run_ingestion(
    input_dir: Path | str = DEFAULT_INPUT_DIR,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict:
    """Process every supported file in ``input_dir`` and save the chunks.

    Returns a summary dictionary. Individual file errors are collected instead
    of stopping the whole batch.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must not be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "files_processed": 0,
        "files_with_errors": 0,
        "files_skipped_unsupported": 0,
        "total_chunks": 0,
        "documents": [],
        "documents_needing_review": [],
        "errors": [],
        "skipped_unsupported": [],
    }

    supported_files, unsupported_files = find_document_files(input_dir)
    summary["skipped_unsupported"] = [path.name for path in unsupported_files]
    summary["files_skipped_unsupported"] = len(unsupported_files)

    all_chunks: list[dict] = []

    for path in supported_files:
        stats: dict = {}
        try:
            file_chunks = build_chunks_for_file(path, chunk_size, chunk_overlap, stats)
        except Exception as error:  # noqa: BLE001 - keep the batch alive
            summary["files_with_errors"] += 1
            summary["errors"].append(
                {"file": path.name, "error": f"{type(error).__name__}: {error}"}
            )
            continue

        pages_total = stats.get("pages_total") or None
        pages_without_text = stats.get("pages_without_text") or []
        legacy_fonts = stats.get("legacy_fonts") or []
        repaired_pages = stats.get("repaired_pages") or 0
        needs_review = bool(pages_without_text or legacy_fonts)

        if not file_chunks:
            # Empty file, or a file with no extractable text.
            summary["documents"].append(
                {
                    "document": path.name,
                    "chunks": 0,
                    "pages": pages_total,
                    "note": "no extractable text",
                    "pages_total": pages_total,
                    "pages_without_text": pages_without_text,
                    "legacy_fonts": legacy_fonts,
                    "repaired_pages": repaired_pages,
                    "needs_review": True,
                }
            )
            continue

        summary["files_processed"] += 1
        summary["total_chunks"] += len(file_chunks)
        pages = sorted({c["page"] for c in file_chunks if c["page"] is not None})
        summary["documents"].append(
            {
                "document": path.name,
                "chunks": len(file_chunks),
                "pages": pages if pages else None,
                "note": None,
                "pages_total": pages_total,
                "pages_without_text": pages_without_text,
                "legacy_fonts": legacy_fonts,
                "repaired_pages": repaired_pages,
                "needs_review": needs_review,
            }
        )
        all_chunks.extend(file_chunks)

    summary["documents_needing_review"] = [
        document["document"] for document in summary["documents"] if document.get("needs_review")
    ]

    chunks_path = output_dir / "chunks.jsonl"
    write_chunks_jsonl(all_chunks, chunks_path)
    summary["chunks_file"] = str(chunks_path)

    summary_path = output_dir / "ingest_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary["summary_file"] = str(summary_path)

    return summary


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

def print_summary(summary: dict) -> None:
    """Print a readable summary of an ingestion run."""
    print("=" * 70)
    print("KrishiSahayak - document ingestion")
    print("=" * 70)
    print(f"Input directory : {summary['input_dir']}")
    print(f"Output directory: {summary['output_dir']}")
    print(f"Chunk size      : {summary['chunk_size']} characters")
    print(f"Chunk overlap   : {summary['chunk_overlap']} characters")
    print()

    print(f"Files processed : {summary['files_processed']}")
    print(f"Total chunks    : {summary['total_chunks']}")

    print(f"Skipped (unsupported format): {summary['files_skipped_unsupported']}")
    for name in summary["skipped_unsupported"]:
        print(f"  - {name}")

    print(f"Files with errors: {summary['files_with_errors']}")
    for item in summary["errors"]:
        print(f"  - {item['file']}: {item['error']}")

    print()
    print("Per document:")
    if not summary["documents"]:
        print("  (no supported documents found)")
    for document in summary["documents"]:
        pages = f", pages {document['pages']}" if document.get("pages") else ""
        note = f" ({document['note']})" if document.get("note") else ""
        print(f"  - {document['document']}: {document['chunks']} chunk(s){pages}{note}")
        if document.get("repaired_pages"):
            print(f"      text repaired from a legacy font on {document['repaired_pages']} page(s)")
        if document.get("pages_without_text"):
            print(f"      pages with no usable text (review): {document['pages_without_text']}")
        if document.get("legacy_fonts"):
            print(f"      legacy fonts (review): {', '.join(document['legacy_fonts'])}")

    review = summary.get("documents_needing_review") or []
    print()
    print(f"Documents needing manual review: {len(review)}")
    for name in review:
        print(f"  - {name}")

    print()
    print(f"Chunks saved to : {summary['chunks_file']}")
    print(f"Summary saved to: {summary['summary_file']}")
    print("=" * 70)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the ingestion and print the summary."""
    parser = argparse.ArgumentParser(
        description="Extract, clean and chunk KrishiSahayak source documents."
    )
    parser.add_argument(
        "--input-dir",
        default=str(DEFAULT_INPUT_DIR),
        help="Folder containing PDF/TXT files (default: data/pdfs)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Folder for chunks.jsonl and ingest_summary.json (default: data/processed)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Characters per chunk (default: 1000)",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Characters shared between chunks (default: 150)",
    )
    args = parser.parse_args(argv)

    try:
        summary = run_ingestion(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}")
        return 1

    print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
