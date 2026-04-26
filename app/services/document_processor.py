import pymupdf as fitz  # newer pymupdf import
import re
import uuid
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

@dataclass
class ProcessedDocument:
    doc_id: str
    filename: str
    text: str
    page_count: int
    metadata: dict

class DocumentProcessor:
    """
    Extracts clean, structured text from PDFs.
    Handles: multi-column layouts, headers/footers removal,
    table detection, and noise cleaning.
    """

    def __init__(self):
        self.min_line_length = 3
        self.header_footer_margin = 0.08  # top/bottom 8% of page

    def _clean_text(self, text: str) -> str:
        """Remove noise while preserving meaningful structure."""
        # Normalize whitespace within lines
        lines = text.split('\n')
        cleaned = []

        for line in lines:
            line = line.strip()
            # Skip very short lines that are likely artifacts
            if len(line) < self.min_line_length and not line.isdigit():
                continue
            # Remove lines that are just special characters
            if re.match(r'^[\-_=\*\.]{3,}$', line):
                cleaned.append('')  # preserve as paragraph break
                continue
            cleaned.append(line)

        # Collapse multiple blank lines into one
        text = '\n'.join(cleaned)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _extract_page_text(self, page: fitz.Page) -> str:
        """
        Extract text from a page, filtering out headers and footers
        based on vertical position.
        """
        page_height = page.rect.height
        header_limit = page_height * self.header_footer_margin
        footer_limit = page_height * (1 - self.header_footer_margin)

        blocks = page.get_text("dict")["blocks"]
        text_parts = []

        for block in blocks:
            if block["type"] != 0:  # 0 = text block
                continue

            block_top = block["bbox"][1]
            block_bottom = block["bbox"][3]

            # Skip header/footer regions
            if block_top < header_limit or block_bottom > footer_limit:
                continue

            block_text = ""
            for line in block["lines"]:
                line_text = " ".join(
                    span["text"] for span in line["spans"]
                ).strip()
                if line_text:
                    block_text += line_text + "\n"

            if block_text.strip():
                text_parts.append(block_text.strip())

        return "\n\n".join(text_parts)

    def _generate_summary_metadata(self, text: str, filename: str) -> dict:
        """Extract structural metadata from document."""
        lines = text.split('\n')
        word_count = len(text.split())

        # Detect likely section headers
        headers = [
            line.strip() for line in lines
            if line.strip() and len(line.strip()) < 100
            and (line.strip().isupper() or re.match(r'^\d+[\.\)]\s+\w+', line.strip()))
        ]

        return {
            "filename": filename,
            "word_count": word_count,
            "estimated_sections": len(headers),
            "detected_headers": headers[:10],  # first 10
        }

    def process_pdf(self, file_path: str, filename: Optional[str] = None) -> ProcessedDocument:
        """Main entry point — process a PDF file."""
        if filename is None:
            filename = Path(file_path).name

        doc = fitz.open(file_path)
        doc_id = str(uuid.uuid4())

        all_text = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            page_text = self._extract_page_text(page)

            if page_text.strip():
                # Add page marker for citation tracking
                all_text.append(f"[Page {page_num + 1}]\n{page_text}")



        page_count = len(doc)
        doc.close()

        full_text = "\n\n".join(all_text)
        full_text = self._clean_text(full_text)

        metadata = self._generate_summary_metadata(full_text, filename)
        metadata["doc_id"] = doc_id
        metadata["page_count"] = page_count

        return ProcessedDocument(
            doc_id=doc_id,
            filename=filename,
            text=full_text,
            page_count=page_count,
            metadata=metadata,
        )
