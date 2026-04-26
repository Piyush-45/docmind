import re
from typing import List
from dataclasses import dataclass

@dataclass
class Chunk:
    text: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict

class SemanticChunker:
    """
    Splits text on semantic boundaries — paragraph breaks, section headers,
    sentence endings — rather than fixed token counts.
    This preserves meaning that fixed chunking destroys.
    """

    def __init__(self, max_chunk_size: int = 512, overlap_sentences: int = 2):
        self.max_chunk_size = max_chunk_size
        self.overlap_sentences = overlap_sentences

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using regex."""
        pattern = r'(?<=[.!?])\s+(?=[A-Z])'
        sentences = re.split(pattern, text.strip())
        return [s.strip() for s in sentences if s.strip()]

    def _split_into_paragraphs(self, text: str) -> List[str]:
        """Split on double newlines — natural document breaks."""
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]

    def _is_section_header(self, text: str) -> bool:
        """Detect section headers — short lines, often numbered or ALL CAPS."""
        text = text.strip()
        if len(text) > 150:
            return False
        patterns = [
            r'^\d+[\.\)]\s+\w+',          # "1. Introduction"
            r'^[A-Z][A-Z\s]{3,50}$',       # "INTRODUCTION"
            r'^#{1,6}\s+\w+',              # Markdown headers
            r'^(Section|Chapter|Part)\s+', # Explicit section words
        ]
        return any(re.match(p, text) for p in patterns)

    def _word_count(self, text: str) -> int:
        return len(text.split())

    def chunk(self, text: str, doc_metadata: dict) -> List[Chunk]:
        """
        Main chunking logic:
        1. Split into paragraphs
        2. Group paragraphs into chunks respecting max size
        3. Add sentence-level overlap between chunks
        4. Preserve section headers as context
        """
        paragraphs = self._split_into_paragraphs(text)

        chunks = []
        current_chunk_paras = []
        current_word_count = 0
        char_pos = 0
        chunk_index = 0
        last_sentences = []  # for overlap

        for para in paragraphs:
            para_word_count = self._word_count(para)
            is_header = self._is_section_header(para)

            # If adding this paragraph exceeds limit, flush current chunk
            if (current_word_count + para_word_count > self.max_chunk_size
                    and current_chunk_paras):

                chunk_text = "\n\n".join(current_chunk_paras)

                # Add overlap from previous chunk
                overlap_text = " ".join(last_sentences)
                if overlap_text and not chunk_text.startswith(overlap_text):
                    chunk_text = overlap_text + "\n\n" + chunk_text

                chunks.append(Chunk(
                    text=chunk_text,
                    chunk_index=chunk_index,
                    start_char=char_pos,
                    end_char=char_pos + len(chunk_text),
                    metadata={
                        **doc_metadata,
                        "chunk_index": chunk_index,
                        "word_count": self._word_count(chunk_text),
                        "has_header": any(self._is_section_header(p) for p in current_chunk_paras),
                    }
                ))

                # Save last N sentences for overlap
                all_sentences = self._split_into_sentences(chunk_text)
                last_sentences = all_sentences[-self.overlap_sentences:]

                char_pos += len(chunk_text)
                chunk_index += 1
                current_chunk_paras = []
                current_word_count = 0

            # If paragraph itself is too large, split by sentences
            if para_word_count > self.max_chunk_size:
                sentences = self._split_into_sentences(para)
                sent_buffer = []
                sent_word_count = 0

                for sent in sentences:
                    sw = self._word_count(sent)
                    if sent_word_count + sw > self.max_chunk_size and sent_buffer:
                        chunk_text = " ".join(sent_buffer)
                        chunks.append(Chunk(
                            text=chunk_text,
                            chunk_index=chunk_index,
                            start_char=char_pos,
                            end_char=char_pos + len(chunk_text),
                            metadata={
                                **doc_metadata,
                                "chunk_index": chunk_index,
                                "word_count": self._word_count(chunk_text),
                                "has_header": False,
                            }
                        ))
                        last_sentences = sent_buffer[-self.overlap_sentences:]
                        char_pos += len(chunk_text)
                        chunk_index += 1
                        sent_buffer = list(last_sentences)
                        sent_word_count = sum(self._word_count(s) for s in sent_buffer)

                    sent_buffer.append(sent)
                    sent_word_count += sw

                if sent_buffer:
                    current_chunk_paras.append(" ".join(sent_buffer))
                    current_word_count += sent_word_count
            else:
                current_chunk_paras.append(para)
                current_word_count += para_word_count

        # Flush remaining
        if current_chunk_paras:
            chunk_text = "\n\n".join(current_chunk_paras)
            if last_sentences:
                overlap_text = " ".join(last_sentences)
                if not chunk_text.startswith(overlap_text):
                    chunk_text = overlap_text + "\n\n" + chunk_text

            chunks.append(Chunk(
                text=chunk_text,
                chunk_index=chunk_index,
                start_char=char_pos,
                end_char=char_pos + len(chunk_text),
                metadata={
                    **doc_metadata,
                    "chunk_index": chunk_index,
                    "word_count": self._word_count(chunk_text),
                    "has_header": any(self._is_section_header(p) for p in current_chunk_paras),
                }
            ))

        return chunks
