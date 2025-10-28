from src.core.chunker import BaseChunker
import re

class RecursiveCharacterChunker(BaseChunker):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str) -> list[str]:
        chunks = []
        start = 0
        text_length = len(text)
        while start < text_length:
            max_end = min(start + self.chunk_size, text_length)
            chunk_text = text[start:max_end]

            # Try to find the last sentence boundary within the chunk
            sentence_end = max([m.end() for m in re.finditer(r'[.!?]\s', chunk_text)] or [0])
            if sentence_end > 0 and (start + sentence_end) - start > self.chunk_overlap:
                end = start + sentence_end
            else:
                # Try to find the last whitespace (word boundary)
                word_end = chunk_text.rfind(' ')
                if word_end > 0 and (start + word_end) - start > self.chunk_overlap:
                    end = start + word_end
                else:
                    # Fallback: hard split at chunk_size
                    end = max_end

            chunks.append(text[start:end].strip())
            if end == text_length:
                break
            start = end - self.chunk_overlap if end - self.chunk_overlap > start else end
        return chunks
