"""Chunk stage: split text into chunks."""

from typing import List, Dict
from unistruct.runtime import Runtime


def run_chunk(runtime: Runtime) -> bool:
    """Split text into chunks."""
    try:
        if not runtime.text or not runtime.text.strip():
            return True
        
        sentences = _split_sentences(runtime.text)
        
        chunks = []
        current_chunk = []
        current_words = 0
        target_words = 200
        
        for sentence in sentences:
            words = len(sentence.split())
            if current_words + words > target_words and current_chunk:
                chunks.append({
                    "text": " ".join(current_chunk),
                    "word_count": current_words,
                })
                current_chunk = [sentence]
                current_words = words
            else:
                current_chunk.append(sentence)
                current_words += words
        
        if current_chunk:
            chunks.append({
                "text": " ".join(current_chunk),
                "word_count": current_words,
            })
        
        runtime.chunks = chunks
        runtime.mark_stage("chunk")
        return True
    
    except Exception as e:
        runtime.add_error("chunk", str(e))
        return False


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences."""
    import re
    sentences = re.split(r'[.!?]+\s+', text)
    return [s.strip() for s in sentences if s.strip()]
