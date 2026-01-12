"""Model registry with lazy loading."""

from typing import Optional, Dict, Any
import os


class ModelRegistry:
    """Registry for lazy-loaded models."""
    
    def __init__(self):
        self._models: Dict[str, Any] = {}
        self._device: str = "cpu"
    
    def set_device(self, device: str):
        """Set device for model loading."""
        self._device = device
    
    def get_ner_model(self) -> Optional[Any]:
        """Get NER model (lazy load)."""
        if "ner" in self._models:
            return self._models["ner"]
        
        try:
            import transformers
            import torch
        except ImportError:
            return None
        
        os.environ.setdefault("HF_HUB_OFFLINE", "0")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")
        
        try:
            from transformers import pipeline
            model = pipeline(
                "token-classification",
                model="dslim/bert-base-NER",
                device=-1 if self._device == "cpu" else 0,
                tokenizer="dslim/bert-base-NER",
                aggregation_strategy="simple",
            )
            self._models["ner"] = model
            return model
        except Exception:
            return None
    
    def get_embedding_model(self) -> Optional[Any]:
        """Get embedding model (lazy load)."""
        if "embed" in self._models:
            return self._models["embed"]
        
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            return None
        
        os.environ.setdefault("HF_HUB_OFFLINE", "0")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")
        
        try:
            device = "cpu" if self._device == "cpu" else self._device
            model = SentenceTransformer(
                "all-MiniLM-L6-v2",
                device=device,
            )
            self._models["embed"] = model
            return model
        except Exception:
            return None
    
    def get_asr_model(self) -> Optional[Any]:
        """Get ASR model (lazy load)."""
        if "asr" in self._models:
            return self._models["asr"]
        
        try:
            import whisper
        except ImportError:
            return None
        
        try:
            model = whisper.load_model("base")
            self._models["asr"] = model
            return model
        except Exception:
            return None
    
    def clear_cache(self):
        """Clear model cache."""
        self._models.clear()
