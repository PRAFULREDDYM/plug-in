"""Named Entity Recognition stage."""

import re
from unistruct.runtime import Runtime
from unistruct.config import Config
from unistruct.capabilities import ensure_capability, is_offline_mode
from unistruct.model_registry import ModelRegistry


def normalize_ner_word(w: str) -> str:
    """Normalize NER entity text to remove WordPiece artifacts and fix formatting."""
    w = w.replace("##", "")
    w = re.sub(r"\s+", " ", w).strip()
    w = re.sub(r"(?<=\w)(?=[A-Z])", " ", w)
    w = re.sub(r"\s+([.,;:])", r"\1", w)
    return w


def _is_junk_entity(text: str) -> bool:
    """Check if entity should be filtered out as junk."""
    if len(text) < 2:
        return True
    
    if re.match(r'^[\d\s\.,;:!?\-\(\)]+$', text):
        return True
    
    if "##" in text:
        return True
    
    stopwords = {"In", "Of", "The", "A", "An", "And", "Or", "But", "To", "For"}
    if text.strip() in stopwords:
        return True
    
    return False


def run_ner(runtime: Runtime, config: Config, model_registry: ModelRegistry) -> bool:
    """Extract named entities."""
    try:
        if not runtime.text or not runtime.text.strip():
            return True
        
        if config.profile.value in ("tiny", "fast"):
            return _run_regex_ner(runtime)
        
        capability_available, _ = ensure_capability(
            "NER model",
            "ner",
            "named entity recognition",
            size_hint_mb=500,
            yes=config.yes,
            no_download=config.no_download,
        )
        if not capability_available:
            return _run_regex_ner(runtime)
        
        model = model_registry.get_ner_model()
        if model is None:
            return _run_regex_ner(runtime)
        
        try:
            entities = model(runtime.text)
            
            if config.ner_raw:
                try:
                    from transformers import pipeline as transformers_pipeline
                    raw_model = transformers_pipeline(
                        "token-classification",
                        model="dslim/bert-base-NER",
                        device=-1 if model_registry._device == "cpu" else 0,
                        tokenizer="dslim/bert-base-NER",
                    )
                    raw_tokens = raw_model(runtime.text)
                    runtime.metadata["ner_raw"] = raw_tokens
                except Exception:
                    pass
            
            formatted = []
            for entity in entities:
                if isinstance(entity, dict):
                    raw_word = entity.get("word", "")
                    normalized_text = normalize_ner_word(raw_word)
                    
                    if _is_junk_entity(normalized_text):
                        continue
                    
                    formatted.append({
                        "text": normalized_text,
                        "label": entity.get("entity_group", entity.get("entity", "")),
                        "score": float(entity.get("score", 0.0)),
                        "start": int(entity.get("start", 0)) if entity.get("start") is not None else None,
                        "end": int(entity.get("end", 0)) if entity.get("end") is not None else None,
                    })
            
            runtime.metadata["entities"] = formatted
            runtime.mark_stage("ner")
            return True
        
        except Exception as e:
            runtime.add_error("ner", f"Model error: {str(e)}")
            return _run_regex_ner(runtime)
    
    except Exception as e:
        runtime.add_error("ner", str(e))
        return False


def _run_regex_ner(runtime: Runtime) -> bool:
    """Simple regex-based NER."""
    import re
    
    text = runtime.text
    
    emails = re.findall(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text)
    urls = re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text)
    phones = re.findall(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', text)
    
    entities = []
    for email in emails:
        entities.append({"text": email, "label": "EMAIL", "score": 0.9})
    for url in urls:
        entities.append({"text": url, "label": "URL", "score": 0.9})
    for phone in phones:
        entities.append({"text": phone, "label": "PHONE", "score": 0.8})
    
    runtime.metadata["entities"] = entities
    runtime.mark_stage("ner")
    return True
