"""Language detection stage."""

from unistruct.runtime import Runtime
from unistruct.capabilities import ensure_capability


def run_lang(runtime: Runtime, config) -> bool:
    """Detect language of text."""
    try:
        if not runtime.text or not runtime.text.strip():
            return True
        
        try:
            import langid
            lang, confidence = langid.classify(runtime.text)
            runtime.metadata["detected_language"] = lang
            runtime.metadata["language_confidence"] = confidence
            runtime.mark_stage("lang")
            return True
        except ImportError:
            runtime.metadata["detected_language"] = "en"
            runtime.metadata["language_confidence"] = 0.5
            runtime.mark_stage("lang")
            return True
    
    except Exception as e:
        runtime.add_error("lang", str(e))
        return False
