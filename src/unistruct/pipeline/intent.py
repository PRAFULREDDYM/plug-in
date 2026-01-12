"""Intent detection stage (placeholder)."""

from unistruct.runtime import Runtime


def run_intent(runtime: Runtime, config) -> bool:
    """Detect intent (placeholder implementation)."""
    try:
        if not runtime.text or not runtime.text.strip():
            return True
        
        text_lower = runtime.text.lower()
        intents = []
        
        if any(word in text_lower for word in ["question", "what", "how", "why", "?"]):
            intents.append("question")
        if any(word in text_lower for word in ["request", "please", "can you", "could you"]):
            intents.append("request")
        if any(word in text_lower for word in ["inform", "information", "about", "details"]):
            intents.append("inform")
        
        runtime.metadata["detected_intents"] = intents if intents else ["unknown"]
        runtime.mark_stage("intent")
        return True
    
    except Exception as e:
        runtime.add_error("intent", str(e))
        return False
