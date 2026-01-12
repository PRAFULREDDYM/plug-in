"""Clean stage: normalize and clean text."""

import re
from unistruct.runtime import Runtime


def run_clean(runtime: Runtime) -> bool:
    """Clean and normalize text."""
    try:
        if not runtime.text or not runtime.text.strip():
            return True
        
        text = runtime.text
        
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)
        text = text.strip()
        
        if text:
            runtime.text = text
            runtime.mark_stage("clean")
            return True
        else:
            runtime.add_error("clean", "Text became empty after cleaning")
            return False
    
    except Exception as e:
        runtime.add_error("clean", str(e))
        return False
