"""JSON serialization utilities for converting non-JSON types."""

from pathlib import Path
from typing import Any


def to_jsonable(obj: Any) -> Any:
    """Recursively convert an object to JSON-serializable types."""
    if obj is None:
        return None
    
    try:
        import numpy as np
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.floating, np.integer)):
            return float(obj) if isinstance(obj, np.floating) else int(obj)
        elif isinstance(obj, np.generic):
            return obj.item()
    except ImportError:
        pass
    
    try:
        import torch
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
    except ImportError:
        pass
    
    if isinstance(obj, Path):
        return str(obj)
    
    if isinstance(obj, bytes):
        try:
            return obj.decode('utf-8')
        except UnicodeDecodeError:
            import base64
            return base64.b64encode(obj).decode('ascii')
    
    if isinstance(obj, dict):
        return {key: to_jsonable(value) for key, value in obj.items()}
    
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(item) for item in obj]
    
    if isinstance(obj, set):
        return [to_jsonable(item) for item in sorted(obj)]
    
    try:
        import numpy as np
        if isinstance(obj, (np.floating, np.integer, np.generic)):
            return float(obj) if isinstance(obj, np.floating) else int(obj)
    except ImportError:
        pass
    
    try:
        import torch
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
    except ImportError:
        pass
    
    return obj
