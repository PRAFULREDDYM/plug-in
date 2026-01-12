"""Test JSON serialization of embeddings with numpy/torch types."""

import json
import pytest
from unistruct.utils.json_safe import to_jsonable


def test_embedding_with_numpy_float32():
    """Test that embeddings containing numpy.float32 are JSON serializable."""
    try:
        import numpy as np
        
        # Create fake embedding with numpy float32
        embedding = [np.float32(0.1), np.float32(0.2), np.float32(0.3)]
        
        # Convert to JSON-serializable
        jsonable = to_jsonable(embedding)
        
        # Should be list of Python floats
        assert isinstance(jsonable, list)
        assert all(isinstance(x, float) for x in jsonable)
        
        # Should be JSON serializable
        json_str = json.dumps(jsonable)
        parsed = json.loads(json_str)
        assert len(parsed) == 3
        assert parsed[0] == pytest.approx(0.1)
    
    except ImportError:
        pytest.skip("numpy not available")


def test_embedding_with_torch_float():
    """Test that embeddings containing torch floats are JSON serializable."""
    try:
        import torch
        
        # Create fake embedding with torch tensor
        embedding_tensor = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
        embedding = embedding_tensor.tolist()
        
        # Convert to JSON-serializable
        jsonable = to_jsonable(embedding)
        
        # Should be list of Python floats
        assert isinstance(jsonable, list)
        assert all(isinstance(x, float) for x in jsonable)
        
        # Should be JSON serializable
        json_str = json.dumps(jsonable)
        parsed = json.loads(json_str)
        assert len(parsed) == 3
    
    except ImportError:
        pytest.skip("torch not available")


def test_chunk_with_embedding_json_serializable():
    """Test that chunks with embeddings are JSON serializable."""
    try:
        import numpy as np
        
        # Simulate chunk with embedding
        chunk = {
            "text": "Test chunk",
            "word_count": 2,
            "embedding": [np.float32(0.1), np.float32(0.2), np.float32(0.3)]
        }
        
        result = {
            "chunks": [chunk],
            "text": "Test",
        }
        
        # Convert to JSON-serializable
        jsonable = to_jsonable(result)
        
        # Should be JSON serializable
        json_str = json.dumps(jsonable)
        parsed = json.loads(json_str)
        
        assert "chunks" in parsed
        assert len(parsed["chunks"]) == 1
        assert "embedding" in parsed["chunks"][0]
        assert all(isinstance(x, float) for x in parsed["chunks"][0]["embedding"])
    
    except ImportError:
        pytest.skip("numpy not available")

