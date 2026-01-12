"""Test JSON serialization of embeddings and other non-JSON types."""

import json
import pytest
from unistruct.utils.json_safe import to_jsonable


def test_numpy_float32():
    """Test that numpy.float32 is converted to Python float."""
    try:
        import numpy as np
        
        # Test numpy float32
        np_float = np.float32(3.14)
        result = to_jsonable(np_float)
        
        assert isinstance(result, float)
        assert result == pytest.approx(3.14)
        
        # Test that it's JSON serializable
        json_str = json.dumps(result)
        parsed = json.loads(json_str)
        assert parsed == pytest.approx(3.14)
    
    except ImportError:
        pytest.skip("numpy not available")


def test_numpy_float64():
    """Test that numpy.float64 is converted to Python float."""
    try:
        import numpy as np
        
        np_float = np.float64(2.718)
        result = to_jsonable(np_float)
        
        assert isinstance(result, float)
        assert result == pytest.approx(2.718)
        
        # Test JSON serialization
        json.dumps(result)
    
    except ImportError:
        pytest.skip("numpy not available")


def test_numpy_array():
    """Test that numpy arrays are converted to lists."""
    try:
        import numpy as np
        
        np_array = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = to_jsonable(np_array)
        
        assert isinstance(result, list)
        assert len(result) == 3
        assert all(isinstance(x, float) for x in result)
        
        # Test JSON serialization
        json_str = json.dumps(result)
        assert "1.0" in json_str
    
    except ImportError:
        pytest.skip("numpy not available")


def test_torch_tensor():
    """Test that torch tensors are converted to lists."""
    try:
        import torch
        
        tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        result = to_jsonable(tensor)
        
        assert isinstance(result, list)
        assert len(result) == 3
        assert all(isinstance(x, float) for x in result)
        
        # Test JSON serialization
        json.dumps(result)
    
    except ImportError:
        pytest.skip("torch not available")


def test_nested_structures():
    """Test that nested dicts/lists with numpy/torch types are converted."""
    try:
        import numpy as np
        
        obj = {
            "embedding": np.array([0.1, 0.2, 0.3], dtype=np.float32),
            "metadata": {
                "score": np.float64(0.95),
                "values": [np.float32(1.0), np.float32(2.0)],
            },
            "chunks": [
                {"text": "test", "embedding": np.array([0.4, 0.5], dtype=np.float32)}
            ]
        }
        
        result = to_jsonable(obj)
        
        # Verify structure
        assert isinstance(result, dict)
        assert isinstance(result["embedding"], list)
        assert isinstance(result["metadata"]["score"], float)
        assert isinstance(result["metadata"]["values"], list)
        assert all(isinstance(x, float) for x in result["metadata"]["values"])
        assert isinstance(result["chunks"][0]["embedding"], list)
        
        # Test JSON serialization
        json_str = json.dumps(result)
        assert "embedding" in json_str
        assert "0.1" in json_str or "0.2" in json_str
    
    except ImportError:
        pytest.skip("numpy not available")


def test_path_object():
    """Test that Path objects are converted to strings."""
    from pathlib import Path
    
    path_obj = Path("/tmp/test.pdf")
    result = to_jsonable(path_obj)
    
    assert isinstance(result, str)
    assert result == "/tmp/test.pdf"
    
    # Test JSON serialization
    json.dumps(result)


def test_bytes():
    """Test that bytes are converted to strings."""
    bytes_obj = b"test string"
    result = to_jsonable(bytes_obj)
    
    assert isinstance(result, str)
    assert result == "test string"
    
    # Test JSON serialization
    json.dumps(result)


def test_e2e_embedding_json_serialization():
    """End-to-end test: run pipeline with embeddings and ensure JSON serialization works."""
    import os
    import tempfile
    from unistruct.config import Config, Profile
    from unistruct.pipeline.pipeline import run_pipeline
    from unistruct.utils.json_safe import to_jsonable
    
    # Create test PDF
    pdf_content = b"""%PDF-1.4
1 0 obj
<<
/Type /Catalog
/Pages 2 0 R
>>
endobj
2 0 obj
<<
/Type /Pages
/Kids [3 0 R]
/Count 1
>>
endobj
3 0 obj
<<
/Type /Page
/Parent 2 0 R
/MediaBox [0 0 612 792]
/Contents 4 0 R
/Resources <<
/Font <<
/F1 <<
/Type /Font
/Subtype /Type1
/BaseFont /Helvetica
>>
>>
>>
>>
endobj
4 0 obj
<<
/Length 280
>>
stream
BT
/F1 12 Tf
100 700 Td
(This is a test PDF document with extractable text. It contains enough characters to be detected by the planner which requires at least one hundred characters of text to be present in the document for it to be considered as having extractable text content.) Tj
ET
endstream
endobj
xref
0 5
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000250 00000 n 
trailer
<<
/Size 5
/Root 1 0 R
>>
startxref
376
%%EOF"""
    
    pdf_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", suffix=".pdf", delete=False) as f:
            f.write(pdf_content)
            pdf_path = f.name
        
        config = Config(
            profile=Profile.QUALITY,
            no_download=True,  # Skip downloads to avoid actual installs
            disable_lang=True,
            disable_intent=True,
            disable_ner=True,
            no_embed=False,  # Embed enabled (will skip due to no_download, but structure should be there)
        )
        
        result = run_pipeline(pdf_path, config)
        
        # Convert to JSON-serializable
        jsonable_result = to_jsonable(result)
        
        # Should be able to serialize to JSON without errors
        json_str = json.dumps(jsonable_result, indent=2)
        
        # Verify it's valid JSON
        parsed = json.loads(json_str)
        assert "chunks" in parsed
        assert "metadata" in parsed
        
        # If embeddings were added (even if they're numpy arrays), they should be converted
        # Note: embeddings might not be present if model wasn't available, but structure should work
    
    finally:
        if pdf_path:
            try:
                os.unlink(pdf_path)
            except Exception:
                pass

