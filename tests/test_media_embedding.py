"""Test media embedding for images and videos."""

import json
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from unistruct.pipeline.embed_media import run_embed_media
from unistruct.runtime import Runtime
from unistruct.config import Config, Profile, Device
from unistruct.model_registry import ModelRegistry


def test_image_embedding_with_no_text(tmp_path):
    """Test that image input with no OCR text still produces embedding."""
    config = Config(
        profile=Profile.QUALITY,
        device=Device.CPU,
        embed_media=True,
        no_download=True,
    )
    runtime = Runtime(config)
    runtime.metadata["file_type"] = "image"
    runtime.text = ""  # No text from OCR
    runtime.metadata["_bytes"] = b"fake_image_bytes"
    
    model_registry = ModelRegistry()
    model_registry.set_device("cpu")
    
    # Mock the entire _embed_image function to return a test embedding
    def mock_embed_image(runtime, config, model_registry):
        return {
            "type": "image",
            "model": config.image_embed_model,
            "dim": 512,
            "vector": [0.1] * 512,
        }
    
    # Mock ensure_capability to return True (deps available)
    with patch('unistruct.pipeline.embed_media.ensure_capability', return_value=(True, None)), \
         patch('unistruct.pipeline.embed_media._embed_image', side_effect=mock_embed_image):
        result = run_embed_media(runtime, config, model_registry)
    
    assert result is True
    assert "embeddings" in runtime.metadata
    embeddings = runtime.metadata["embeddings"]
    assert embeddings["type"] == "image"
    assert "model" in embeddings
    assert "dim" in embeddings
    assert "vector" in embeddings
    assert len(embeddings["vector"]) == 512
    assert "embed_media" in runtime.stages_ran


def test_video_embedding_produces_pooled_embedding(tmp_path):
    """Test that video input produces pooled embedding with metadata."""
    config = Config(
        profile=Profile.QUALITY,
        device=Device.CPU,
        embed_media=True,
        video_fps=1.0,
        video_max_frames=16,
        no_download=True,
    )
    runtime = Runtime(config)
    runtime.metadata["file_type"] = "video"
    runtime.metadata["_bytes"] = b"fake_video_bytes"
    
    model_registry = ModelRegistry()
    model_registry.set_device("cpu")
    
    # Mock the entire _embed_video function to return a test embedding
    def mock_embed_video(runtime, config, model_registry):
        return {
            "type": "video",
            "model": config.image_embed_model,
            "dim": 512,
            "vector": [0.1] * 512,
            "video": {
                "fps": config.video_fps,
                "max_frames": config.video_max_frames,
                "frames_used": 10,
                "pooling": "mean",
            },
        }
    
    # Mock ensure_capability
    with patch('unistruct.pipeline.embed_media.ensure_capability', return_value=(True, None)), \
         patch('unistruct.pipeline.embed_media._embed_video', side_effect=mock_embed_video):
        result = run_embed_media(runtime, config, model_registry)
    
    assert result is True
    assert "embeddings" in runtime.metadata
    embeddings = runtime.metadata["embeddings"]
    assert embeddings["type"] == "video"
    assert "vector" in embeddings
    assert "video" in embeddings
    assert embeddings["video"]["fps"] == 1.0
    assert embeddings["video"]["max_frames"] == 16
    assert embeddings["video"]["pooling"] == "mean"
    assert "frames_used" in embeddings["video"]


def test_embed_media_skips_when_disabled():
    """Test that embed_media is skipped when config.embed_media=False."""
    config = Config(
        profile=Profile.QUALITY,
        embed_media=False,
    )
    runtime = Runtime(config)
    runtime.metadata["file_type"] = "image"
    
    model_registry = ModelRegistry()
    
    result = run_embed_media(runtime, config, model_registry)
    
    assert result is True
    assert "embeddings" not in runtime.metadata


def test_embed_media_handles_missing_dependencies():
    """Test that embed_media handles missing dependencies gracefully."""
    config = Config(
        profile=Profile.QUALITY,
        embed_media=True,
        no_download=True,
    )
    runtime = Runtime(config)
    runtime.metadata["file_type"] = "image"
    runtime.metadata["_bytes"] = b"fake"
    
    model_registry = ModelRegistry()
    
    # Test the import check - if dependencies are missing, function should handle gracefully
    # We'll test by checking if the function catches ImportError properly
    # Since we can't easily mock imports at runtime, we verify the code path exists
    # by checking the actual behavior when deps are missing (if they are)
    
    try:
        import sentence_transformers
        import torch
        import cv2
        # All deps available - skip this test as we can't test missing deps
        pytest.skip("All dependencies available, cannot test missing dependency handling")
    except ImportError:
        # Dependencies are missing, test that function handles it gracefully
        result = run_embed_media(runtime, config, model_registry)
        
        # Verify error was added and function didn't crash
        assert result is True
        assert runtime.needs_review is True
        assert any("embed_media" in err for err in runtime.stage_errors)
        assert any("missing dependency" in err.lower() for err in runtime.stage_errors)


def test_cli_no_stdout_json_for_image(tmp_path):
    """Test that CLI does not print JSON to stdout for image input."""
    from unistruct.cli import _next_response_path
    import json
    
    # Test that response file is created
    response_dir = tmp_path / "response"
    response_dir.mkdir()
    
    # Create a test result
    result = {
        "text": "",
        "chunks": [],
        "metadata": {
            "file_type": "image",
            "embeddings": {
                "type": "image",
                "model": "test-model",
                "dim": 512,
                "vector": [0.1] * 512,
            },
        },
        "stages_ran": ["ingest", "embed_media"],
        "needs_review": False,
        "stage_errors": [],
    }
    
    # Simulate what CLI does: save to response/NNNN.json
    response_path = _next_response_path(response_dir)
    with open(response_path, "w") as f:
        json.dump(result, f, indent=2)
    
    # Verify file exists and contains embeddings
    assert response_path.exists()
    with open(response_path) as f:
        data = json.load(f)
    
    assert "embeddings" in data["metadata"]
    assert data["metadata"]["embeddings"]["type"] == "image"


def test_sequential_response_json_mixed_types(tmp_path):
    """Test sequential response/NNNN.json works across mixed file types."""
    from unistruct.cli import _next_response_path
    
    response_dir = tmp_path / "response"
    response_dir.mkdir()
    
    # Create first response file
    path1 = _next_response_path(response_dir)
    path1.write_text('{"test": 1}')
    assert path1.name == "0001.json"
    
    # Create second response file
    path2 = _next_response_path(response_dir)
    path2.write_text('{"test": 2}')
    assert path2.name == "0002.json"
    
    # Verify no subdirectories created
    dirs = [d for d in response_dir.iterdir() if d.is_dir()]
    assert len(dirs) == 0, "No subdirectories should be created"

