"""Tests for CLIP safetensors sharded/fallback fix."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock, mock_open
from unistruct.prefetch import prefetch_clip
from unistruct.system_profile import SystemProfile
from unistruct.pipeline.embed_media import _load_clip_model_safetensors


def test_prefetch_clip_handles_sharded_safetensors(tmp_path, monkeypatch):
    """Test that prefetch_clip handles sharded safetensors correctly."""
    system_profile = SystemProfile(device="cpu")
    
    # Mock snapshot_download to simulate sharded safetensors
    def mock_snapshot_download(repo_id, cache_dir, allow_patterns, ignore_patterns=None, local_files_only=False):
        # Create mock directory structure with sharded safetensors
        mock_dir = tmp_path / "mock_model"
        mock_dir.mkdir()
        
        # Create sharded safetensors files
        (mock_dir / "model-00001-of-00002.safetensors").write_bytes(b"fake_safetensors_1")
        (mock_dir / "model-00002-of-00002.safetensors").write_bytes(b"fake_safetensors_2")
        (mock_dir / "model.safetensors.index.json").write_text('{"metadata": {"total_size": 1000}}')
        (mock_dir / "config.json").write_text('{"model_type": "clip"}')
        (mock_dir / "preprocessor_config.json").write_text('{}')
        
        return str(mock_dir)
    
    with patch('huggingface_hub.snapshot_download', side_effect=mock_snapshot_download):
        # Should not raise
        prefetch_clip("openai/clip-vit-base-patch32", system_profile)
        
        # Verify it was called with safetensors patterns
        # (The actual download is mocked, so we just verify it completes)


def test_prefetch_clip_fallback_to_bin(tmp_path, monkeypatch):
    """Test that prefetch_clip falls back to pytorch_model.bin if no safetensors."""
    system_profile = SystemProfile(device="cpu")
    
    call_count = [0]
    
    def mock_snapshot_download(repo_id, cache_dir, allow_patterns, ignore_patterns=None, local_files_only=False):
        call_count[0] += 1
        mock_dir = tmp_path / f"mock_model_{call_count[0]}"
        mock_dir.mkdir(exist_ok=True)
        
        if call_count[0] == 1:
            # First call: no safetensors, only config files
            (mock_dir / "config.json").write_text('{"model_type": "clip"}')
            (mock_dir / "preprocessor_config.json").write_text('{}')
            # No safetensors files
        else:
            # Second call (fallback): includes pytorch_model.bin
            (mock_dir / "config.json").write_text('{"model_type": "clip"}')
            (mock_dir / "preprocessor_config.json").write_text('{}')
            (mock_dir / "pytorch_model.bin").write_bytes(b"fake_bin")
        
        return str(mock_dir)
    
    with patch('huggingface_hub.snapshot_download', side_effect=mock_snapshot_download):
        # Should not raise, should call twice (first safetensors, then fallback)
        prefetch_clip("openai/clip-vit-base-patch32", system_profile)
        
        # Verify it was called twice (first attempt + fallback)
        assert call_count[0] == 2


def test_load_clip_model_handles_sharded_safetensors(tmp_path, monkeypatch):
    """Test that _load_clip_model_safetensors handles sharded safetensors."""
    # Mock snapshot_download to return directory with sharded safetensors
    def mock_snapshot_download(repo_id, cache_dir, local_files_only=True, **kwargs):
        mock_dir = tmp_path / "mock_model"
        mock_dir.mkdir()
        
        # Create sharded safetensors
        (mock_dir / "model-00001-of-00002.safetensors").write_bytes(b"fake_safetensors_1")
        (mock_dir / "model-00002-of-00002.safetensors").write_bytes(b"fake_safetensors_2")
        (mock_dir / "model.safetensors.index.json").write_text('{"metadata": {"total_size": 1000}}')
        (mock_dir / "config.json").write_text('{"model_type": "clip"}')
        (mock_dir / "preprocessor_config.json").write_text('{}')
        
        return str(mock_dir)
    
    # Mock CLIPModel and CLIPProcessor
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model  # Chain .to() calls
    mock_processor = MagicMock()
    
    with patch('huggingface_hub.snapshot_download', side_effect=mock_snapshot_download), \
         patch('transformers.CLIPModel.from_pretrained', return_value=mock_model), \
         patch('transformers.CLIPProcessor.from_pretrained', return_value=mock_processor):
        
        model, processor = _load_clip_model_safetensors("openai/clip-vit-base-patch32", "cpu")
        
        # Verify model and processor were loaded
        assert processor == mock_processor
        # Model goes through .to() so it's the result of that call (not the original mock)
        assert model is not None
        
        # Verify from_pretrained was called
        from transformers import CLIPModel
        CLIPModel.from_pretrained.assert_called_once()
        call_kwargs = CLIPModel.from_pretrained.call_args[1]
        # Should detect safetensors and set use_safetensors=True
        assert call_kwargs.get("use_safetensors") is True


def test_load_clip_model_fallback_to_bin(tmp_path, monkeypatch):
    """Test that _load_clip_model_safetensors falls back to .bin if no safetensors."""
    # Mock snapshot_download to return directory with only .bin
    def mock_snapshot_download(repo_id, cache_dir, local_files_only=True, **kwargs):
        mock_dir = tmp_path / "mock_model"
        mock_dir.mkdir()
        
        # Only .bin file, no safetensors
        (mock_dir / "pytorch_model.bin").write_bytes(b"fake_bin")
        (mock_dir / "config.json").write_text('{"model_type": "clip"}')
        (mock_dir / "preprocessor_config.json").write_text('{}')
        
        return str(mock_dir)
    
    # Mock CLIPModel and CLIPProcessor
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model  # Chain .to() calls
    mock_processor = MagicMock()
    
    with patch('huggingface_hub.snapshot_download', side_effect=mock_snapshot_download), \
         patch('transformers.CLIPModel.from_pretrained', return_value=mock_model), \
         patch('transformers.CLIPProcessor.from_pretrained', return_value=mock_processor):
        
        model, processor = _load_clip_model_safetensors("openai/clip-vit-base-patch32", "cpu")
        
        # Verify model and processor were loaded
        assert processor == mock_processor
        # Model goes through .to() so it's the result of that call (not the original mock)
        assert model is not None
        
        # Verify from_pretrained was called with use_safetensors=False
        from transformers import CLIPModel
        CLIPModel.from_pretrained.assert_called_once()
        call_kwargs = CLIPModel.from_pretrained.call_args[1]
        assert call_kwargs.get("use_safetensors") is False  # Should fallback to .bin


def test_embed_media_succeeds_with_image_no_text(tmp_path, monkeypatch):
    """Test that embed_media succeeds for image files even when OCR finds no text."""
    from unistruct.pipeline.embed_media import run_embed_media
    from unistruct.runtime import Runtime
    from unistruct.config import Config
    from unistruct.model_registry import ModelRegistry
    from unistruct.system_profile import SystemProfile
    
    config = Config(embed_media=True)
    runtime = Runtime(config)
    runtime.metadata["file_type"] = "image"
    runtime.metadata["has_media"] = True
    runtime.text = ""  # No OCR text
    runtime.stage_errors = ["ocr: no text found"]
    
    # Mock model loading
    mock_model = MagicMock()
    mock_processor = MagicMock()
    
    # Mock embedding output
    mock_embedding = [0.1] * 512  # 512-dim embedding
    
    def mock_embed_single_image(img, model, processor, device):
        return mock_embedding
    
    with patch('unistruct.pipeline.embed_media._load_clip_model_safetensors', return_value=(mock_model, mock_processor)), \
         patch('unistruct.pipeline.embed_media._embed_single_image', side_effect=mock_embed_single_image), \
         patch('unistruct.pipeline.embed_media._embed_video'), \
         patch('PIL.Image.open') as mock_open_img:
        # Mock image bytes
        from PIL import Image
        import io
        mock_img = Image.new('RGB', (100, 100))
        runtime.metadata["_bytes"] = b"fake_image_bytes"
        mock_open_img.return_value = mock_img
        
        # Run embed_media
        result = run_embed_media(runtime, config, ModelRegistry(), SystemProfile(device="cpu"))
        
        # Should succeed
        assert result is True
        
        # Should have embeddings
        assert "embeddings" in runtime.metadata
        assert len(runtime.metadata["embeddings"]) > 0
        assert runtime.metadata["embeddings"][0]["type"] == "image"
        assert runtime.metadata["embeddings"][0]["dim"] == 512
        
        # needs_review should be False since we have embeddings (even though OCR failed)
        assert runtime.needs_review is False

