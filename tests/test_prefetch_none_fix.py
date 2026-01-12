"""Regression tests for None model_id crash fix."""

import pytest
from unittest.mock import patch, MagicMock
from unistruct.prefetch import ensure_models_prefetched, normalize_model_id, ensure_model_id
from unistruct.config import Config, Profile
from unistruct.system_profile import SystemProfile
from unistruct.runtime import Runtime


def test_normalize_model_id_handles_none():
    """Test that normalize_model_id handles None safely."""
    assert normalize_model_id(None) == ""
    assert normalize_model_id("") == ""
    assert normalize_model_id("  ") == ""
    assert normalize_model_id("test-model") == "test-model"
    assert normalize_model_id("  test-model  ") == "test-model"


def test_ensure_model_id_uses_default_for_none():
    """Test that ensure_model_id uses default for None/empty."""
    assert ensure_model_id(None, "default-model") == "default-model"
    assert ensure_model_id("", "default-model") == "default-model"
    assert ensure_model_id("  ", "default-model") == "default-model"
    assert ensure_model_id("test-model", "default-model") == "test-model"


def test_ensure_models_prefetched_handles_none_model_id(tmp_path, monkeypatch):
    """Test that ensure_models_prefetched handles None model_id gracefully."""
    cache_dir = tmp_path / ".cache" / "unistruct"
    cache_dir.mkdir(parents=True)
    
    def mock_cache_path():
        return cache_dir / "prefetch_cache.json"
    
    monkeypatch.setattr("unistruct.prefetch._get_cache_marker_path", mock_cache_path)
    
    config = Config(embed_media=True)
    system_profile = SystemProfile(device="cpu")
    runtime = Runtime(config)
    runtime.metadata["file_type"] = "image"
    
    # Mock select_media_model to return None (should not happen, but test defensively)
    with patch.object(system_profile, 'select_media_model', return_value=(None, [])), \
         patch('unistruct.prefetch.prefetch_clip') as mock_prefetch:
        success, error = ensure_models_prefetched(config, system_profile, runtime)
        
        # Should use default model and not crash
        assert success or error is not None  # Either succeeds or has error, but doesn't crash
        # Should have called prefetch with default model
        if success:
            mock_prefetch.assert_called_once()
            # Verify it was called with default model
            call_args = mock_prefetch.call_args[0]
            assert call_args[0] == "openai/clip-vit-base-patch32"


def test_system_profile_select_text_model_never_returns_none():
    """Test that select_text_model always returns a non-None model ID."""
    system_profile = SystemProfile(device="cpu")
    
    # Test with override None
    model_id, downgrades = system_profile.select_text_model(None)
    assert model_id is not None
    assert isinstance(model_id, str)
    assert len(model_id) > 0
    
    # Test with override empty string - empty string is falsy, so should use default
    model_id, downgrades = system_profile.select_text_model("")
    assert model_id is not None
    assert isinstance(model_id, str)
    assert len(model_id) > 0  # Should use default, not empty string
    
    # Test with valid override
    model_id, downgrades = system_profile.select_text_model("test-model")
    assert model_id == "test-model"


def test_system_profile_select_media_model_never_returns_none():
    """Test that select_media_model always returns a non-None model ID."""
    system_profile = SystemProfile(device="cpu")
    
    # Test with override None
    model_id, downgrades = system_profile.select_media_model(None)
    assert model_id is not None
    assert isinstance(model_id, str)
    assert len(model_id) > 0
    
    # Test with valid override
    model_id, downgrades = system_profile.select_media_model("test-model")
    assert model_id == "test-model"


def test_embed_handles_none_text_gracefully():
    """Test that embed stage handles None text gracefully."""
    from unistruct.pipeline.embed import run_embed
    from unistruct.model_registry import ModelRegistry
    
    config = Config()
    runtime = Runtime(config)
    runtime.text = None  # Simulate None text
    runtime.chunks = []
    
    model_registry = ModelRegistry()
    system_profile = SystemProfile(device="cpu")
    
    # Should not crash
    result = run_embed(runtime, config, model_registry, system_profile)
    assert result is True  # Should skip gracefully


def test_pipeline_with_none_model_id_completes(tmp_path, monkeypatch):
    """Test that pipeline completes even if model selection returns None (defensive)."""
    from unistruct.pipeline.pipeline import run_pipeline
    from unistruct.config import Config, Profile
    
    # Create test image file
    test_file = tmp_path / "test.png"
    test_file.write_bytes(b"fake_png")
    
    config = Config(profile=Profile.TINY, embed_media=True, no_download=True)
    
    # Mock response directory
    response_dir = tmp_path / "response"
    response_dir.mkdir()
    
    def mock_next(path):
        from unistruct.cli import _next_response_path
        if str(path) == Path("response"):
            return _next_response_path(response_dir)
        return _next_response_path(path)
    
    monkeypatch.setattr("unistruct.cli._next_response_path", mock_next)
    
    # Mock snapshot_download to avoid network
    with patch('huggingface_hub.snapshot_download') as mock_download:
        mock_download.return_value = str(tmp_path / "mock_model")
        
        # Run pipeline - should complete without crashing
        result = run_pipeline(str(test_file), config)
        
        # Verify result structure
        assert "metadata" in result
        assert "stages_ran" in result
        # Should have completed (may have needs_review due to no_download, but shouldn't crash)

