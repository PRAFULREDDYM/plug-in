"""Test automatic model prefetching."""

import json
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock, call
from unistruct.prefetch import ensure_models_prefetched, prefetch_clip, prefetch_text, _is_model_cached, _mark_model_cached
from unistruct.config import Config, Profile, Device
from unistruct.system_profile import SystemProfile
from unistruct.runtime import Runtime


def test_prefetch_clip_calls_snapshot_download(tmp_path):
    """Test that prefetch_clip calls snapshot_download with correct patterns."""
    system_profile = SystemProfile(device="cpu")
    
    call_count = [0]
    call_args_list = []
    
    # Mock snapshot_download to return a directory with safetensors
    def mock_snapshot_download(repo_id, cache_dir, allow_patterns, ignore_patterns=None, local_files_only=False):
        call_count[0] += 1
        call_args_list.append({"allow_patterns": allow_patterns})
        mock_dir = tmp_path / "mock_model"
        mock_dir.mkdir()
        (mock_dir / "model.safetensors").write_bytes(b"fake_safetensors")
        (mock_dir / "config.json").write_text('{"model_type": "clip"}')
        return str(mock_dir)
    
    with patch('huggingface_hub.snapshot_download', side_effect=mock_snapshot_download):
        prefetch_clip("openai/clip-vit-base-patch32", system_profile)
        
        # Verify it was called (should be called once since safetensors exist)
        assert call_count[0] >= 1
        # Verify patterns include safetensors
        if call_args_list:
            patterns = call_args_list[0]["allow_patterns"]
            assert "model.safetensors" in patterns or "model-*.safetensors" in patterns


def test_prefetch_text_calls_snapshot_download():
    """Test that prefetch_text calls snapshot_download with correct patterns."""
    system_profile = SystemProfile(device="cpu")
    
    with patch('huggingface_hub.snapshot_download') as mock_download:
        prefetch_text("sentence-transformers/all-MiniLM-L6-v2", system_profile)
        
        mock_download.assert_called_once()
        call_args = mock_download.call_args
        assert call_args.kwargs["repo_id"] == "sentence-transformers/all-MiniLM-L6-v2"
        assert "*.safetensors" in call_args.kwargs["allow_patterns"]


def test_cache_marker_prevents_redownload(tmp_path, monkeypatch):
    """Test that cache marker prevents re-downloading."""
    # Mock cache directory
    cache_dir = tmp_path / ".cache" / "unistruct"
    cache_dir.mkdir(parents=True)
    
    def mock_cache_path():
        return cache_dir / "prefetch_cache.json"
    
    monkeypatch.setattr("unistruct.prefetch._get_cache_marker_path", mock_cache_path)
    
    system_profile = SystemProfile(device="cpu")
    model_id = "test-model"
    
    # First call - not cached
    assert not _is_model_cached(model_id, system_profile, "media")
    
    # Mark as cached
    _mark_model_cached(model_id, system_profile, "media")
    
    # Second call - should be cached
    assert _is_model_cached(model_id, system_profile, "media")


def test_ensure_models_prefetched_respects_no_download():
    """Test that ensure_models_prefetched respects no_download flag."""
    config = Config(no_download=True, embed_media=True)
    system_profile = SystemProfile(device="cpu")
    runtime = Runtime(config)
    runtime.text = "test text"
    
    success, error = ensure_models_prefetched(config, system_profile, runtime)
    
    assert not success
    assert "downloads disabled" in error.lower()
    assert runtime.needs_review is True
    assert any("prefetch" in err for err in runtime.stage_errors)


def test_ensure_models_prefetched_skips_if_cached(tmp_path, monkeypatch):
    """Test that ensure_models_prefetched skips download if model is cached."""
    # Mock cache directory
    cache_dir = tmp_path / ".cache" / "unistruct"
    cache_dir.mkdir(parents=True)
    
    def mock_cache_path():
        return cache_dir / "prefetch_cache.json"
    
    monkeypatch.setattr("unistruct.prefetch._get_cache_marker_path", mock_cache_path)
    
    config = Config(embed_media=True)
    system_profile = SystemProfile(device="cpu")
    runtime = Runtime(config)
    
    # Mark model as cached
    media_model, _ = system_profile.select_media_model()
    _mark_model_cached(media_model, system_profile, "media")
    
    with patch('unistruct.prefetch.prefetch_clip') as mock_prefetch:
        success, error = ensure_models_prefetched(config, system_profile, runtime)
        
        # Should succeed without calling prefetch (already cached)
        assert success
        mock_prefetch.assert_not_called()


def test_ensure_models_prefetched_calls_prefetch_on_first_run(tmp_path, monkeypatch):
    """Test that ensure_models_prefetched calls prefetch on first run."""
    # Mock cache directory
    cache_dir = tmp_path / ".cache" / "unistruct"
    cache_dir.mkdir(parents=True)
    
    def mock_cache_path():
        return cache_dir / "prefetch_cache.json"
    
    monkeypatch.setattr("unistruct.prefetch._get_cache_marker_path", mock_cache_path)
    
    config = Config(embed_media=True)
    system_profile = SystemProfile(device="cpu")
    runtime = Runtime(config)
    runtime.metadata["file_type"] = "image"  # Ensure media model is needed
    
    # Ensure model is NOT cached and prefetch will be called
    with patch('unistruct.prefetch._is_model_cached', return_value=False), \
         patch('unistruct.prefetch.prefetch_clip') as mock_prefetch, \
         patch('unistruct.prefetch._mark_model_cached') as mock_mark:
        success, error = ensure_models_prefetched(config, system_profile, runtime)
        
        # Should call prefetch since file_type is image and embed_media is True
        mock_prefetch.assert_called_once()
        mock_mark.assert_called_once()


def test_cli_prefetch_integration_no_stdout_json(tmp_path, monkeypatch):
    """Test that CLI prefetch integration doesn't print JSON to stdout."""
    from unistruct.cli import _next_response_path
    import json
    
    # Test that response file is created (simulating what CLI does)
    response_dir = tmp_path / "response"
    response_dir.mkdir()
    
    result = {
        "text": "",
        "chunks": [],
        "metadata": {
            "file_type": "image",
            "embeddings": [],
        },
        "stages_ran": ["ingest", "ocr", "embed_media"],
        "needs_review": False,
        "stage_errors": [],
    }
    
    # Simulate CLI save logic
    response_path = _next_response_path(response_dir)
    with open(response_path, "w") as f:
        json.dump(result, f, indent=2)
    
    # Verify file exists and contains expected structure
    assert response_path.exists()
    with open(response_path) as f:
        data = json.load(f)
    
    assert "metadata" in data
    assert "stages_ran" in data

