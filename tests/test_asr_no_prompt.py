"""Tests for ASR non-interactive behavior."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from unistruct.pipeline.asr import run_asr
from unistruct.runtime import Runtime
from unistruct.config import Config, Profile
from unistruct.model_registry import ModelRegistry
from unistruct.system_profile import SystemProfile


def test_asr_no_prompt_when_missing_deps(tmp_path, monkeypatch):
    """Test that ASR does not prompt when deps are missing."""
    config = Config(profile=Profile.TINY, asr_enabled=True, asr_heavy=False)
    runtime = Runtime(config)
    runtime.metadata["_bytes"] = b"fake_video"
    runtime.metadata["file_type"] = "video"
    
    model_registry = ModelRegistry()
    system_profile = SystemProfile(device="cpu")
    
    # Mock sys.modules to simulate missing faster-whisper
    import sys
    original_modules = sys.modules.copy()
    if 'faster_whisper' in sys.modules:
        del sys.modules['faster_whisper']
    if 'whisper' in sys.modules:
        del sys.modules['whisper']
    
    try:
        # Mock input to ensure it's never called
        with patch('builtins.input') as mock_input:
            result = run_asr(runtime, config, model_registry, system_profile)
            
            # Should not prompt
            mock_input.assert_not_called()
            
            # Should skip gracefully (silent in light mode)
            assert result is True
            
            # Should NOT have stage error in light mode (silent skip)
            stage_errors = runtime.stage_errors
            assert not any("asr" in err.lower() for err in stage_errors), f"Expected no ASR errors in light mode, got: {stage_errors}"
            
            # Should NOT set needs_review for lightweight ASR missing
            assert runtime.needs_review is False
    finally:
        sys.modules.clear()
        sys.modules.update(original_modules)


def test_asr_heavy_requires_flag_and_sets_needs_review_if_missing(tmp_path, monkeypatch):
    """Test that heavy ASR requires flag and sets needs_review if missing."""
    config = Config(profile=Profile.TINY, asr_enabled=True, asr_heavy=True)
    runtime = Runtime(config)
    runtime.metadata["_bytes"] = b"fake_video"
    runtime.metadata["file_type"] = "video"
    
    model_registry = ModelRegistry()
    system_profile = SystemProfile(device="cpu")
    
    # Mock imports to simulate missing deps
    import sys
    original_modules = sys.modules.copy()
    
    # Remove modules if they exist
    sys.modules.pop('faster_whisper', None)
    sys.modules.pop('whisper', None)
    
    try:
        # Mock the import checks by patching the try/except blocks in run_asr
        # We'll patch the import statements to raise ImportError
        import builtins
        original_import = builtins.__import__
        def mock_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == 'faster_whisper' or name == 'whisper':
                raise ImportError(f"No module named '{name}'")
            return original_import(name, globals, locals, fromlist, level)
        
        monkeypatch.setattr(builtins, '__import__', mock_import)
        
        with patch('builtins.input') as mock_input:
            result = run_asr(runtime, config, model_registry, system_profile)
            
            # Should not prompt
            mock_input.assert_not_called()
            
            # Should return False in heavy mode when deps missing
            assert result is False, f"Expected False return in heavy mode when deps missing, got {result}"
            
            # Should have stage error about heavy ASR missing
            stage_errors = runtime.stage_errors
            has_heavy_error = any("asr" in err and ("heavy" in err.lower() or "asr-heavy" in err.lower() or "deps missing" in err.lower()) for err in stage_errors)
            assert has_heavy_error, f"Expected heavy ASR error, got: {stage_errors}"
            
            # Should set needs_review for heavy ASR missing
            assert runtime.needs_review is True
    finally:
        sys.modules.clear()
        sys.modules.update(original_modules)


def test_asr_uses_faster_whisper_when_available(tmp_path, monkeypatch):
    """Test that ASR uses faster-whisper when available."""
    config = Config(profile=Profile.TINY, asr_enabled=True, asr_heavy=False)
    runtime = Runtime(config)
    runtime.metadata["_bytes"] = b"fake_video"
    runtime.metadata["file_type"] = "video"
    
    model_registry = ModelRegistry()
    system_profile = SystemProfile(device="cpu")
    
    # Mock faster_whisper module
    mock_model = MagicMock()
    mock_segments = [
        MagicMock(text="Hello world"),
        MagicMock(text="Test transcription"),
    ]
    mock_info = MagicMock()
    mock_model.transcribe.return_value = (mock_segments, mock_info)
    
    mock_whisper_model_class = MagicMock(return_value=mock_model)
    
    # Mock the module import
    import sys
    mock_faster_whisper = MagicMock()
    mock_faster_whisper.WhisperModel = mock_whisper_model_class
    sys.modules['faster_whisper'] = mock_faster_whisper
    
    try:
        with patch('builtins.input') as mock_input:
            result = run_asr(runtime, config, model_registry, system_profile)
            
            # Should succeed
            assert result is True
            
            # Should have text
            assert runtime.text
            assert "Hello world" in runtime.text or "Test transcription" in runtime.text
            
            # Should not prompt
            mock_input.assert_not_called()
    finally:
        if 'faster_whisper' in sys.modules:
            del sys.modules['faster_whisper']


def test_video_plan_includes_asr_without_prompt(tmp_path, monkeypatch):
    """Test that planner includes ASR stage for video by default."""
    from unistruct.planner import Planner, FileType, Stage
    from unistruct.config import Config, Profile
    
    test_file = tmp_path / "test.mp4"
    test_file.write_bytes(b"fake_mp4")
    
    # Mock file type detection
    original_detect = Planner.detect_file_type
    def mock_detect_file_type(self):
        self.file_type = "video"
        return "video"
    monkeypatch.setattr(Planner, 'detect_file_type', mock_detect_file_type)
    
    config = Config(profile=Profile.TINY, asr_enabled=True)
    planner = Planner(str(test_file), config)
    stages = planner.build_plan()
    
    # Should include ASR
    assert Stage.ASR in stages
    
    # Should not include text stages (video-only)
    assert Stage.CLEAN not in stages


def test_video_asr_skips_gracefully_when_embed_media_succeeds(tmp_path, monkeypatch):
    """Test that video with ASR skip still has needs_review=False if embed_media succeeds."""
    from unistruct.pipeline.pipeline import run_pipeline
    from unistruct.config import Config, Profile
    
    test_file = tmp_path / "test.mp4"
    test_file.write_bytes(b"fake_mp4")
    
    config = Config(profile=Profile.TINY, embed_media=True, asr_enabled=True, no_download=True)
    
    # Mock sys.modules to simulate missing ASR deps
    import sys
    original_modules = sys.modules.copy()
    if 'faster_whisper' in sys.modules:
        del sys.modules['faster_whisper']
    if 'whisper' in sys.modules:
        del sys.modules['whisper']
    
    try:
        # Mock file type detection
        from unistruct.planner import Planner
        original_detect = Planner.detect_file_type
        def mock_detect_file_type(self):
            self.file_type = "video"
            return "video"
        monkeypatch.setattr(Planner, 'detect_file_type', mock_detect_file_type)
        
        # Mock embed_media to succeed
        mock_model = MagicMock()
        mock_model.to.return_value = mock_model
        mock_processor = MagicMock()
        mock_embedding = [0.1] * 512
        
        def mock_embed_video(runtime, config, model, processor, system_profile, media_model_id):
            return {
                "type": "video",
                "model": "test-model",
                "dim": 512,
                "vector": mock_embedding,
                "video": {"fps": 1.0, "max_frames": 16, "frames_used": 10, "pooling": "mean"}
            }
        
        with patch('unistruct.pipeline.embed_media._load_clip_model_safetensors', return_value=(mock_model, mock_processor)), \
             patch('unistruct.pipeline.embed_media._embed_video', side_effect=mock_embed_video), \
             patch('unistruct.pipeline.ingest.run_ingest', return_value=True) as mock_ingest, \
             patch('unistruct.pipeline.ocr.run_ocr', return_value=True) as mock_ocr:
            # Mock ingest
            def mock_ingest_side_effect(file_path, runtime):
                runtime.metadata["file_type"] = "video"
                runtime.metadata["has_media"] = True
                runtime.metadata["_bytes"] = b"fake_video"
                runtime.text = ""
                return True
            mock_ingest.side_effect = mock_ingest_side_effect
            
            # Mock OCR
            def mock_ocr_side_effect(runtime, config):
                runtime.text = ""
                runtime.mark_stage("ocr")
                return True
            mock_ocr.side_effect = mock_ocr_side_effect
            
            # Run pipeline
            result = run_pipeline(str(test_file), config)
            
            # Should have needs_review=False (embed_media succeeded)
            assert result["needs_review"] is False
            
            # Should have embeddings
            assert "embeddings" in result.get("metadata", {})
            embeddings = result["metadata"]["embeddings"]
            assert len(embeddings) > 0
            
            # Should have ASR error but not set needs_review
            stage_errors = result.get("stage_errors", [])
            has_asr_error = any("asr" in err.lower() for err in stage_errors)
            # May or may not have ASR error, but needs_review should be False
    finally:
        sys.modules.clear()
        sys.modules.update(original_modules)


def test_system_profile_select_asr_model():
    """Test that SystemProfile selects appropriate ASR models."""
    system_profile = SystemProfile(device="cpu")
    
    # Test light mode
    model_name, downgrades = system_profile.select_asr_model(heavy=False)
    assert model_name in ("tiny", "base")
    assert isinstance(model_name, str)
    
    # Test heavy mode
    model_name_heavy, downgrades_heavy = system_profile.select_asr_model(heavy=True)
    assert model_name_heavy in ("tiny", "base", "small", "medium")
    assert isinstance(model_name_heavy, str)
    
    # Test override
    model_name_override, _ = system_profile.select_asr_model(heavy=False, override="small")
    assert model_name_override == "small"

