"""Tests for video embedding functionality."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from unistruct.pipeline.embed_media import run_embed_media, _embed_video
from unistruct.runtime import Runtime
from unistruct.config import Config, Profile
from unistruct.model_registry import ModelRegistry
from unistruct.system_profile import SystemProfile


def test_video_embed_media_produces_embedding_vector(tmp_path, monkeypatch):
    """Test that video embedding produces a vector."""
    config = Config(profile=Profile.TINY, embed_media=True)
    runtime = Runtime(config)
    runtime.metadata["file_type"] = "video"
    runtime.metadata["_bytes"] = b"fake_video_bytes"
    runtime.metadata["has_media"] = True
    
    model_registry = ModelRegistry()
    system_profile = SystemProfile(device="cpu")
    
    # Mock CLIP model and processor
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_processor = MagicMock()
    
    # Mock embedding output (512-dim vector)
    mock_embedding = [[0.1] * 512, [0.2] * 512]  # 2 frames
    mock_model.get_image_features.return_value = MagicMock(
        cpu=lambda: MagicMock(numpy=lambda: MagicMock(tolist=lambda: mock_embedding))
    )
    
    # Mock cv2.VideoCapture
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.get.side_effect = lambda prop: {
        5: 30.0,  # CAP_PROP_FPS
        7: 100,   # CAP_PROP_FRAME_COUNT
    }.get(prop, 0)
    
    # Mock frame reading
    frame_count = [0]
    def mock_read():
        if frame_count[0] < 10:
            frame_count[0] += 1
            return True, MagicMock()  # Return a mock frame
        return False, None
    mock_cap.read.side_effect = mock_read
    
    with patch('unistruct.pipeline.embed_media._load_clip_model_safetensors', return_value=(mock_model, mock_processor)), \
         patch('cv2.VideoCapture', return_value=mock_cap), \
         patch('cv2.cvtColor', return_value=MagicMock()), \
         patch('PIL.Image.fromarray', return_value=MagicMock()), \
         patch('tempfile.NamedTemporaryFile') as mock_temp:
        # Mock temp file
        mock_file = MagicMock()
        mock_file.name = str(tmp_path / "temp.mp4")
        mock_file.__enter__ = MagicMock(return_value=mock_file)
        mock_file.__exit__ = MagicMock(return_value=None)
        mock_temp.return_value = mock_file
        
        # Fix the mock to return proper tensor structure
        import torch
        mock_tensor = MagicMock()
        mock_tensor.to.return_value = mock_tensor
        mock_processor.return_value = {"pixel_values": mock_tensor}
        
        # Fix model.get_image_features to return proper structure
        def get_image_features(**kwargs):
            result = MagicMock()
            result.cpu.return_value = MagicMock()
            result.cpu.return_value.numpy.return_value = MagicMock()
            result.cpu.return_value.numpy.return_value.tolist.return_value = mock_embedding
            return result
        mock_model.get_image_features = get_image_features
        
        result = run_embed_media(runtime, config, model_registry, system_profile)
        
        # Should succeed
        assert result is True
        
        # Should have embeddings
        assert "embeddings" in runtime.metadata
        embeddings = runtime.metadata["embeddings"]
        assert len(embeddings) > 0
        
        # Should have video embedding
        video_emb = embeddings[0]
        assert video_emb["type"] == "video"
        assert video_emb["dim"] > 0
        assert len(video_emb["vector"]) == video_emb["dim"]
        assert "video" in video_emb
        assert video_emb["video"]["pooling"] == "mean"
        
        # Should be marked as run
        assert "embed_media" in runtime.stages_ran
        
        # Should not have generic "No embeddings generated" error
        stage_errors = runtime.stage_errors
        assert not any("embed_media: No embeddings generated" in err for err in stage_errors)


def test_video_embed_media_no_frames_error(tmp_path, monkeypatch):
    """Test that video embedding handles no frames extracted."""
    config = Config(profile=Profile.TINY, embed_media=True)
    runtime = Runtime(config)
    runtime.metadata["file_type"] = "video"
    runtime.metadata["_bytes"] = b"fake_video_bytes"
    runtime.metadata["has_media"] = True
    
    model_registry = ModelRegistry()
    system_profile = SystemProfile(device="cpu")
    
    # Mock CLIP model and processor
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_processor = MagicMock()
    
    # Mock cv2.VideoCapture that returns no frames
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.get.side_effect = lambda prop: {
        5: 30.0,  # CAP_PROP_FPS
        7: 0,     # CAP_PROP_FRAME_COUNT (no frames)
    }.get(prop, 0)
    mock_cap.read.return_value = (False, None)  # No frames
    
    with patch('unistruct.pipeline.embed_media._load_clip_model_safetensors', return_value=(mock_model, mock_processor)), \
         patch('cv2.VideoCapture', return_value=mock_cap), \
         patch('tempfile.NamedTemporaryFile') as mock_temp:
        # Mock temp file
        mock_file = MagicMock()
        mock_file.name = str(tmp_path / "temp.mp4")
        mock_file.__enter__ = MagicMock(return_value=mock_file)
        mock_file.__exit__ = MagicMock(return_value=None)
        mock_temp.return_value = mock_file
        
        result = run_embed_media(runtime, config, model_registry, system_profile)
        
        # Should return True (graceful skip)
        assert result is True
        
        # Should have specific error about no frames
        stage_errors = runtime.stage_errors
        assert any("embed_media: no frames extracted from video" in err for err in stage_errors)
        
        # Should be marked as run
        assert "embed_media" in runtime.stages_ran
        
        # Should set needs_review since no embeddings
        assert runtime.needs_review is True


def test_video_asr_missing_does_not_block_embed_media(tmp_path, monkeypatch):
    """Test that missing ASR deps don't block video embedding."""
    from unistruct.pipeline.pipeline import run_pipeline
    from unistruct.config import Config, Profile
    
    test_file = tmp_path / "test.mp4"
    test_file.write_bytes(b"fake_mp4")
    
    config = Config(profile=Profile.TINY, embed_media=True, asr_enabled=True, no_download=True)
    
    # Mock file type detection
    from unistruct.planner import Planner
    original_detect = Planner.detect_file_type
    def mock_detect_file_type(self):
        self.file_type = "video"
        return "video"
    monkeypatch.setattr(Planner, 'detect_file_type', mock_detect_file_type)
    
    # Mock sys.modules to simulate missing ASR deps
    import sys
    original_modules = sys.modules.copy()
    sys.modules.pop('faster_whisper', None)
    sys.modules.pop('whisper', None)
    
    try:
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
            assert embeddings[0]["type"] == "video"
            
            # Should NOT have ASR error in light mode (silent skip)
            stage_errors = result.get("stage_errors", [])
            has_asr_error = any("asr" in err.lower() for err in stage_errors)
            # In light mode, ASR should skip silently (no error)
            assert not has_asr_error, f"Expected no ASR errors in light mode, got: {stage_errors}"
            assert not any("embed_media: No embeddings generated" in err for err in stage_errors)
            
            # Should include embed_media in stages_ran
            stages_ran = result.get("stages_ran", [])
            assert "embed_media" in stages_ran
    finally:
        sys.modules.clear()
        sys.modules.update(original_modules)

