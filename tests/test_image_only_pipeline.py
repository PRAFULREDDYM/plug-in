"""Tests for image-only pipeline behavior."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from unistruct.planner import Planner, FileType, Stage
from unistruct.config import Config, Profile, Device
from unistruct.pipeline.pipeline import run_pipeline


def test_image_only_plan_has_no_text_stages(tmp_path):
    """Test that image-only plan lists only ingest/ocr/embed_media."""
    # Create test image file
    test_file = tmp_path / "test.png"
    test_file.write_bytes(b"fake_png")
    
    config = Config(profile=Profile.TINY, embed_media=True)
    planner = Planner(str(test_file), config)
    stages = planner.build_plan()
    
    # Should only have ingest, ocr, embed_media
    assert Stage.INGEST in stages
    assert Stage.OCR in stages
    assert Stage.EMBED_MEDIA in stages
    
    # Should NOT have text processing stages
    assert Stage.CLEAN not in stages
    assert Stage.LANG not in stages
    assert Stage.INTENT not in stages
    assert Stage.NER not in stages
    assert Stage.CHUNK not in stages
    assert Stage.EMBED not in stages


def test_image_only_needs_review_false_when_embed_media_succeeds(tmp_path, monkeypatch):
    """Test that image-only output has needs_review=False when embed_media succeeds."""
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
    
    # Mock heavy imports and model loading
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_processor = MagicMock()
    mock_embedding = [0.1] * 512
    
    def mock_embed_single_image(img, model, processor, device):
        return mock_embedding
    
    # Mock file type detection to return image
    from unistruct.planner import Planner
    original_detect = Planner.detect_file_type
    def mock_detect_file_type(self):
        self.file_type = "image"
        return "image"
    monkeypatch.setattr(Planner, 'detect_file_type', mock_detect_file_type)
    
    with patch('unistruct.pipeline.embed_media._load_clip_model_safetensors', return_value=(mock_model, mock_processor)), \
         patch('unistruct.pipeline.embed_media._embed_single_image', side_effect=mock_embed_single_image), \
         patch('unistruct.pipeline.ingest.run_ingest', return_value=True) as mock_ingest, \
         patch('unistruct.pipeline.ocr.run_ocr', return_value=True) as mock_ocr, \
         patch('PIL.Image.open') as mock_image_open:
        # Mock ingest to set up runtime properly
        def mock_ingest_side_effect(file_path, runtime):
            runtime.metadata["file_type"] = "image"
            runtime.metadata["has_media"] = True
            runtime.metadata["_bytes"] = b"fake_image_bytes"  # Needed for embed_media
            runtime.text = ""  # No text
            return True
        mock_ingest.side_effect = mock_ingest_side_effect
        
        # Mock OCR to return empty text
        def mock_ocr_side_effect(runtime, config):
            runtime.text = ""  # No text from OCR
            runtime.mark_stage("ocr")
            return True
        mock_ocr.side_effect = mock_ocr_side_effect
        
        # Mock PIL Image.open to return a valid image
        from PIL import Image
        mock_img = Image.new('RGB', (100, 100))
        mock_image_open.return_value = mock_img
        
        # Run pipeline
        result = run_pipeline(str(test_file), config)
        
        # Verify needs_review is False
        assert result["needs_review"] is False
        
        # Verify stage_errors may contain "ocr: no text found" but not clean/lang/... errors
        stage_errors = result.get("stage_errors", [])
        has_ocr_no_text = any("ocr: no text found" in err for err in stage_errors)
        # May or may not have ocr: no text found, but should not have text stage errors
        assert not any("clean" in err.lower() and "no text" in err.lower() for err in stage_errors)
        assert not any("lang" in err.lower() and "no text" in err.lower() for err in stage_errors)
        assert not any("intent" in err.lower() and "no text" in err.lower() for err in stage_errors)
        assert not any("ner" in err.lower() and "no text" in err.lower() for err in stage_errors)
        assert not any("chunk" in err.lower() and "no text" in err.lower() for err in stage_errors)
        
        # Verify stages_ran includes embed_media
        stages_ran = result.get("stages_ran", [])
        assert "embed_media" in stages_ran or "embed_media" in str(stages_ran)
        
        # Verify embeddings exist
        assert "embeddings" in result.get("metadata", {})
        embeddings = result["metadata"]["embeddings"]
        assert len(embeddings) > 0
        assert embeddings[0]["type"] == "image"
        assert embeddings[0]["dim"] > 0


def test_pdf_with_media_and_text_runs_text_stages(tmp_path):
    """Test that PDF with text includes text stages in plan."""
    # Create test PDF file (we'll mock the text check)
    test_file = tmp_path / "test.pdf"
    test_file.write_bytes(b"fake_pdf")
    
    config = Config(profile=Profile.TINY, embed_media=True)
    planner = Planner(str(test_file), config)
    
    # Mock check_pdf_text to return True (has text)
    with patch.object(planner, 'check_pdf_text', return_value=True):
        stages = planner.build_plan()
        
        # Should have ingest, ocr, embed_media (for images)
        assert Stage.INGEST in stages
        assert Stage.OCR in stages
        assert Stage.EMBED_MEDIA in stages
        
        # Should also have text processing stages since PDF has text
        assert Stage.CLEAN in stages
        assert Stage.CHUNK in stages
        # May or may not have lang/intent/ner depending on config
        # But should have at least clean and chunk


def test_video_only_plan_has_no_text_stages(tmp_path, monkeypatch):
    """Test that video-only plan lists only ingest/ocr/embed_media/asr (no text stages)."""
    # Create test video file
    test_file = tmp_path / "test.mp4"
    test_file.write_bytes(b"fake_mp4")
    
    # Mock file type detection to return video
    original_detect = Planner.detect_file_type
    def mock_detect_file_type(self):
        self.file_type = "video"
        return "video"
    monkeypatch.setattr(Planner, 'detect_file_type', mock_detect_file_type)
    
    config = Config(profile=Profile.TINY, embed_media=True)
    planner = Planner(str(test_file), config)
    stages = planner.build_plan()
    
    # Should have ingest, ocr, embed_media, asr
    assert Stage.INGEST in stages
    assert Stage.OCR in stages
    assert Stage.EMBED_MEDIA in stages
    assert Stage.ASR in stages
    
    # Should NOT have text processing stages (video-only, no text expected)
    assert Stage.CLEAN not in stages
    assert Stage.LANG not in stages
    assert Stage.INTENT not in stages
    assert Stage.NER not in stages
    assert Stage.CHUNK not in stages
    assert Stage.EMBED not in stages

