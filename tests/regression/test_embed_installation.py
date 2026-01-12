"""Test embedding installation and prompting behavior."""

import os
import tempfile
import pytest
from unittest.mock import patch, MagicMock
from unistruct.config import Config, Profile
from unistruct.pipeline.pipeline import run_pipeline
from unistruct.runtime import Runtime
from unistruct.model_registry import ModelRegistry
from unistruct.pipeline import embed
from unistruct.capabilities import ensure_capability


def create_test_pdf() -> str:
    """Create a temporary PDF file with embedded text."""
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
    
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".pdf", delete=False) as f:
        f.write(pdf_content)
        return f.name


def test_offline_no_download_skips_embed():
    """Test that offline/no-download skips embed with correct error."""
    pdf_path = create_test_pdf()
    
    try:
        # Test with --no-download
        config = Config(
            profile=Profile.QUALITY,
            no_download=True,
            disable_lang=True,
            disable_intent=True,
            disable_ner=True,
            no_embed=False,
        )
        
        result = run_pipeline(pdf_path, config)
        
        # Should have needs_review=true
        assert result.get("needs_review") is True
        
        # Should have embed skip error
        assert "stage_errors" in result
        embed_errors = [err for err in result["stage_errors"] if "embed" in err.lower()]
        assert len(embed_errors) > 0, "Should have embed error"
        assert any("skipped" in err and "no-download" in err for err in embed_errors), \
            f"Should have 'embed: skipped (no-download)' error. Errors: {embed_errors}"
    
    finally:
        try:
            os.unlink(pdf_path)
        except Exception:
            pass


def test_offline_env_vars_skip_embed():
    """Test that offline env vars skip embed with correct error."""
    pdf_path = create_test_pdf()
    
    try:
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
            config = Config(
                profile=Profile.QUALITY,
                no_download=False,  # Not set, but offline env var is
                disable_lang=True,
                disable_intent=True,
                disable_ner=True,
                no_embed=False,
            )
            
            result = run_pipeline(pdf_path, config)
            
            # Should have needs_review=true
            assert result.get("needs_review") is True
            
            # Should have embed skip error
            assert "stage_errors" in result
            embed_errors = [err for err in result["stage_errors"] if "embed" in err.lower()]
            assert len(embed_errors) > 0, "Should have embed error"
            assert any("skipped" in err and "offline" in err for err in embed_errors), \
                f"Should have 'embed: skipped (offline/no-download)' error. Errors: {embed_errors}"
    
    finally:
        try:
            os.unlink(pdf_path)
        except Exception:
            pass


def test_embed_skips_when_user_says_no():
    """Test that embed skips when deps missing and user says no."""
    config = Config(profile=Profile.QUALITY, no_embed=False)
    runtime = Runtime(config)
    model_registry = ModelRegistry()
    
    # Set up chunks
    runtime.chunks = [{"text": "Test chunk", "word_count": 2}]
    
    # Mock ensure_capability to return False with skip_reason
    with patch('unistruct.pipeline.embed.ensure_capability') as mock_ensure:
        mock_ensure.return_value = (False, "deps not installed")
        
        result = embed.run_embed(runtime, config, model_registry)
        
        # Should return True (skip gracefully)
        assert result is True
        
        # Should have error about skipping
        assert len(runtime.stage_errors) > 0
        assert any("embed" in err and "skipped" in err and "deps not installed" in err 
                  for err in runtime.stage_errors), \
            f"Should have 'embed: skipped (deps not installed)' error. Errors: {runtime.stage_errors}"
        
        # Should set needs_review
        assert runtime.needs_review is True


def test_embed_prompts_and_installs_when_user_says_yes():
    """Test that embed prompts and triggers install when user says yes."""
    # Mock subprocess.run to simulate pip install
    with patch('unistruct.capabilities.subprocess.run') as mock_subprocess, \
         patch('unistruct.capabilities._check_imports_for_extra') as mock_check_imports, \
         patch('unistruct.capabilities.is_interactive', return_value=True), \
         patch('unistruct.capabilities._load_user_preference', return_value=None), \
         patch('unistruct.capabilities._save_user_preference') as mock_save_pref, \
         patch('builtins.input', return_value='y'):
        
        # Mock that imports are NOT available initially, then available after install
        mock_check_imports.side_effect = [False, True]
        
        # Mock successful pip install
        mock_subprocess.return_value = MagicMock(returncode=0)
        
        # Call ensure_capability directly to test the prompt flow
        capability_available, skip_reason = ensure_capability(
            "Embeddings",
            "embed",
            "text embeddings",
            size_hint_mb=400,
            yes=False,
            no_download=False,
        )
        
        # Should attempt to install (using "ml" extra for embed)
        assert mock_subprocess.called, "Should call pip install"
        call_args = mock_subprocess.call_args[0][0]
        assert "pip" in call_args[1] or "pip" in str(call_args)
        assert "unistruct[ml]" in " ".join(call_args) or "ml" in str(call_args)
        
        # Should save user preference
        assert mock_save_pref.called
        
        # Should return True after successful install
        assert capability_available is True
        assert skip_reason is None


def test_e2e_quality_pdf_no_embed_error_about_chunks():
    """Test end-to-end that embed does not error about missing chunks."""
    pdf_path = create_test_pdf()
    
    try:
        config = Config(
            profile=Profile.QUALITY,
            no_download=True,  # Skip downloads to avoid actual installs
            disable_lang=True,
            disable_intent=True,
            disable_ner=True,
            no_embed=False,  # Embed enabled
        )
        
        result = run_pipeline(pdf_path, config)
        
        # Embed might fail due to missing model (no_download=True), but should NOT fail due to missing chunks
        assert "stage_errors" in result
        chunk_related_errors = [err for err in result["stage_errors"] 
                               if "chunk" in err.lower() and "embed" in err.lower()]
        assert len(chunk_related_errors) == 0, \
            f"Embed should not error about missing chunks. Errors: {result['stage_errors']}"
        
        # Assert chunks were created
        assert "chunks" in result
        assert len(result["chunks"]) > 0, "Chunks should be created"
        
        # Assert chunk stage ran
        assert "chunk" in result["stages_ran"], "Chunk stage should have run"
    
    finally:
        try:
            os.unlink(pdf_path)
        except Exception:
            pass

