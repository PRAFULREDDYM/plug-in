"""Test stage ordering, especially chunk before embed."""

import os
import tempfile
import pytest
from unistruct.config import Config, Profile
from unistruct.planner import Planner, Stage
from unistruct.pipeline.pipeline import run_pipeline
from unistruct.runtime import Runtime
from unistruct.model_registry import ModelRegistry
from unistruct.pipeline import embed


def create_test_pdf() -> str:
    """Create a temporary PDF file with embedded text (>= 100 chars for planner detection)."""
    # Create a simple PDF with enough text (>= 100 chars) so planner detects it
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


def test_quality_pdf_embed_after_chunk_in_plan():
    """Test that chunk comes before embed in the execution plan."""
    pdf_path = create_test_pdf()
    
    try:
        config = Config(
            profile=Profile.QUALITY,
            no_embed=False,  # Embed enabled
            disable_lang=True,
            disable_intent=True,
            disable_ner=True,
        )
        
        planner = Planner(pdf_path, config)
        stages = planner.build_plan()
        
        # Find indices of chunk and embed
        chunk_idx = stages.index(Stage.CHUNK) if Stage.CHUNK in stages else -1
        embed_idx = stages.index(Stage.EMBED) if Stage.EMBED in stages else -1
        
        # Assert both stages are in the plan
        assert chunk_idx >= 0, "CHUNK stage should be in the plan"
        assert embed_idx >= 0, "EMBED stage should be in the plan"
        
        # Assert chunk comes before embed
        assert chunk_idx < embed_idx, \
            f"CHUNK (index {chunk_idx}) must come before EMBED (index {embed_idx}) in plan: {stages}"
    
    finally:
        try:
            os.unlink(pdf_path)
        except Exception:
            pass


def test_embed_skips_when_no_chunks():
    """Test that embed stage skips gracefully when chunks are missing/empty."""
    config = Config(profile=Profile.TINY)
    runtime = Runtime(config)
    model_registry = ModelRegistry()
    
    # Set chunks to empty list
    runtime.chunks = []
    
    # Run embed stage
    result = embed.run_embed(runtime, config, model_registry)
    
    # Should return True (successful skip) without adding errors
    assert result is True, "Embed should skip gracefully when chunks are empty"
    assert len(runtime.stage_errors) == 0, \
        f"Embed should not add errors when skipping. Errors: {runtime.stage_errors}"
    assert not runtime.needs_review, "Embed skip should not set needs_review"
    
    # Test with None chunks (missing)
    runtime2 = Runtime(config)
    runtime2.chunks = None  # type: ignore
    
    result2 = embed.run_embed(runtime2, config, model_registry)
    assert result2 is True, "Embed should skip gracefully when chunks are None"
    assert len(runtime2.stage_errors) == 0, \
        f"Embed should not add errors when skipping. Errors: {runtime2.stage_errors}"


def test_e2e_quality_pdf_no_embed_error():
    """Test end-to-end that embed does not error when chunks exist."""
    pdf_path = create_test_pdf()
    
    try:
        config = Config(
            profile=Profile.QUALITY,
            no_download=True,  # Skip heavy downloads
            disable_lang=True,
            disable_intent=True,
            disable_ner=True,
            no_embed=False,  # Embed enabled
        )
        
        result = run_pipeline(pdf_path, config)
        
        # Assert embed does not appear in stage_errors
        assert "stage_errors" in result
        embed_errors = [err for err in result["stage_errors"] if "embed" in err.lower()]
        
        # Embed might fail due to missing model (no_download=True), but should not fail due to missing chunks
        chunk_related_errors = [err for err in embed_errors if "chunk" in err.lower() or "No chunks" in err]
        assert len(chunk_related_errors) == 0, \
            f"Embed should not error about missing chunks. Embed errors: {embed_errors}"
        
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

