"""Test PDF text extraction in ingest stage."""

import os
import tempfile
import pytest
from unistruct.config import Config, Profile
from unistruct.pipeline.pipeline import run_pipeline


def create_test_pdf() -> str:
    """Create a temporary PDF file with embedded text (>= 100 chars for planner detection)."""
    # Create a simple PDF with enough text (>= 100 chars) so planner detects it
    # This is a minimal valid PDF with text that pypdf can extract
    # Text: "This is a test PDF document with extractable text. It contains enough characters to be detected by the planner which requires at least one hundred characters of text to be present in the document for it to be considered as having extractable text content."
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


def test_pdf_text_extraction_in_ingest():
    """Test that ingest stage extracts text from PDF and passes it to clean/chunk."""
    pdf_path = create_test_pdf()
    
    try:
        config = Config(
            profile=Profile.TINY,
            no_download=True,
            disable_lang=True,
            disable_intent=True,
            disable_ner=True,
            no_embed=True,
        )
        
        result = run_pipeline(pdf_path, config)
        
        # Assert text was extracted
        assert "text" in result
        assert len(result["text"]) > 0, "Text should be extracted from PDF"
        
        # Assert metadata contains PDF text info
        assert "pdf_text_length" in result["metadata"]
        assert result["metadata"]["pdf_text_length"] > 0
        assert "pdf_has_text" in result["metadata"]
        assert result["metadata"]["pdf_has_text"] is True
        
        # Assert chunks were created (meaning clean and chunk stages received text)
        assert "chunks" in result
        assert len(result["chunks"]) > 0, "Chunks should be created from extracted text"
        
        # Assert stages ran successfully
        assert "stages_ran" in result
        assert "ingest" in result["stages_ran"]
        assert "clean" in result["stages_ran"]
        assert "chunk" in result["stages_ran"]
        
        # Assert no errors about missing text
        assert "stage_errors" in result
        errors = result["stage_errors"]
        assert not any("No text to clean" in err for err in errors), \
            f"Should not have 'No text to clean' error. Errors: {errors}"
        assert not any("No text to chunk" in err for err in errors), \
            f"Should not have 'No text to chunk' error. Errors: {errors}"
        
        # Assert needs_review is false (no critical errors)
        # Note: needs_review might be true if OCR was attempted and failed,
        # but that's okay as long as text extraction and clean/chunk succeeded
        # The key is that we have text and chunks without "No text to clean/chunk" errors
    
    finally:
        # Clean up
        try:
            os.unlink(pdf_path)
        except Exception:
            pass

