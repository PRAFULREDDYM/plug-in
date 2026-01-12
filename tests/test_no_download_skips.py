"""Test that --no-download skips heavy stages and sets needs_review."""

import os
import tempfile
from pathlib import Path
import pytest
from unistruct.config import Config, Profile
from unistruct.pipeline.pipeline import run_pipeline


def test_no_download_skips_heavy_stages():
    """Test that --no-download skips heavy stages gracefully."""
    # Create a test text file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("This is a test document with some text. It contains an email: test@example.com and a URL: https://example.com")
        test_file = f.name
    
    try:
        config = Config(
            profile=Profile.QUALITY,
            no_download=True,  # Critical flag
            disable_ner=False,  # NER would require heavy deps
            no_embed=False,  # Embed would require heavy deps
        )
        
        result = run_pipeline(test_file, config)
        
        # Should complete but with needs_review
        assert "needs_review" in result
        assert result["needs_review"] is True
        
        # Should have stage errors for heavy stages that were skipped
        assert "stage_errors" in result
        assert len(result["stage_errors"]) > 0
        
        # Should still have basic stages completed
        assert "stages_ran" in result
        assert "ingest" in result["stages_ran"]
        assert "clean" in result["stages_ran"]
        assert "chunk" in result["stages_ran"]
        
        # Text should be present
        assert "text" in result
        assert len(result["text"]) > 0
        
    finally:
        # Clean up
        try:
            os.unlink(test_file)
        except Exception:
            pass

