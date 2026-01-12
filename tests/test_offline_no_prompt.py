"""Test offline mode doesn't prompt and skips gracefully."""

import os
import pytest
from unittest.mock import patch, MagicMock
from unistruct.capabilities import ensure_capability, is_offline_mode


def test_offline_mode_no_prompt():
    """Test that offline mode skips without prompting."""
    with patch.dict(os.environ, {"TRANSFORMERS_OFFLINE": "1"}):
        assert is_offline_mode() is True
        
        # Should return False without prompting
        result, skip_reason = ensure_capability(
            "Test Model",
            "ner",
            "testing",
            size_hint_mb=100,
            yes=False,
            no_download=False,
        )
        
        assert result is False
        assert skip_reason is not None
        assert "offline" in skip_reason or "no-download" in skip_reason


def test_offline_mode_hf_hub():
    """Test HF_HUB_OFFLINE also triggers offline mode."""
    with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
        assert is_offline_mode() is True


def test_no_download_flag():
    """Test --no-download flag prevents capability installation."""
    with patch.dict(os.environ, {}, clear=True):
        # Clear offline flags
        if "TRANSFORMERS_OFFLINE" in os.environ:
            del os.environ["TRANSFORMERS_OFFLINE"]
        if "HF_HUB_OFFLINE" in os.environ:
            del os.environ["HF_HUB_OFFLINE"]
        
        result, skip_reason = ensure_capability(
            "Test Model",
            "ner",
            "testing",
            size_hint_mb=100,
            yes=False,
            no_download=True,  # Should prevent installation
        )
        
        assert result is False
        assert skip_reason == "no-download"

