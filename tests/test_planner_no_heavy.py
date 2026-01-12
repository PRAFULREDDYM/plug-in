"""Test that planner doesn't import heavy dependencies."""

import sys
import pytest
from unistruct.planner import Planner
from unistruct.config import Config, Profile


def test_planner_no_heavy_imports():
    """Test that planner and plan printing don't import torch/transformers."""
    # Track modules before
    modules_before = set(sys.modules.keys())
    
    # Create planner and build plan
    config = Config(profile=Profile.TINY)
    planner = Planner("test.pdf", config)
    planner.detect_file_type()
    planner.build_plan()
    planner.print_plan()
    
    # Check modules after
    modules_after = set(sys.modules.keys())
    new_modules = modules_after - modules_before
    
    # Assert no heavy imports
    heavy_modules = {"torch", "transformers", "sentence_transformers", "paddleocr", "whisper"}
    imported_heavy = [m for m in new_modules if any(heavy in m for heavy in heavy_modules)]
    
    assert len(imported_heavy) == 0, f"Planner imported heavy modules: {imported_heavy}"

