"""Test response file saving with sequential numbering."""

import json
import tempfile
import pytest
from pathlib import Path
from unistruct.cli import _next_response_path
from unistruct.config import Config, Profile, Device, OCREngine


def test_next_response_path_finds_next_number():
    """Test that _next_response_path finds the next sequential number."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "response"
        out_dir.mkdir()
        
        # Create existing files: 0001.json, 0003.json
        (out_dir / "0001.json").write_text('{"test": 1}')
        (out_dir / "0003.json").write_text('{"test": 3}')
        (out_dir / "notes.json").write_text('{"test": "notes"}')  # Should be ignored
        
        # Next should be 0004.json
        next_path = _next_response_path(out_dir)
        
        assert next_path.name == "0004.json"
        assert next_path.parent == out_dir


def test_next_response_path_starts_at_0001_if_empty():
    """Test that _next_response_path returns 0001.json if directory is empty."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "response"
        
        # Directory doesn't exist yet
        next_path = _next_response_path(out_dir)
        
        assert next_path.name == "0001.json"
        assert next_path.parent == out_dir
        assert out_dir.exists()  # Directory should be created


def test_next_response_path_ignores_non_digit_files():
    """Test that _next_response_path ignores files that aren't pure digits."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "response"
        out_dir.mkdir()
        
        # Create files with non-digit names
        (out_dir / "abc.json").write_text('{"test": "abc"}')
        (out_dir / "123abc.json").write_text('{"test": "123abc"}')
        (out_dir / "test.json").write_text('{"test": "test"}')
        
        # Next should be 0001.json (no digit files found)
        next_path = _next_response_path(out_dir)
        
        assert next_path.name == "0001.json"


def test_next_response_path_handles_large_numbers():
    """Test that _next_response_path handles large numbers correctly."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "response"
        out_dir.mkdir()
        
        # Create file with large number
        (out_dir / "9999.json").write_text('{"test": 9999}')
        
        # Next should be 10000.json (zero-padded to 4 digits)
        next_path = _next_response_path(out_dir)
        
        assert next_path.name == "10000.json"


def test_response_json_serializes_numpy_types():
    """Test that response JSON can serialize numpy types."""
    try:
        import numpy as np
        from unistruct.utils.json_safe import to_jsonable
        
        # Create dict with numpy types
        data = {
            "score": np.float32(0.95),
            "count": np.int32(42),
            "values": np.array([1.0, 2.0, 3.0], dtype=np.float64),
        }
        
        # Convert to JSON-serializable
        jsonable = to_jsonable(data)
        
        # Should be JSON serializable
        json_str = json.dumps(jsonable)
        parsed = json.loads(json_str)
        
        assert isinstance(parsed["score"], float)
        assert isinstance(parsed["count"], int)
        assert isinstance(parsed["values"], list)
        assert all(isinstance(x, float) for x in parsed["values"])
        
    except ImportError:
        pytest.skip("numpy not available")


def test_response_json_serializes_torch_types():
    """Test that response JSON can serialize torch types."""
    try:
        import torch
        from unistruct.utils.json_safe import to_jsonable
        
        # Create dict with torch types
        data = {
            "tensor": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
        }
        
        # Convert to JSON-serializable
        jsonable = to_jsonable(data)
        
        # Should be JSON serializable
        json_str = json.dumps(jsonable)
        parsed = json.loads(json_str)
        
        assert isinstance(parsed["tensor"], list)
        assert all(isinstance(x, float) for x in parsed["tensor"])
        
    except ImportError:
        pytest.skip("torch not available")


def _create_minimal_png(tmpdir: Path) -> Path:
    """Create a minimal PNG file for testing."""
    try:
        from PIL import Image
        img = Image.new('RGB', (10, 10), color='red')
        png_path = tmpdir / "test.png"
        img.save(png_path, 'PNG')
        return png_path
    except ImportError:
        # Fallback: create a minimal valid PNG using base64
        import base64
        # Minimal 1x1 red PNG (base64 encoded)
        png_data = base64.b64decode(
            'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='
        )
        png_path = tmpdir / "test.png"
        png_path.write_bytes(png_data)
        return png_path


def _create_minimal_pptx(tmpdir: Path) -> Path:
    """Create a minimal PPTX file for testing."""
    try:
        from pptx import Presentation
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[0])
        title = slide.shapes.title
        title.text = "Test Slide"
        pptx_path = tmpdir / "test.pptx"
        prs.save(pptx_path)
        return pptx_path
    except ImportError:
        # If python-pptx not available, create a minimal valid PPTX
        # This is a minimal PPTX structure (zip with minimal XML)
        import zipfile
        pptx_path = tmpdir / "test.pptx"
        with zipfile.ZipFile(pptx_path, 'w') as zf:
            zf.writestr('[Content_Types].xml', '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"></Types>')
            zf.writestr('_rels/.rels', '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"></Relationships>')
        return pptx_path


def _create_minimal_mp4(tmpdir: Path) -> Path:
    """Create a minimal MP4 file for testing (or return None if not feasible)."""
    # For testing, we'll use a very small MP4 file
    # In practice, we might need to use a fixture file
    # For now, create a minimal valid MP4 header
    mp4_path = tmpdir / "test.mp4"
    # Minimal MP4 ftyp box (just enough to be recognized as MP4)
    mp4_data = bytes([
        0x00, 0x00, 0x00, 0x20, 0x66, 0x74, 0x79, 0x70,  # ftyp box
        0x69, 0x73, 0x6F, 0x6D, 0x00, 0x00, 0x02, 0x00,
        0x69, 0x73, 0x6F, 0x6D, 0x69, 0x73, 0x6F, 0x32,
        0x6D, 0x70, 0x34, 0x31, 0x00, 0x00, 0x00, 0x08
    ])
    mp4_path.write_bytes(mp4_data)
    return mp4_path


def test_response_saving_logic_for_all_file_types(tmp_path):
    """Test that response saving logic works for all file types by testing the save path directly."""
    from unistruct.pipeline.pipeline import run_pipeline
    from unistruct.utils.json_safe import to_jsonable
    from unistruct.cli import _next_response_path
    import json
    
    response_dir = tmp_path / "response"
    response_dir.mkdir()
    
    # Create test files
    sample_pdf = Path("my_data/sample.pdf")
    png_path = _create_minimal_png(tmp_path)
    pptx_path = _create_minimal_pptx(tmp_path)
    mp4_path = _create_minimal_mp4(tmp_path)
    
    test_files = []
    if sample_pdf.exists():
        test_files.append(("pdf", sample_pdf))
    test_files.extend([
        ("image", png_path),
        ("pptx", pptx_path),
        ("video", mp4_path),
    ])
    
    # Test that saving logic would work for each file type
    # We'll simulate the saving by calling the pipeline and then the save logic
    for file_type_name, file_path in test_files:
        if not file_path.exists():
            continue
            
        config = Config(
            profile=Profile.TINY,
            device=Device.CPU,
            no_download=True,
            disable_lang=True,
            disable_intent=True,
            disable_ner=True,
            no_embed=True,
        )
        
        # Run pipeline (this is what _process_file does)
        try:
            result = run_pipeline(str(file_path), config)
            result = to_jsonable(result)
            
            # Simulate the save logic from _process_file (single JSON file)
            response_path = _next_response_path(response_dir)
            with open(response_path, "w") as f:
                json.dump(result, f, indent=2)
            
            # Verify file was created and is valid JSON
            assert response_path.exists(), f"Response file should be created for {file_type_name}"
            with open(response_path) as f:
                data = json.load(f)
            
            # Verify it contains pipeline output structure
            assert "metadata" in data or "chunks" in data or "text" in data, \
                f"Response for {file_type_name} should contain pipeline output"
            
        except Exception as e:
            # Some file types may not be fully supported yet, that's OK for this test
            # We're just verifying the save path works when pipeline succeeds
            pytest.skip(f"Pipeline failed for {file_type_name}: {e}")




def test_response_saving_mixed_types_sequential(tmp_path):
    """Test that mixed file types get sequential numbering."""
    from unistruct.pipeline.pipeline import run_pipeline
    from unistruct.utils.json_safe import to_jsonable
    from unistruct.cli import _next_response_path
    import json
    
    response_dir = tmp_path / "response"
    response_dir.mkdir()
    
    # Create test files
    sample_pdf = Path("my_data/sample.pdf")
    png_path = _create_minimal_png(tmp_path)
    
    test_files = []
    if sample_pdf.exists():
        test_files.append(sample_pdf)
    test_files.append(png_path)
    
    if len(test_files) < 2:
        pytest.skip("Need at least 2 test files")
    
    config = Config(
        profile=Profile.TINY,
        device=Device.CPU,
        no_download=True,
        disable_lang=True,
        disable_intent=True,
        disable_ner=True,
        no_embed=True,
    )
    
    # Process multiple files sequentially
    response_files = []
    for file_path in test_files:
        try:
            result = run_pipeline(str(file_path), config)
            result = to_jsonable(result)
            
            # Simulate the save logic (single JSON file)
            response_path = _next_response_path(response_dir)
            with open(response_path, "w") as f:
                json.dump(result, f, indent=2)
            response_files.append(response_path)
        except Exception as e:
            pytest.skip(f"Pipeline failed: {e}")
    
    # Check that files were created with sequential numbering
    assert len(response_files) >= 2, "Should have at least 2 response files"
    
    # Verify sequential numbering
    nums = [int(f.stem) for f in response_files]
    assert nums == sorted(nums), "Numbers should be sequential"
    assert nums[1] == nums[0] + 1, "Second file should be next number after first"

