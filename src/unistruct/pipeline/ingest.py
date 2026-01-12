"""Ingest stage: load file bytes and metadata."""

import os
from pathlib import Path
from typing import Dict
from unistruct.runtime import Runtime


def run_ingest(file_path: str, runtime: Runtime) -> bool:
    """Ingest file: load bytes and basic metadata."""
    try:
        path = Path(file_path)
        
        if not path.exists():
            runtime.add_error("ingest", f"File not found: {file_path}")
            return False
        
        with open(file_path, "rb") as f:
            bytes_data = f.read()
        
        existing_file_type = runtime.metadata.get("file_type", "")
        
        runtime.metadata = {
            "file_path": str(file_path),
            "file_name": path.name,
            "file_size": len(bytes_data),
            "file_extension": path.suffix.lower(),
        }
        
        if existing_file_type:
            runtime.metadata["file_type"] = existing_file_type
        
        runtime.metadata["_bytes"] = bytes_data
        
        file_type = runtime.metadata.get("file_type", "")
        
        if file_type == "pdf" or path.suffix.lower() == ".pdf":
            try:
                import logging
                import warnings
                from pypdf import PdfReader
                from PIL import Image
                import io
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="incorrect startxref pointer*")
                    warnings.filterwarnings("ignore", message="parsing for Object Streams*")
                    pypdf_logger = logging.getLogger("pypdf._reader")
                    original_level = pypdf_logger.level
                    try:
                        pypdf_logger.setLevel(logging.ERROR)
                        reader = PdfReader(file_path)
                    finally:
                        pypdf_logger.setLevel(original_level)
                
                text_parts = []
                media_images = []
                
                for page_num, page in enumerate(reader.pages):
                    page_text = page.extract_text() or ""
                    text_parts.append(page_text)
                    
                    try:
                        if "/XObject" in page.get("/Resources", {}):
                            xobjects = page["/Resources"]["/XObject"].get_object()
                            for obj_name in xobjects:
                                obj = xobjects[obj_name]
                                if obj.get("/Subtype") == "/Image":
                                    try:
                                        if "/Filter" in obj:
                                            filter_name = obj["/Filter"]
                                            if filter_name == "/DCTDecode":
                                                img_data = obj.get_data()
                                                img = Image.open(io.BytesIO(img_data))
                                                media_images.append(img)
                                            elif filter_name == "/FlateDecode":
                                                img_data = obj.get_data()
                                                img = Image.open(io.BytesIO(img_data))
                                                media_images.append(img)
                                    except Exception:
                                        pass
                    except Exception:
                        pass
                
                extracted_text = "\n".join(text_parts).strip()
                
                if extracted_text:
                    runtime.text = extracted_text
                    runtime.metadata["pdf_text_length"] = len(extracted_text)
                    runtime.metadata["pdf_has_text"] = True
                else:
                    runtime.metadata["pdf_text_length"] = 0
                    runtime.metadata["pdf_has_text"] = False
                
                if media_images:
                    runtime.metadata["media_images"] = media_images
                    runtime.metadata["has_media"] = True
                else:
                    runtime.metadata["has_media"] = False
                    
            except Exception as e:
                runtime.metadata["pdf_text_length"] = 0
                runtime.metadata["pdf_has_text"] = False
                runtime.metadata["has_media"] = False
        
        elif path.suffix.lower() in (".pptx", ".ppt"):
            try:
                from pptx import Presentation
                from PIL import Image
                import io
                
                prs = Presentation(file_path)
                media_images = []
                
                for slide_num, slide in enumerate(prs.slides):
                    for shape in slide.shapes:
                        if hasattr(shape, "image"):
                            try:
                                img_data = shape.image.blob
                                img = Image.open(io.BytesIO(img_data))
                                media_images.append(img)
                            except Exception:
                                pass
                
                if media_images:
                    runtime.metadata["media_images"] = media_images
                    runtime.metadata["has_media"] = True
                else:
                    runtime.metadata["has_media"] = False
            except ImportError:
                runtime.metadata["has_media"] = False
            except Exception:
                runtime.metadata["has_media"] = False
        
        elif file_type == "image" or path.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"):
            try:
                from PIL import Image
                import io
                img = Image.open(io.BytesIO(bytes_data))
                runtime.metadata["media_images"] = [img]
                runtime.metadata["has_media"] = True
            except Exception:
                runtime.metadata["has_media"] = False
        
        elif file_type == "text" or path.suffix.lower() in (".txt", ".md", ".csv", ".json", ".xml", ".html"):
            try:
                runtime.text = bytes_data.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    runtime.text = bytes_data.decode("latin-1")
                except Exception:
                    pass
        
        runtime.mark_stage("ingest")
        return True
    except Exception as e:
        runtime.add_error("ingest", str(e))
        return False
