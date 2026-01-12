"""OCR stage: extract text from images/PDFs."""

from typing import Optional
from unistruct.runtime import Runtime
from unistruct.config import Config, OCREngine
from unistruct.capabilities import ensure_capability
import psutil


def run_ocr(runtime: Runtime, config: Config) -> bool:
    """Run OCR on image, PDF, or extracted images from PDFs/PPTX."""
    try:
        file_type = runtime.metadata.get("file_type", "")
        bytes_data = runtime.metadata.get("_bytes")
        media_images = runtime.metadata.get("media_images", [])
        
        engine = _select_ocr_engine(config, runtime)
        
        ocr_texts = []
        
        if media_images:
            for img in media_images:
                try:
                    if engine == OCREngine.PADDLE:
                        text = _ocr_image_paddle(img, config)
                    else:
                        text = _ocr_image_tesseract(img)
                    if text:
                        ocr_texts.append(text)
                except Exception as e:
                    pass
        
        if not media_images and bytes_data:
            if engine == OCREngine.PADDLE:
                text = _run_paddle_ocr(runtime, config, bytes_data, return_text=True)
            else:
                text = _run_tesseract_ocr(runtime, bytes_data, return_text=True)
            if text:
                ocr_texts.append(text)
        
        combined_text = "\n".join(ocr_texts).strip()
        
        if combined_text:
            if runtime.text:
                runtime.text = runtime.text + "\n" + combined_text
            else:
                runtime.text = combined_text
            runtime.mark_stage("ocr")
            return True
        else:
            runtime.mark_stage("ocr")
            return True
    
    except Exception as e:
        runtime.add_error("ocr", str(e))
        return False


def _select_ocr_engine(config: Config, runtime: Runtime) -> OCREngine:
    """Select OCR engine based on config and system resources."""
    if config.ocr_engine == OCREngine.PADDLE:
        capability_available, _ = ensure_capability(
            "PaddleOCR",
            "ocr_plus",
            "OCR processing",
            size_hint_mb=500,
            yes=config.yes,
            no_download=config.no_download,
        )
        if not capability_available:
            runtime.add_error("ocr", "PaddleOCR not available, falling back to Tesseract")
            return OCREngine.TESSERACT
        return OCREngine.PADDLE
    
    if config.profile.value == "tiny":
        return OCREngine.TESSERACT
    
    try:
        mem_gb = psutil.virtual_memory().total / (1024**3)
        if mem_gb < 8:
            return OCREngine.TESSERACT
    except Exception:
        pass
    
    return OCREngine.TESSERACT


def _ocr_image_tesseract(img) -> str:
    """Run Tesseract OCR on a PIL image."""
    try:
        import pytesseract
        text = pytesseract.image_to_string(img)
        return text.strip()
    except ImportError:
        return ""
    except Exception:
        return ""


def _ocr_image_paddle(img, config: Config) -> str:
    """Run PaddleOCR on a PIL image."""
    try:
        from paddleocr import PaddleOCR
        import numpy as np
        
        ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
        img_array = np.array(img)
        result = ocr.ocr(img_array, cls=True)
        
        text_parts = []
        if result and result[0]:
            for line in result[0]:
                if line and len(line) >= 2:
                    text_parts.append(line[1][0])
        
        return "\n".join(text_parts).strip()
    except ImportError:
        return ""
    except Exception:
        return ""


def _run_tesseract_ocr(runtime: Runtime, bytes_data: bytes, return_text: bool = False) -> bool:
    """Run Tesseract OCR."""
    try:
        from PIL import Image
        import io
        
        image = Image.open(io.BytesIO(bytes_data))
        
        text = _ocr_image_tesseract(image)
        
        if text:
            if return_text:
                return text
            runtime.text = (runtime.text or "") + "\n" + text if runtime.text else text
            runtime.mark_stage("ocr")
            return True
        else:
            if return_text:
                return ""
            return True
    
    except ImportError:
        if return_text:
            return ""
        runtime.add_error("ocr", "pytesseract not installed (install with: pip install pytesseract)")
        return False
    except Exception as e:
        if return_text:
            return ""
        runtime.add_error("ocr", f"Tesseract error: {str(e)}")
        return False


def _run_paddle_ocr(runtime: Runtime, config: Config, bytes_data: bytes, return_text: bool = False) -> bool:
    """Run PaddleOCR."""
    try:
        from paddleocr import PaddleOCR
        from PIL import Image
        import io
        import numpy as np
        
        ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
        
        image = Image.open(io.BytesIO(bytes_data))
        img_array = np.array(image)
        
        result = ocr.ocr(img_array, cls=True)
        
        text_parts = []
        if result and result[0]:
            for line in result[0]:
                if line and len(line) >= 2:
                    text_parts.append(line[1][0])
        
        text = "\n".join(text_parts).strip()
        
        if text:
            if return_text:
                return text
            runtime.text = (runtime.text or "") + "\n" + text if runtime.text else text
            runtime.mark_stage("ocr")
            return True
        else:
            if return_text:
                return ""
            return True
    
    except ImportError:
        if return_text:
            return ""
        runtime.add_error("ocr", "PaddleOCR not available")
        return False
    except Exception as e:
        if return_text:
            return ""
        runtime.add_error("ocr", f"PaddleOCR error: {str(e)}")
        return False
