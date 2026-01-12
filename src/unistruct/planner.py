"""Stage planning based on file type and configuration."""

import os
from pathlib import Path
from typing import List, Dict, Optional
from unistruct.config import Config, OCREngine


class FileType:
    """Detected file type."""
    PDF = "pdf"
    PPTX = "pptx"
    IMAGE = "image"
    TEXT = "text"
    AUDIO = "audio"
    VIDEO = "video"
    UNKNOWN = "unknown"


class Stage:
    """Pipeline stage names."""
    INGEST = "ingest"
    OCR = "ocr"
    CLEAN = "clean"
    CHUNK = "chunk"
    LANG = "lang"
    INTENT = "intent"
    NER = "ner"
    EMBED = "embed"
    EMBED_MEDIA = "embed_media"
    ASR = "asr"


class Planner:
    """Plan pipeline stages based on file and config."""
    
    def __init__(self, file_path: str, config: Config):
        self.file_path = file_path
        self.config = config
        self.file_type: Optional[FileType] = None
        self.has_text: bool = False
        self.stages: List[str] = []
    
    def detect_file_type(self) -> str:
        """Detect file type from path and mime type."""
        path = Path(self.file_path)
        ext = path.suffix.lower()
        
        try:
            import magic
            mime_type = magic.from_file(self.file_path, mime=True)
        except Exception:
            mime_type = ""
        
        if ext == ".pdf" or "pdf" in mime_type:
            self.file_type = FileType.PDF
        elif ext in (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp") or mime_type.startswith("image/"):
            self.file_type = FileType.IMAGE
        elif ext in (".txt", ".md", ".csv", ".json", ".xml", ".html") or mime_type.startswith("text/"):
            self.file_type = FileType.TEXT
        elif ext in (".ppt", ".pptx") or "presentation" in mime_type or "powerpoint" in mime_type:
            self.file_type = FileType.PPTX
        elif ext in (".mp3", ".wav", ".flac", ".ogg", ".m4a") or mime_type.startswith("audio/"):
            self.file_type = FileType.AUDIO
        elif ext in (".mp4", ".avi", ".mov", ".mkv", ".webm") or mime_type.startswith("video/"):
            self.file_type = FileType.VIDEO
        else:
            self.file_type = FileType.UNKNOWN
        
        return self.file_type
    
    def check_pdf_text(self) -> bool:
        """Check if PDF has extractable text."""
        if self.file_type != FileType.PDF:
            return False
        
        try:
            import logging
            import warnings
            from pypdf import PdfReader
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="incorrect startxref pointer*")
                warnings.filterwarnings("ignore", message="parsing for Object Streams*")
                pypdf_logger = logging.getLogger("pypdf._reader")
                original_level = pypdf_logger.level
                try:
                    pypdf_logger.setLevel(logging.ERROR)
                    reader = PdfReader(self.file_path)
                finally:
                    pypdf_logger.setLevel(original_level)
            text_length = 0
            for page in reader.pages[:5]:
                text_length += len(page.extract_text() or "")
                if text_length >= 100:
                    break
            self.has_text = text_length >= 100
            return self.has_text
        except Exception:
            return False
    
    def build_plan(self) -> List[str]:
        """Build stage plan based on file type and config."""
        self.detect_file_type()
        
        stages = [Stage.INGEST]
        
        text_possible = False
        if self.file_type == FileType.TEXT:
            text_possible = True
        elif self.file_type in (FileType.PDF, FileType.PPTX):
            text_possible = True
            if self.file_type == FileType.PDF:
                self.check_pdf_text()
        elif self.file_type in (FileType.IMAGE, FileType.VIDEO):
            text_possible = False
        elif self.file_type == FileType.AUDIO:
            text_possible = True
        
        has_media = False
        if self.file_type in (FileType.IMAGE, FileType.VIDEO):
            has_media = True
        elif self.file_type in (FileType.PDF, FileType.PPTX):
            has_media = True
        
        if has_media or self.file_type in (FileType.PDF, FileType.PPTX, FileType.IMAGE, FileType.VIDEO):
            if self.file_type == FileType.PDF:
                if has_media:
                    stages.append(Stage.OCR)
                elif not self.has_text:
                    stages.append(Stage.OCR)
            elif self.file_type == FileType.PPTX:
                stages.append(Stage.OCR)
            else:
                stages.append(Stage.OCR)
        
        if self.config.asr_enabled and self.file_type in (FileType.AUDIO, FileType.VIDEO):
            stages.append(Stage.ASR)
        
        if (has_media or self.file_type in (FileType.IMAGE, FileType.VIDEO)) and self.config.embed_media:
            stages.append(Stage.EMBED_MEDIA)
        
        if text_possible:
            stages.append(Stage.CLEAN)
            
            if not self.config.disable_lang:
                stages.append(Stage.LANG)
            
            if not self.config.disable_intent:
                stages.append(Stage.INTENT)
            
            if not self.config.disable_ner:
                stages.append(Stage.NER)
            
            stages.append(Stage.CHUNK)
            
            if not self.config.no_embed:
                stages.append(Stage.EMBED)
        
        self.stages = stages
        return stages
    
    def get_plan_summary(self) -> Dict:
        """Get human-readable plan summary."""
        return {
            "file_type": self.file_type,
            "has_text": self.has_text if self.file_type == FileType.PDF else None,
            "stages": self.stages,
            "config": {
                "profile": self.config.profile.value,
                "device": self.config.device.value,
                "ocr_engine": self.config.ocr_engine.value,
            }
        }
    
    def print_plan(self):
        """Print the execution plan."""
        from unistruct.capabilities import is_offline_mode
        
        summary = self.get_plan_summary()
        downloads_allowed = not (self.config.no_download or is_offline_mode())
        downloads_status = "allowed" if downloads_allowed else "blocked"
        
        print("\n" + "="*60)
        print("EXECUTION PLAN")
        print("="*60)
        print(f"File: {os.path.basename(self.file_path)}")
        print(f"Type: {summary['file_type']}")
        if summary['has_text'] is not None:
            print(f"PDF has extractable text: {summary['has_text']}")
        print(f"Profile: {summary['config']['profile']}")
        print(f"Device: {summary['config']['device']}")
        print(f"OCR Engine: {summary['config']['ocr_engine']}")
        print(f"Downloads: {downloads_status}")
        print("\nStages:")
        for i, stage in enumerate(summary['stages'], 1):
            print(f"  {i}. {stage}")
        print("="*60 + "\n")
