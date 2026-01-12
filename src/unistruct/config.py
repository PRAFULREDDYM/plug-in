"""Configuration and profile settings."""

import os
from enum import Enum
from typing import Optional


class Profile(str, Enum):
    """Processing profiles."""
    TINY = "tiny"
    FAST = "fast"
    QUALITY = "quality"


class Device(str, Enum):
    """Device selection."""
    AUTO = "auto"
    CPU = "cpu"
    MPS = "mps"
    CUDA = "cuda"


class OCREngine(str, Enum):
    """OCR engine options."""
    AUTO = "auto"
    TESSERACT = "tesseract"
    PADDLE = "paddle"


class EmbedMediaPreset(str, Enum):
    """Media embedding preset options."""
    LIGHT = "light"
    HEAVY = "heavy"


class Config:
    """Runtime configuration."""
    
    def __init__(
        self,
        profile: Profile = Profile.TINY,
        device: Device = Device.AUTO,
        no_download: bool = False,
        yes: bool = False,
        disable_lang: bool = False,
        disable_intent: bool = False,
        disable_ner: bool = False,
        no_embed: bool = False,
        ocr_engine: OCREngine = OCREngine.AUTO,
        check_model_sources: bool = False,
        ner_raw: bool = False,
        embed_media: bool = True,
        video_fps: float = None,
        video_max_frames: int = None,
        image_embed_model: str = None,
        video_embed_model: str = None,
        text_embed_model: str = None,
        embed_media_preset: EmbedMediaPreset = None,
        asr_enabled: bool = True,
        asr_heavy: bool = False,
        asr_model: str = None,
    ):
        self.profile = profile
        self.device = self._resolve_device(device)
        self.no_download = no_download
        if not yes:
            yes = os.getenv("UNISTRUCT_AUTO_APPROVE_DOWNLOADS") == "1"
        self.yes = yes
        self.disable_lang = disable_lang
        self.disable_intent = disable_intent
        self.disable_ner = disable_ner
        self.no_embed = no_embed
        self.ocr_engine = ocr_engine
        self.check_model_sources = check_model_sources
        self.ner_raw = ner_raw
        
        self.embed_media = embed_media
        self.image_embed_model = image_embed_model
        self.video_embed_model = video_embed_model
        self.video_fps = video_fps
        self.video_max_frames = video_max_frames
        
        self.text_embed_model = text_embed_model
        
        self.asr_enabled = asr_enabled
        self.asr_heavy = asr_heavy
        self.asr_model = asr_model
    
    @staticmethod
    def _resolve_device(device: Device) -> Device:
        """Resolve device from env or auto-detect."""
        env_device = os.getenv("UNISTRUCT_DEVICE")
        if env_device:
            try:
                return Device(env_device.lower())
            except ValueError:
                pass
        
        if device != Device.AUTO:
            return device
        
        if os.getenv("CUDA_VISIBLE_DEVICES"):
            return Device.CUDA
        try:
            import platform
            if platform.system() == "Darwin":
                return Device.MPS
        except ImportError:
            pass
        
        return Device.CPU
    
    def get_effective_device(self) -> str:
        """Get device string for model loading."""
        if self.device == Device.AUTO:
            return "cpu"
        return self.device.value
