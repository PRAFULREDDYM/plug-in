"""System resource profiling and model selection."""

import os
import shutil
import psutil
from typing import Dict, Optional, Tuple
from pathlib import Path


class SystemProfile:
    """Profiles system resources and selects appropriate models."""
    
    def __init__(self, device: str = "cpu", cache_dir: Optional[Path] = None):
        self.device = device
        self.cache_dir = cache_dir or Path.home() / ".cache" / "huggingface"
        self._profile = None
    
    def profile_system(self) -> Dict:
        """Profile system resources and return profile dict."""
        if self._profile is not None:
            return self._profile
        
        ram = psutil.virtual_memory()
        total_ram_gb = ram.total / 1e9
        avail_ram_gb = ram.available / 1e9
        
        swap = psutil.swap_memory()
        swap_total = swap.total
        swap_used_ratio = swap.used / swap_total if swap_total > 0 else 0.0
        
        disk = shutil.disk_usage(self.cache_dir if self.cache_dir.exists() else Path.cwd())
        disk_free_gb = disk.free / 1e9
        
        vram_total_gb = None
        vram_avail_gb = None
        if self.device == "cuda":
            try:
                import torch
                if torch.cuda.is_available():
                    vram_total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
                    vram_avail_gb = (torch.cuda.mem_get_info()[0]) / 1e9
            except ImportError:
                pass
        
        if self.device == "cuda" and vram_avail_gb is not None:
            usable_budget_gb = vram_avail_gb * 0.8
        elif self.device == "mps":
            usable_budget_gb = min(avail_ram_gb * 0.45, total_ram_gb * 0.4)
        else:
            usable_budget_gb = min(avail_ram_gb * 0.6, total_ram_gb * 0.5)
        
        low_memory = avail_ram_gb < 2.0
        high_swap = swap_used_ratio > 0.6
        
        self._profile = {
            "device": self.device,
            "ram_total_gb": round(total_ram_gb, 2),
            "ram_avail_gb": round(avail_ram_gb, 2),
            "swap_used_ratio": round(swap_used_ratio, 3),
            "disk_free_gb": round(disk_free_gb, 2),
            "vram_total_gb": round(vram_total_gb, 2) if vram_total_gb else None,
            "vram_avail_gb": round(vram_avail_gb, 2) if vram_avail_gb else None,
            "usable_budget_gb": round(usable_budget_gb, 2),
            "low_memory": low_memory,
            "high_swap": high_swap,
        }
        
        return self._profile
    
    def select_media_model(self, override: Optional[str] = None) -> Tuple[str, list]:
        """Select the heaviest safe media embedding model."""
        if override and override.strip():
            return override.strip(), []
        
        profile = self.profile_system()
        
        candidates = [
            ("openai/clip-vit-large-patch14", 1.7, 2.5),
            ("openai/clip-vit-base-patch16", 0.8, 2.5),
            ("openai/clip-vit-base-patch32", 0.6, 2.5),
        ]
        
        downgrades = []
        
        if profile["low_memory"] or profile["high_swap"]:
            downgrades.append("Low memory or high swap pressure")
            return candidates[-1][0], downgrades
        
        for model_id, download_gb, runtime_mult in candidates:
            if profile["disk_free_gb"] >= download_gb * 2:
                runtime_ram_gb = download_gb * runtime_mult
                if runtime_ram_gb <= profile["usable_budget_gb"]:
                    return model_id, downgrades
                else:
                    downgrades.append(f"Runtime RAM ({runtime_ram_gb:.1f}GB) exceeds budget ({profile['usable_budget_gb']:.1f}GB)")
            else:
                downgrades.append(f"Disk space ({profile['disk_free_gb']:.1f}GB) insufficient for {model_id} ({download_gb * 2:.1f}GB needed)")
        
        return candidates[-1][0], downgrades
    
    def select_asr_model(self, heavy: bool = False, override: Optional[str] = None) -> Tuple[str, list]:
        """Select ASR model based on resources and heavy flag."""
        if override:
            return override, []
        
        profile = self.profile_system()
        
        if heavy:
            candidates = [
                ("medium", 1.4, 3.0),
                ("small", 0.5, 2.0),
                ("base", 0.3, 1.5),
            ]
        else:
            candidates = [
                ("base", 0.3, 1.5),
                ("tiny", 0.1, 1.0),
            ]
        
        downgrades = []
        
        if profile["low_memory"] or profile["high_swap"]:
            downgrades.append("Low memory or high swap pressure")
            return "tiny", downgrades
        
        for model_name, download_gb, runtime_mult in candidates:
            if profile["disk_free_gb"] >= download_gb * 2:
                runtime_ram_gb = download_gb * runtime_mult
                if runtime_ram_gb <= profile["usable_budget_gb"]:
                    return model_name, downgrades
                else:
                    downgrades.append(f"Runtime RAM ({runtime_ram_gb:.1f}GB) exceeds budget ({profile['usable_budget_gb']:.1f}GB)")
            else:
                downgrades.append(f"Disk space ({profile['disk_free_gb']:.1f}GB) insufficient for {model_name} ({download_gb * 2:.1f}GB needed)")
        
        return "tiny", downgrades
    
    def select_text_model(self, override: Optional[str] = None) -> Tuple[str, list]:
        """Select the heaviest safe text embedding model."""
        if override:
            return override, []
        
        profile = self.profile_system()
        
        candidates = [
            ("BAAI/bge-large-en-v1.5", 1.3, 2.5),
            ("sentence-transformers/all-mpnet-base-v2", 0.4, 2.5),
            ("sentence-transformers/all-MiniLM-L6-v2", 0.1, 2.5),
        ]
        
        downgrades = []
        
        if profile["low_memory"] or profile["high_swap"]:
            downgrades.append("Low memory or high swap pressure")
            return candidates[-1][0], downgrades
        
        for model_id, download_gb, runtime_mult in candidates:
            if profile["disk_free_gb"] >= download_gb * 2:
                runtime_ram_gb = download_gb * runtime_mult
                if runtime_ram_gb <= profile["usable_budget_gb"]:
                    return model_id, downgrades
                else:
                    downgrades.append(f"Runtime RAM ({runtime_ram_gb:.1f}GB) exceeds budget ({profile['usable_budget_gb']:.1f}GB)")
            else:
                downgrades.append(f"Disk space insufficient for {model_id}")
        
        return candidates[-1][0], downgrades
    
    def select_video_params(self, override_fps: Optional[float] = None, override_max_frames: Optional[int] = None) -> Tuple[float, int]:
        """Select video sampling parameters based on resources."""
        if override_fps is not None and override_max_frames is not None:
            return override_fps, min(override_max_frames, 32)
        
        profile = self.profile_system()
        total_ram_gb = profile["ram_total_gb"]
        
        if profile["high_swap"]:
            fps, max_frames = 0.5, 6
        elif self.device == "cpu" and total_ram_gb <= 10:
            fps, max_frames = 0.5, 8
        elif self.device == "mps" and total_ram_gb <= 10:
            fps, max_frames = 1.0, 12
        elif total_ram_gb >= 16:
            fps, max_frames = 2.0, 24
        else:
            fps, max_frames = 1.0, 16
        
        if override_fps is not None:
            fps = override_fps
        if override_max_frames is not None:
            max_frames = min(override_max_frames, 32)
        
        return fps, max_frames
    
    def get_batch_size(self) -> int:
        """Get appropriate batch size for embeddings based on device."""
        if self.device == "cuda":
            return 16
        elif self.device == "mps":
            return 8
        else:
            return 4
