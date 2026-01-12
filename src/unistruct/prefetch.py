"""Automatic model prefetching with cache management."""

import json
import hashlib
from pathlib import Path
from typing import Optional, Tuple
from unistruct.config import Config
from unistruct.system_profile import SystemProfile
from unistruct.utils.model_utils import normalize_model_id, ensure_model_id


def ensure_models_prefetched(config: Config, system_profile: SystemProfile, runtime) -> Tuple[bool, Optional[str]]:
    """Ensure required models are prefetched based on system profile and config."""
    if config.no_download or _is_offline_mode():
        error_msg = "prefetch: downloads disabled"
        file_type = runtime.metadata.get("file_type", "")
        if file_type in ("image", "video") and config.embed_media:
            runtime.stage_errors.append(f"prefetch: {error_msg}")
        else:
            runtime.add_error("prefetch", error_msg)
            if config.embed_media or (not config.no_embed and (runtime.text or runtime.metadata.get("has_media", False))):
                runtime.needs_review = True
        return False, error_msg
    
    needs_media_model = config.embed_media and (
        runtime.metadata.get("has_media", False) or 
        runtime.metadata.get("file_type", "") in ("image", "video")
    )
    needs_text_model = not config.no_embed and (
        runtime.text or 
        runtime.metadata.get("has_media", False) or
        runtime.metadata.get("file_type", "") in ("text", "pdf", "pptx")
    )
    
    prefetch_errors = []
    
    if needs_media_model:
        media_model_id = getattr(config, 'image_embed_model', None)
        if not normalize_model_id(media_model_id):
            media_model_id, _ = system_profile.select_media_model()
        
        media_model_id = ensure_model_id(media_model_id, "openai/clip-vit-base-patch32")
        
        if media_model_id and not _is_model_cached(media_model_id, system_profile, "media"):
            try:
                prefetch_clip(media_model_id, system_profile)
                _mark_model_cached(media_model_id, system_profile, "media")
            except Exception as e:
                prefetch_errors.append(f"Media model prefetch failed: {str(e)}")
        elif not media_model_id:
            prefetch_errors.append("prefetch: no model selected for clip")
            runtime.needs_review = True
    
    if needs_text_model:
        text_model_id = getattr(config, 'text_embed_model', None)
        if not normalize_model_id(text_model_id):
            text_model_id, _ = system_profile.select_text_model()
        
        text_model_id = ensure_model_id(text_model_id, "sentence-transformers/all-MiniLM-L6-v2")
        
        if text_model_id and not _is_model_cached(text_model_id, system_profile, "text"):
            try:
                prefetch_text(text_model_id, system_profile)
                _mark_model_cached(text_model_id, system_profile, "text")
            except Exception as e:
                prefetch_errors.append(f"Text model prefetch failed: {str(e)}")
        elif not text_model_id:
            prefetch_errors.append("prefetch: no model selected for text")
            runtime.needs_review = True
    
    if prefetch_errors:
        error_msg = "; ".join(prefetch_errors)
        runtime.add_error("prefetch", error_msg)
        return False, error_msg
    
    return True, None


def prefetch_clip(model_id: str, system_profile: SystemProfile) -> None:
    """Prefetch CLIP model, preferring safetensors but falling back to .bin if needed."""
    model_id = normalize_model_id(model_id) or "openai/clip-vit-base-patch32"
    if not model_id:
        raise ValueError("Invalid model_id: None or empty")
    
    from huggingface_hub import snapshot_download
    
    safetensors_patterns = [
        "*.json",
        "*.txt",
        "*.md",
        "config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "special_tokens_map.json",
        "model.safetensors",
        "model.safetensors.index.json",
        "model-*.safetensors",
    ]
    
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    local_dir = snapshot_download(
        repo_id=model_id,
        cache_dir=cache_dir,
        allow_patterns=safetensors_patterns,
        ignore_patterns=["*.bin", "*.h5", "*.ot", "*.msgpack"],
        local_files_only=False,
    )
    
    local_path = Path(local_dir)
    has_safetensors = (
        (local_path / "model.safetensors").exists() or
        (local_path / "model.safetensors.index.json").exists() or
        any(local_path.glob("model-*.safetensors"))
    )
    
    if not has_safetensors:
        fallback_patterns = safetensors_patterns + ["pytorch_model.bin"]
        snapshot_download(
            repo_id=model_id,
            cache_dir=cache_dir,
            allow_patterns=fallback_patterns,
            ignore_patterns=["*.h5", "*.ot", "*.msgpack", "model-*.bin"],
            local_files_only=False,
        )


def prefetch_text(model_id: str, system_profile: SystemProfile) -> None:
    """Prefetch text embedding model using safetensors-only download."""
    model_id = normalize_model_id(model_id) or "sentence-transformers/all-MiniLM-L6-v2"
    if not model_id:
        raise ValueError("Invalid model_id: None or empty")
    
    from huggingface_hub import snapshot_download
    
    allow_patterns = [
        "*.safetensors",
        "*.json",
        "merges.txt",
        "vocab.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "*.model",
        "*.vocab",
        "*.merges",
    ]
    ignore_patterns = ["*.bin", "*.h5", "*.ot", "*.msgpack"]
    
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    snapshot_download(
        repo_id=model_id,
        cache_dir=cache_dir,
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
    )


def _is_offline_mode() -> bool:
    """Check if offline mode is enabled."""
    import os
    return os.getenv("TRANSFORMERS_OFFLINE") == "1" or os.getenv("HF_HUB_OFFLINE") == "1"


def _get_cache_marker_path() -> Path:
    """Get path to cache marker file."""
    cache_dir = Path.home() / ".cache" / "unistruct"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "prefetch_cache.json"


def _get_cache_key(model_id: str, system_profile: SystemProfile, model_type: str) -> str:
    """Generate cache key for a model."""
    profile = system_profile.profile_system()
    key_data = {
        "model_id": model_id,
        "model_type": model_type,
        "device": profile["device"],
        "ram_total_gb": profile["ram_total_gb"],
    }
    key_str = json.dumps(key_data, sort_keys=True)
    return hashlib.sha256(key_str.encode()).hexdigest()[:16]


def _is_model_cached(model_id: str, system_profile: SystemProfile, model_type: str) -> bool:
    """Check if model is already cached."""
    model_id = normalize_model_id(model_id) or "unknown"
    
    cache_path = _get_cache_marker_path()
    if not cache_path.exists():
        return False
    
    try:
        with open(cache_path, "r") as f:
            cache = json.load(f)
        
        cache_key = _get_cache_key(model_id, system_profile, model_type)
        return cache_key in cache.get("models", {})
    except Exception:
        return False


def _mark_model_cached(model_id: str, system_profile: SystemProfile, model_type: str) -> None:
    """Mark model as cached."""
    model_id = normalize_model_id(model_id) or "unknown"
    
    cache_path = _get_cache_marker_path()
    
    try:
        if cache_path.exists():
            with open(cache_path, "r") as f:
                cache = json.load(f)
        else:
            cache = {"models": {}}
        
        cache_key = _get_cache_key(model_id, system_profile, model_type)
        cache["models"][cache_key] = {
            "model_id": model_id,
            "model_type": model_type,
            "cached_at": str(Path.home() / ".cache" / "huggingface" / "hub"),
        }
        
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=2)
    except Exception:
        pass
