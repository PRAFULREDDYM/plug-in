"""Capability management with lazy installation."""

import os
import sys
import subprocess
import json
from pathlib import Path
from typing import Optional, Tuple


def is_offline_mode() -> bool:
    """Check if offline mode is enabled."""
    return bool(
        os.getenv("TRANSFORMERS_OFFLINE") == "1" or
        os.getenv("HF_HUB_OFFLINE") == "1"
    )


def is_interactive() -> bool:
    """Check if running in interactive terminal."""
    return sys.stdin.isatty()


def should_auto_approve() -> bool:
    """Check if auto-approval is enabled via env var."""
    return os.getenv("UNISTRUCT_AUTO_APPROVE_DOWNLOADS") == "1"


def _get_config_path() -> Path:
    """Get path to user config file."""
    home = Path.home()
    config_dir = home / ".unistruct"
    config_dir.mkdir(exist_ok=True)
    return config_dir / "config.json"


def _load_user_preference(extra: str) -> Optional[bool]:
    """Load user preference for installing an extra from cache."""
    try:
        config_path = _get_config_path()
        if config_path.exists():
            with open(config_path, "r") as f:
                config = json.load(f)
                return config.get("extras", {}).get(extra)
    except Exception:
        pass
    return None


def _save_user_preference(extra: str, approved: bool):
    """Save user preference for installing an extra to cache."""
    try:
        config_path = _get_config_path()
        config = {}
        if config_path.exists():
            with open(config_path, "r") as f:
                config = json.load(f)
        
        if "extras" not in config:
            config["extras"] = {}
        config["extras"][extra] = approved
        
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)
    except Exception:
        pass


def ensure_capability(
    name: str,
    extra: str,
    reason: str,
    size_hint_mb: Optional[int] = None,
    yes: bool = False,
    no_download: bool = False,
) -> Tuple[bool, Optional[str]]:
    """Ensure a capability is available, prompting for installation if needed."""
    if is_offline_mode() or no_download:
        skip_reason = "offline/no-download" if is_offline_mode() else "no-download"
        return False, skip_reason
    
    if _check_imports_for_extra(extra):
        return True, None
    
    cached_preference = _load_user_preference(extra)
    if cached_preference is False:
        return False, "deps not installed"
    
    auto_approve = yes or should_auto_approve()
    
    if not is_interactive() and not auto_approve:
        return False, "deps not installed"
    
    if is_interactive() and not auto_approve and cached_preference is None:
        install_extra = "ml" if extra in ("ner", "embed") else extra
        deps = _get_extra_deps(extra)
        deps_str = ", ".join(deps) if deps else "extra dependencies"
        size_str = f" (~{size_hint_mb} MB)" if size_hint_mb else ""
        prompt = f"{name} requires extra deps ({deps_str}){size_str}. Install now? [y/N]: "
        try:
            response = input(prompt).strip().lower()
            approved = response in ("y", "yes")
            _save_user_preference(extra, approved)
            if not approved:
                return False, "deps not installed"
        except (EOFError, KeyboardInterrupt):
            _save_user_preference(extra, False)
            return False, "deps not installed"
    elif cached_preference is True:
        pass
    
    install_extra = "ml" if extra in ("ner", "embed") else extra
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", f"unistruct[{install_extra}]"],
            capture_output=True,
         text=True, check=False)
        if result.returncode != 0:
            return False, "deps not installed"
        
        if _check_imports_for_extra(extra):
            return True, None
        else:
            return False, "deps not installed"
    except Exception:
        return False, "deps not installed"


def _get_extra_deps(extra: str) -> list[str]:
    """Get list of dependency names for an extra."""
    if extra == "embed" or extra == "ml":
        return ["sentence-transformers", "transformers", "torch"]
    elif extra == "ner":
        return ["transformers", "torch"]
    elif extra == "ocr_plus":
        return ["paddleocr"]
    elif extra == "asr":
        return ["openai-whisper"]
    return []


def _check_imports_for_extra(extra: str) -> bool:
    """Check if imports for an extra are available."""
    if extra == "ner":
        try:
            import torch
            import transformers
            return True
        except ImportError:
            return False
    elif extra == "embed":
        try:
            import torch
            import transformers
            import sentence_transformers
            return True
        except ImportError:
            return False
    elif extra == "ocr_plus":
        try:
            import paddleocr
            return True
        except ImportError:
            return False
    elif extra == "asr":
        try:
            import whisper
            return True
        except ImportError:
            return False
    return False
