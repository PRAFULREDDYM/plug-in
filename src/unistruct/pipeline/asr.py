"""Automatic Speech Recognition stage using faster-whisper."""

import tempfile
import os
from typing import Optional
from unistruct.runtime import Runtime
from unistruct.config import Config
from unistruct.model_registry import ModelRegistry


def run_asr(runtime: Runtime, config: Config, model_registry: ModelRegistry, system_profile=None) -> bool:
    """Transcribe audio/video to text using faster-whisper (lightweight) or openai-whisper (heavy)."""
    try:
        if not config.asr_enabled:
            return True
        
        bytes_data = runtime.metadata.get("_bytes")
        if not bytes_data:
            runtime.add_error("asr", "No audio/video data available")
            return False
        
        try:
            from faster_whisper import WhisperModel
            has_faster_whisper = True
        except ImportError:
            has_faster_whisper = False
        
        has_openai_whisper = False
        if config.asr_heavy:
            try:
                import whisper
                has_openai_whisper = True
            except ImportError:
                has_openai_whisper = False
        
        if not has_faster_whisper and not has_openai_whisper:
            if config.asr_heavy:
                error_msg = "asr: heavy ASR deps missing (install unistruct[asr-heavy])"
                runtime.stage_errors.append(error_msg)
                runtime.needs_review = True
                return False
            else:
                return True
        
        model_name = config.asr_model
        if not model_name and system_profile:
            model_name, downgrades = system_profile.select_asr_model(heavy=config.asr_heavy)
            if downgrades:
                runtime.metadata.setdefault("model_selection", {})["downgrades"] = downgrades
        
        if not model_name:
            model_name = "tiny"
        
        use_faster_whisper = has_faster_whisper and (not config.asr_heavy or not has_openai_whisper)
        
        if use_faster_whisper:
            return _run_faster_whisper(runtime, model_name, bytes_data, config)
        elif has_openai_whisper:
            return _run_openai_whisper(runtime, model_name, bytes_data, config)
        else:
            if config.asr_heavy:
                runtime.stage_errors.append("asr: heavy ASR requested but deps missing (install unistruct[asr-heavy])")
                runtime.needs_review = True
                return False
            else:
                return True
    
    except Exception as e:
        runtime.add_error("asr", str(e))
        return False


def _run_faster_whisper(runtime: Runtime, model_name: str, bytes_data: bytes, config: Config) -> bool:
    """Run ASR using faster-whisper (lightweight, fast)."""
    try:
        from faster_whisper import WhisperModel
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(bytes_data)
            tmp_path = tmp.name
        
        try:
            device = config.get_effective_device()
            compute_type = "int8" if device == "cpu" else "float16"
            
            model = WhisperModel(model_name, device=device, compute_type=compute_type)
            
            segments, info = model.transcribe(tmp_path, beam_size=5)
            
            text_parts = []
            for segment in segments:
                text_parts.append(segment.text)
            
            text = " ".join(text_parts).strip()
            
            if text:
                if runtime.text:
                    runtime.text = runtime.text + "\n" + text
                else:
                    runtime.text = text
                runtime.mark_stage("asr")
                return True
            else:
                runtime.stage_errors.append("asr: no audio stream")
                return True
        
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    
    except ImportError:
        return True
    except Exception as e:
        runtime.add_error("asr", f"faster-whisper error: {str(e)}")
        return False


def _run_openai_whisper(runtime: Runtime, model_name: str, bytes_data: bytes, config: Config) -> bool:
    """Run ASR using openai-whisper (heavy, high quality)."""
    try:
        import whisper
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(bytes_data)
            tmp_path = tmp.name
        
        try:
            device = config.get_effective_device()
            model = whisper.load_model(model_name, device=device)
            
            result = model.transcribe(tmp_path)
            text = result.get("text", "").strip()
            
            if text:
                if runtime.text:
                    runtime.text = runtime.text + "\n" + text
                else:
                    runtime.text = text
                runtime.mark_stage("asr")
                return True
            else:
                runtime.stage_errors.append("asr: no audio stream")
                return True
        
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    
    except ImportError:
        runtime.stage_errors.append("asr: openai-whisper not available (install unistruct[asr-heavy])")
        runtime.needs_review = True
        return False
    except Exception as e:
        runtime.add_error("asr", f"openai-whisper error: {str(e)}")
        return False
