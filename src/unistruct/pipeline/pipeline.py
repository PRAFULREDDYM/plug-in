"""Main pipeline orchestrator."""

import json
from unistruct.config import Config
from unistruct.runtime import Runtime
from unistruct.planner import Planner, Stage
from unistruct.model_registry import ModelRegistry
from unistruct.system_profile import SystemProfile
from unistruct.prefetch import ensure_models_prefetched
from unistruct.pipeline import ingest, ocr, clean, chunk, lang, intent, ner, embed, embed_media, asr


def run_pipeline(file_path: str, config: Config) -> dict:
    """Run the complete processing pipeline."""
    runtime = Runtime(config)
    
    model_registry = ModelRegistry()
    device_str = config.get_effective_device()
    model_registry.set_device(device_str)
    
    system_profile = SystemProfile(device=device_str)
    profile_data = system_profile.profile_system()
    
    runtime.metadata["model_selection"] = {
        "device": profile_data["device"],
        "ram_total_gb": profile_data["ram_total_gb"],
        "ram_avail_gb": profile_data["ram_avail_gb"],
        "swap_used_ratio": profile_data["swap_used_ratio"],
        "disk_free_gb": profile_data["disk_free_gb"],
        "selected": {},
        "downgrades": [],
    }
    
    planner = Planner(file_path, config)
    stages = planner.build_plan()
    
    runtime.metadata["file_type"] = planner.file_type
    
    planner.print_plan()
    
    for stage_name in stages:
        success = False
        
        if stage_name == Stage.INGEST:
            success = ingest.run_ingest(file_path, runtime)
            ensure_models_prefetched(config, system_profile, runtime)
        
        elif stage_name == Stage.OCR:
            success = ocr.run_ocr(runtime, config)
            text_str = (runtime.text or "").strip()
            if success and not text_str:
                runtime.stage_errors = [e for e in runtime.stage_errors if "ocr" not in e.lower() or "no text" not in e.lower()]
                runtime.stage_errors.append("ocr: no text found")
                file_type = runtime.metadata.get("file_type", "")
                if file_type in ("image", "video"):
                    runtime.needs_review = False
                else:
                    runtime.needs_review = False
        
        elif stage_name == Stage.CLEAN:
            success = clean.run_clean(runtime)
        
        elif stage_name == Stage.CHUNK:
            success = chunk.run_chunk(runtime)
        
        elif stage_name == Stage.LANG:
            success = lang.run_lang(runtime, config)
        
        elif stage_name == Stage.INTENT:
            success = intent.run_intent(runtime, config)
        
        elif stage_name == Stage.NER:
            success = ner.run_ner(runtime, config, model_registry)
        
        elif stage_name == Stage.EMBED:
            success = embed.run_embed(runtime, config, model_registry, system_profile)
            if success and system_profile:
                if "model_selection" not in runtime.metadata:
                    runtime.metadata["model_selection"] = {"selected": {}, "downgrades": []}
                if "selected" not in runtime.metadata["model_selection"]:
                    runtime.metadata["model_selection"]["selected"] = {}
                
                text_model, downgrades = system_profile.select_text_model(getattr(config, 'text_embed_model', None))
                if text_model:
                    runtime.metadata["model_selection"]["selected"]["text_model"] = text_model
                if downgrades:
                    if "downgrades" not in runtime.metadata["model_selection"]:
                        runtime.metadata["model_selection"]["downgrades"] = []
                    runtime.metadata["model_selection"]["downgrades"].extend(downgrades)
        
        elif stage_name == Stage.EMBED_MEDIA:
            try:
                success = embed_media.run_embed_media(runtime, config, model_registry, system_profile)
            except Exception as e:
                runtime.add_error("embed_media", f"Unexpected error: {str(e)}")
                runtime.mark_stage("embed_media")
                success = False
            
            if success and system_profile:
                if "model_selection" not in runtime.metadata:
                    runtime.metadata["model_selection"] = {"selected": {}, "downgrades": []}
                if "selected" not in runtime.metadata["model_selection"]:
                    runtime.metadata["model_selection"]["selected"] = {}
                
                media_model, downgrades = system_profile.select_media_model(getattr(config, 'image_embed_model', None))
                fps, max_frames = system_profile.select_video_params(
                    getattr(config, 'video_fps', None),
                    getattr(config, 'video_max_frames', None)
                )
                runtime.metadata["model_selection"]["selected"]["media_model"] = media_model
                runtime.metadata["model_selection"]["selected"]["video_fps"] = fps
                runtime.metadata["model_selection"]["selected"]["video_max_frames"] = max_frames
                if downgrades:
                    if "downgrades" not in runtime.metadata["model_selection"]:
                        runtime.metadata["model_selection"]["downgrades"] = []
                    runtime.metadata["model_selection"]["downgrades"].extend(downgrades)
            
            if success:
                file_type = runtime.metadata.get("file_type", "")
                embeddings = runtime.metadata.get("embeddings", [])
                if file_type in ("image", "video") and embeddings:
                    runtime.needs_review = False
        
        elif stage_name == Stage.ASR:
            try:
                success = asr.run_asr(runtime, config, model_registry, system_profile)
            except Exception as e:
                runtime.add_error("asr", f"Unexpected error: {str(e)}")
                runtime.mark_stage("asr")
                success = False
        
        if stage_name not in runtime.stages_ran:
            runtime.mark_stage(stage_name)
        
        if not success and stage_name != Stage.CHUNK:
            pass
    
    file_type = runtime.metadata.get("file_type", "")
    if file_type in ("image", "video"):
        embeddings = runtime.metadata.get("embeddings", [])
        if embeddings and "embed_media" in runtime.stages_ran:
            has_embed_media_error = any("embed_media" in err and ("no frames" in err.lower() or "failed" in err.lower() or "missing" in err.lower()) for err in runtime.stage_errors)
            if not has_embed_media_error:
                runtime.needs_review = False
    
    if "_bytes" in runtime.metadata:
        del runtime.metadata["_bytes"]
    if "media_images" in runtime.metadata:
        del runtime.metadata["media_images"]
    
    return runtime.to_output()
