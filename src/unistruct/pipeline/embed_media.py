"""Media embedding stage for images and videos using transformers CLIP."""

import os
from pathlib import Path
from typing import Dict, List, Optional
from unistruct.runtime import Runtime
from unistruct.config import Config
from unistruct.model_registry import ModelRegistry
from unistruct.utils.model_utils import normalize_model_id, ensure_model_id


def run_embed_media(runtime: Runtime, config: Config, model_registry: ModelRegistry, system_profile) -> bool:
    """Generate embeddings for image/video media files."""
    try:
        if not config.embed_media:
            return True
        
        has_media = runtime.metadata.get("has_media", False)
        file_type = runtime.metadata.get("file_type", "")
        media_images = runtime.metadata.get("media_images", [])
        
        should_run = False
        if file_type in ("image", "video"):
            should_run = True
        elif has_media and media_images:
            should_run = True
        
        if not should_run:
            return True
        
        try:
            import torch
            from transformers import CLIPProcessor, CLIPModel
            import cv2
        except ImportError as e:
            missing = str(e).split()[-1] if "No module named" in str(e) else "transformers/torch/opencv-python"
            error_msg = f"embed_media: missing dependency: {missing} (install unistruct[media])"
            runtime.stage_errors.append(error_msg)
            runtime.mark_stage("embed_media")
            runtime.needs_review = True
            return True
        
        media_model_id = getattr(config, 'image_embed_model', None)
        if not normalize_model_id(media_model_id) and system_profile:
            media_model_id, downgrades = system_profile.select_media_model()
            if downgrades:
                runtime.metadata.setdefault("model_selection", {})["downgrades"] = downgrades
        
        media_model_id = ensure_model_id(media_model_id, "openai/clip-vit-base-patch32")
        
        if not media_model_id:
            runtime.add_error("embed_media", "No media embedding model available")
            runtime.needs_review = True
            return True
        
        try:
            model, processor = _load_clip_model_safetensors(media_model_id, config.get_effective_device())
        except Exception as e:
            error_msg = f"embed_media: Failed to load model: {str(e)}"
            runtime.stage_errors.append(error_msg)
            runtime.mark_stage("embed_media")
            runtime.needs_review = True
            return True
        
        embeddings_list = []
        
        if media_images:
            for img in media_images:
                try:
                    embedding = _embed_single_image(img, model, processor, config.get_effective_device())
                    if embedding:
                        embeddings_list.append({
                            "type": "image",
                            "model": media_model_id,
                            "dim": len(embedding),
                            "vector": embedding,
                        })
                except Exception as e:
                    pass
        
        elif file_type == "image":
            try:
                from PIL import Image
                import io
                image_bytes = runtime.metadata.get("_bytes")
                if image_bytes:
                    img = Image.open(io.BytesIO(image_bytes))
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    embedding = _embed_single_image(img, model, processor, config.get_effective_device())
                    if embedding:
                        embeddings_list.append({
                            "type": "image",
                            "model": media_model_id,
                            "dim": len(embedding),
                            "vector": embedding,
                        })
            except Exception as e:
                runtime.add_error("embed_media", f"Image embedding error: {str(e)}")
        
        elif file_type == "video":
            video_embedding = _embed_video(runtime, config, model, processor, system_profile, media_model_id)
            if video_embedding:
                embeddings_list.append(video_embedding)
        
        runtime.mark_stage("embed_media")
        
        if embeddings_list:
            if "embeddings" not in runtime.metadata:
                runtime.metadata["embeddings"] = []
            runtime.metadata["embeddings"].extend(embeddings_list)
            if file_type in ("image", "video") and not (runtime.text and runtime.text.strip()):
                if "ocr: no text found" in runtime.stage_errors:
                    runtime.needs_review = False
            return True
        else:
            if not any("embed_media" in err for err in runtime.stage_errors):
                if file_type == "video":
                    if not any("no frames extracted" in err or "Failed to load model" in err or "opencv" in err.lower() or "embeddings failed" in err.lower() for err in runtime.stage_errors):
                        runtime.stage_errors.append("embed_media: No embeddings generated")
                else:
                    runtime.stage_errors.append("embed_media: No embeddings generated")
            if file_type == "video":
                runtime.needs_review = True
            elif file_type not in ("image", "video"):
                runtime.needs_review = True
            elif runtime.text and runtime.text.strip():
                runtime.needs_review = True
            return True
    
    except Exception as e:
        runtime.add_error("embed_media", str(e))
        runtime.needs_review = True
        return True


def _load_clip_model_safetensors(model_id: str, device: str) -> tuple:
    """Load CLIP model from cache (prefetched), flexible format (safetensors or .bin)."""
    from transformers import CLIPProcessor, CLIPModel
    import torch
    from huggingface_hub import snapshot_download
    
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    
    local_dir = snapshot_download(
        repo_id=model_id,
        cache_dir=cache_dir,
        local_files_only=True,
    )
    
    local_path = Path(local_dir)
    if not local_path.exists():
        local_dir = snapshot_download(
            repo_id=model_id,
            cache_dir=cache_dir,
            local_files_only=False,
        )
    
    device_map = device if device != "cpu" else "cpu"
    
    has_safetensors = (
        (Path(local_dir) / "model.safetensors").exists() or
        (Path(local_dir) / "model.safetensors.index.json").exists() or
        any(Path(local_dir).glob("model-*.safetensors"))
    )
    
    model = CLIPModel.from_pretrained(
        local_dir,
        use_safetensors=has_safetensors,
        torch_dtype=torch.float32 if device == "cpu" else torch.float16,
    ).to(device_map)
    model.eval()
    
    processor = CLIPProcessor.from_pretrained(local_dir)
    
    return model, processor


def _embed_single_image(img, model, processor, device: str) -> List[float]:
    """Embed a single PIL image."""
    import torch
    
    inputs = processor(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        image_features = model.get_image_features(**inputs)
        embedding = image_features[0].cpu().numpy().tolist()
    
    return [float(x) for x in embedding]


def _embed_video(runtime: Runtime, config: Config, model, processor, system_profile, media_model_id: str) -> Optional[Dict]:
    """Generate embedding for a video by sampling frames and pooling."""
    try:
        import cv2
        import numpy as np
        import torch
        from PIL import Image
        import tempfile
        
        video_bytes = runtime.metadata.get("_bytes")
        if not video_bytes:
            runtime.stage_errors.append("embed_media: no video data available")
            return None
        
        fps, max_frames = system_profile.select_video_params(
            getattr(config, 'video_fps', None),
            getattr(config, 'video_max_frames', None)
        )
        
        device = config.get_effective_device()
        
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_file:
            tmp_file.write(video_bytes)
            tmp_path = tmp_file.name
        
        try:
            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                runtime.stage_errors.append("embed_media: failed to open video file")
                cap.release()
                return None
            
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if video_fps <= 0 or total_frames <= 0:
                if total_frames > 0:
                    frame_interval = max(1, total_frames // max_frames)
                else:
                    frame_interval = 1
                frames_to_sample = min(max_frames, total_frames) if total_frames > 0 else max_frames
            else:
                frame_interval = max(1, int(video_fps / fps)) if video_fps > 0 else 1
                frames_to_sample = min(max_frames, total_frames // frame_interval) if total_frames > 0 else max_frames
            
            frame_embeddings = []
            frame_count = 0
            sampled_count = 0
            
            batch_size = system_profile.get_batch_size()
            frame_batch = []
            
            while sampled_count < frames_to_sample:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % frame_interval == 0:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(frame_rgb)
                    frame_batch.append(pil_image)
                    
                    if len(frame_batch) >= batch_size:
                        inputs = processor(images=frame_batch, return_tensors="pt").to(device)
                        with torch.no_grad():
                            image_features = model.get_image_features(**inputs)
                            frame_embeddings.extend(image_features.cpu().numpy().tolist())
                        frame_batch = []
                    
                    sampled_count += 1
                
                frame_count += 1
                
                if frame_count > total_frames * 2:
                    break
            
            if frame_batch:
                inputs = processor(images=frame_batch, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                with torch.no_grad():
                    image_features = model.get_image_features(**inputs)
                    frame_emb_list = image_features.cpu().numpy().tolist()
                    frame_embeddings.extend(frame_emb_list)
            
            cap.release()
            
            if not frame_embeddings:
                runtime.stage_errors.append("embed_media: no frames extracted from video")
                return None
            
            frame_embeddings_array = np.array(frame_embeddings)
            pooled_embedding = np.mean(frame_embeddings_array, axis=0).tolist()
            dim = len(pooled_embedding)
            
            return {
                "type": "video",
                "model": media_model_id,
                "dim": dim,
                "vector": [float(x) for x in pooled_embedding],
                "video": {
                    "fps": float(fps),
                    "max_frames": int(max_frames),
                    "frames_used": int(len(frame_embeddings)),
                    "pooling": "mean",
                },
            }
        
        finally:
            try:
                os.unlink(tmp_path)
            except:
                pass
    
    except ImportError as e:
        missing = str(e).split()[-1] if "No module named" in str(e) else "opencv-python"
        runtime.stage_errors.append(f"embed_media: opencv not available (install unistruct[media])")
        return None
    except Exception as e:
        runtime.stage_errors.append(f"embed_media: embeddings failed: {str(e)}")
        return None
