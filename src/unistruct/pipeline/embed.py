"""Embedding generation stage."""

from unistruct.runtime import Runtime
from unistruct.config import Config
from unistruct.model_registry import ModelRegistry
from unistruct.utils.model_utils import normalize_model_id, ensure_model_id


def run_embed(runtime: Runtime, config: Config, model_registry: ModelRegistry, system_profile=None) -> bool:
    """Generate embeddings for chunks."""
    try:
        text_str = (runtime.text or "").strip()
        has_text = bool(text_str)
        
        if not runtime.chunks or len(runtime.chunks) == 0:
            if not has_text:
                return True
            runtime.chunks = [{"text": text_str, "start": 0, "end": len(text_str)}]
        
        text_model_id = None
        if system_profile:
            text_model_id, downgrades = system_profile.select_text_model(getattr(config, 'text_embed_model', None))
            if downgrades:
                runtime.metadata.setdefault("model_selection", {})["downgrades"] = downgrades
        
        text_model_id = ensure_model_id(text_model_id, "sentence-transformers/all-MiniLM-L6-v2")
        
        if not text_model_id:
            runtime.add_error("embed", "No text embedding model available")
            runtime.needs_review = True
            return True
        
        try:
            from sentence_transformers import SentenceTransformer
            device_str = config.get_effective_device()
            model = SentenceTransformer(text_model_id, device=device_str)
        except ImportError:
            runtime.add_error("embed", "sentence-transformers not installed")
            runtime.needs_review = True
            return True
        except Exception as e:
            runtime.add_error("embed", f"Failed to load model: {str(e)}")
            runtime.needs_review = True
            return True
        
        try:
            texts = [chunk["text"] for chunk in runtime.chunks]
            embeddings = model.encode(texts)
            
            if "embeddings" not in runtime.metadata:
                runtime.metadata["embeddings"] = []
            
            for i, chunk in enumerate(runtime.chunks):
                embedding_list = embeddings[i].tolist()
                chunk_embedding = [float(x) for x in embedding_list]
                chunk["embedding"] = chunk_embedding
                
                runtime.metadata["embeddings"].append({
                    "type": "text",
                    "model": text_model_id,
                    "dim": len(chunk_embedding),
                    "vector": chunk_embedding,
                    "text": chunk["text"][:100],
                })
            
            runtime.mark_stage("embed")
            return True
        
        except Exception as e:
            runtime.add_error("embed", f"Embedding error: {str(e)}")
            return False
    
    except Exception as e:
        runtime.add_error("embed", str(e))
        return False
