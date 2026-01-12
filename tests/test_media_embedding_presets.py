"""Test media embedding presets and CLI flags."""

import pytest
from unistruct.config import Config, Profile, EmbedMediaPreset


def test_embed_media_preset_light():
    """Test that light preset sets correct defaults."""
    config = Config(
        profile=Profile.QUALITY,
        embed_media_preset=EmbedMediaPreset.LIGHT,
    )
    
    assert config.embed_media is True
    assert config.image_embed_model == "sentence-transformers/clip-ViT-B-32"
    assert config.video_fps == 1.0
    assert config.video_max_frames == 16


def test_embed_media_preset_heavy():
    """Test that heavy preset sets correct defaults."""
    config = Config(
        profile=Profile.QUALITY,
        embed_media_preset=EmbedMediaPreset.HEAVY,
    )
    
    assert config.embed_media is True
    assert config.image_embed_model == "openai/clip-vit-large-patch14"
    assert config.video_fps == 2.0
    assert config.video_max_frames == 32


def test_embed_media_no_preset_uses_explicit_values():
    """Test that without preset, explicit values are used."""
    config = Config(
        profile=Profile.QUALITY,
        embed_media=True,
        image_embed_model="custom-model",
        video_fps=0.5,
        video_max_frames=8,
    )
    
    assert config.embed_media is True
    assert config.image_embed_model == "custom-model"
    assert config.video_fps == 0.5
    assert config.video_max_frames == 8


def test_video_embed_model_defaults_to_image_model():
    """Test that video_embed_model defaults to image_embed_model."""
    config = Config(
        profile=Profile.QUALITY,
        image_embed_model="test-model",
    )
    
    assert config.video_embed_model == "test-model"


def test_video_embed_model_can_be_overridden():
    """Test that video_embed_model can be set explicitly."""
    config = Config(
        profile=Profile.QUALITY,
        image_embed_model="image-model",
        video_embed_model="video-model",
    )
    
    assert config.image_embed_model == "image-model"
    assert config.video_embed_model == "video-model"

