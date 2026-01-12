"""CLI interface using typer."""

import json
import sys
from pathlib import Path
import typer
from unistruct.config import Config, Profile, Device, OCREngine, EmbedMediaPreset
from unistruct.pipeline.pipeline import run_pipeline
from unistruct.utils.json_safe import to_jsonable


def _next_response_path(out_dir: Path) -> Path:
    """Find the next sequential response file path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    
    max_num = 0
    for file_path in out_dir.glob("*.json"):
        basename = file_path.stem
        if basename.isdigit():
            try:
                num = int(basename)
                max_num = max(max_num, num)
            except ValueError:
                continue
    
    for item in out_dir.iterdir():
        if item.is_dir() and item.name.isdigit():
            try:
                num = int(item.name)
                max_num = max(max_num, num)
            except ValueError:
                continue
    
    next_num = max_num + 1
    return out_dir / f"{next_num:04d}.json"

app = typer.Typer(help="Unistruct: Process files (PDF/image/text/audio/video) with optional heavy capabilities")


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context):
    """Main callback - ensures subcommands work properly."""
    if ctx.invoked_subcommand is None:
        typer.echo("Use 'unistruct process <file>' to process a file.")
        typer.echo("Run 'unistruct --help' for more information.")
        raise typer.Exit()


def _process_file(
    file: str,
    profile: Profile,
    device: Device,
    no_download: bool,
    yes: bool,
    disable_lang: bool,
    disable_intent: bool,
    disable_ner: bool,
    no_embed: bool,
    ocr_engine: OCREngine,
    check_model_sources: bool,
    ner_raw: bool,
    embed_media: bool,
    image_embed_model: str,
    video_embed_model: str,
    text_embed_model: str,
    video_fps: float,
    video_max_frames: int,
    heavy: bool,
    output: str,
):
    """Implementation of file processing."""
    file_path = Path(file)
    if not file_path.exists():
        typer.echo(f"Error: File not found: {file}", err=True)
        sys.exit(1)
    
    config = Config(
        profile=profile,
        device=device,
        no_download=no_download,
        yes=yes,
        disable_lang=disable_lang,
        disable_intent=disable_intent,
        disable_ner=disable_ner,
        no_embed=no_embed,
        ocr_engine=ocr_engine,
        check_model_sources=check_model_sources,
        ner_raw=ner_raw,
        embed_media=embed_media,
        image_embed_model=image_embed_model,
        video_embed_model=video_embed_model,
        text_embed_model=text_embed_model,
        video_fps=video_fps,
        video_max_frames=video_max_frames,
        asr_enabled=True,
        asr_heavy=heavy,
        asr_model=None,
    )
    
    try:
        result = run_pipeline(str(file_path), config)
        result = to_jsonable(result)
        
        response_dir = Path("response")
        response_path = _next_response_path(response_dir)
        output_json = json.dumps(result, indent=2)
        with open(response_path, "w") as f:
            f.write(output_json)
        
        if output:
            with open(output, "w") as f:
                f.write(output_json)
            typer.echo(f"Output written to: {output}")
            typer.echo(f"Saved response to: {response_path}")
        else:
            typer.echo(f"Saved response to: {response_path}")
        
        if result.get("needs_review"):
            sys.exit(1)
    
    except KeyboardInterrupt:
        typer.echo("\nInterrupted by user", err=True)
        sys.exit(130)
    except Exception as e:
        typer.echo(f"Error: {str(e)}", err=True)
        sys.exit(1)


@app.command()
def process(
    file: str = typer.Argument(..., help="File to process"),
    profile: Profile = typer.Option(Profile.TINY, "--profile", help="Processing profile: tiny|fast|quality"),
    device: Device = typer.Option(Device.AUTO, "--device", help="Device: auto|cpu|mps|cuda"),
    no_download: bool = typer.Option(False, "--no-download", help="Never install/download, never prompt"),
    yes: bool = typer.Option(False, "--yes", help="Auto-approve installs/downloads without prompt"),
    disable_lang: bool = typer.Option(False, "--disable-lang", help="Disable language detection"),
    disable_intent: bool = typer.Option(False, "--disable-intent", help="Disable intent detection"),
    disable_ner: bool = typer.Option(False, "--disable-ner", help="Disable NER"),
    no_embed: bool = typer.Option(False, "--no-embed", help="Disable embeddings"),
    ocr_engine: OCREngine = typer.Option(OCREngine.AUTO, "--ocr-engine", help="OCR engine: auto|tesseract|paddle"),
    check_model_sources: bool = typer.Option(False, "--check-model-sources", help="Check model sources (default OFF)"),
    ner_raw: bool = typer.Option(False, "--ner-raw", help="Store raw NER tokens in metadata (for debugging)"),
    embed_media: bool = typer.Option(True, "--embed-media/--no-embed-media", help="Enable media embeddings for images/videos"),
    image_embed_model: str = typer.Option(None, "--image-embed-model", help="HuggingFace model for image embeddings (auto-selected if not specified)"),
    video_embed_model: str = typer.Option(None, "--video-embed-model", help="HuggingFace model for video embeddings (defaults to image model)"),
    text_embed_model: str = typer.Option(None, "--text-embed-model", help="HuggingFace model for text embeddings (auto-selected if not specified)"),
    video_fps: float = typer.Option(None, "--video-fps", help="Video frame sampling rate (fps, auto-selected if not specified)"),
    video_max_frames: int = typer.Option(None, "--video-max-frames", help="Maximum frames to sample from video (auto-selected if not specified)"),
    heavy: bool = typer.Option(False, "--heavy", help="Use heavy ASR models (requires unistruct[asr-heavy])"),
    output: str = typer.Option(None, "--output", "-o", help="Output JSON file (default: stdout)"),
):
    """Process a file through the pipeline."""
    _process_file(file, profile, device, no_download, yes, disable_lang, disable_intent, disable_ner, no_embed, ocr_engine, check_model_sources, ner_raw, embed_media, image_embed_model, video_embed_model, text_embed_model, video_fps, video_max_frames, heavy, output)


if __name__ == "__main__":
    app()
