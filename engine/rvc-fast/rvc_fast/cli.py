"""CLI for rvc-fast - Fast RVC voice conversion for Apple Silicon."""

import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

app = typer.Typer(
    name="rvc-fast",
    help="Fast RVC voice conversion for Apple Silicon with CoreML acceleration.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def convert(
    input_file: str = typer.Argument(..., help="Input audio file (WAV, MP3, FLAC, etc.)"),
    output: Optional[str] = typer.Option(
        None, "-o", "--output", help="Output audio file (default: input_converted.wav)"
    ),
    model: str = typer.Option(
        ..., "-m", "--model", help="Path to RVC model (.onnx or .pth)"
    ),
    pitch: int = typer.Option(
        0, "-p", "--pitch", help="Pitch shift in semitones (positive = up, negative = down)"
    ),
    f0_model: Optional[str] = typer.Option(
        None, "--f0-model", help="Path to RMVPE model for pitch extraction"
    ),
    hubert_model: Optional[str] = typer.Option(
        None, "--hubert", help="Path to HuBERT/ContentVec model for feature extraction"
    ),
    index: Optional[str] = typer.Option(
        None, "-i", "--index", help="Path to .index file for quality improvement"
    ),
    index_rate: float = typer.Option(
        0.5, "--index-rate", help="Index retrieval rate (0-1, higher = more index influence)"
    ),
    protect: float = typer.Option(
        0.5, "--protect", help="Consonant protection (0-1, higher = more protection)"
    ),
    benchmark: bool = typer.Option(
        False, "--benchmark", "-b", help="Print detailed timing breakdown"
    ),
    device: str = typer.Option(
        "cpu", "-d", "--device", help="Device for PyTorch operations (cpu, mps, cuda)"
    ),
):
    """
    Convert voice in audio file using RVC model.

    Example:
        rvc-fast convert input.wav -o output.wav -m model.onnx -p 0

    With benchmark:
        rvc-fast convert input.wav -m model.onnx --benchmark
    """
    input_path = Path(input_file)

    # Validate input
    if not input_path.exists():
        console.print(f"[red]Error: Input file not found: {input_file}[/red]")
        raise typer.Exit(1)

    # Set default output
    if output is None:
        output = str(input_path.with_stem(f"{input_path.stem}_converted"))

    # Check model path
    model_path = Path(model)
    if not model_path.exists():
        # Try with .onnx extension
        model_path_onnx = model_path.with_suffix(".onnx")
        if model_path_onnx.exists():
            model_path = model_path_onnx
        else:
            console.print(f"[red]Error: Model not found: {model}[/red]")
            raise typer.Exit(1)

    console.print(Panel(
        f"[bold]RVC-Fast Voice Conversion[/bold]\n\n"
        f"Input: [cyan]{input_file}[/cyan]\n"
        f"Output: [cyan]{output}[/cyan]\n"
        f"Model: [cyan]{model_path}[/cyan]\n"
        f"Pitch shift: [cyan]{pitch:+d} semitones[/cyan]",
        border_style="blue"
    ))

    # Run conversion
    try:
        from .inference import RVCInference
        from .utils import print_provider_info

        if benchmark:
            print_provider_info()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            # Load models
            task = progress.add_task("Loading models...", total=None)

            engine = RVCInference(device=device)

            # Load RVC model
            engine.load_model(str(model_path))
            progress.update(task, description="Model loaded")

            # Load F0 model if provided
            if f0_model:
                engine.load_f0_model(f0_model)
                progress.update(task, description="F0 model loaded")

            # Load HuBERT if provided
            if hubert_model:
                engine.load_hubert_model(hubert_model)
                progress.update(task, description="HuBERT loaded")

            # Load index if provided
            if index:
                engine.load_index(index)
                progress.update(task, description="Index loaded")

            # Warm up models (triggers CoreML compilation)
            progress.update(task, description="Warming up models (first run may take 30-60s)...")
            engine.warmup()
            progress.update(task, description="Ready")

        # Run conversion
        stats = engine.convert(
            input_path=str(input_path),
            output_path=output,
            pitch_shift=pitch,
            index_rate=index_rate,
            protect=protect,
            benchmark=benchmark,
        )

        if not benchmark:
            console.print(f"\n[bold green]\u2713[/bold green] Converted successfully: [cyan]{output}[/cyan]")
            console.print(f"[dim]Total time: {stats.total:.2f}s[/dim]")

    except Exception as e:
        console.print(f"[red]Error during conversion: {e}[/red]")
        if "--debug" in sys.argv:
            raise
        raise typer.Exit(1)


@app.command("convert-model")
def convert_model_cmd(
    model_path: str = typer.Argument(..., help="Path to PyTorch model (.pth)"),
    output: Optional[str] = typer.Option(
        None, "-o", "--output", help="Output ONNX path (default: same name with .onnx)"
    ),
    model_type: str = typer.Option(
        "auto", "-t", "--type", help="Model type: auto, rvc, rmvpe, hubert"
    ),
    simplify: bool = typer.Option(
        False, "--simplify/--no-simplify", help="Run onnx-simplifier after conversion (needs onnxsim)"
    ),
):
    """
    Convert PyTorch model to ONNX format.

    Example:
        rvc-fast convert-model model.pth
        rvc-fast convert-model rmvpe.pt -t rmvpe
    """
    from .convert import ModelConverter, auto_convert_model

    model_path_obj = Path(model_path)
    if not model_path_obj.exists():
        console.print(f"[red]Error: Model not found: {model_path}[/red]")
        raise typer.Exit(1)

    console.print(f"Converting [cyan]{model_path}[/cyan] to ONNX...")

    try:
        if model_type == "auto":
            onnx_path = auto_convert_model(model_path, output, simplify)
        else:
            converter = ModelConverter()
            if model_type == "rvc":
                onnx_path = converter.convert_rvc_model(model_path, output, simplify)
            elif model_type == "rmvpe":
                onnx_path = converter.convert_rmvpe(model_path, output)
            elif model_type == "hubert":
                onnx_path = converter.convert_hubert(model_path, output)
            else:
                console.print(f"[red]Unknown model type: {model_type}[/red]")
                raise typer.Exit(1)

        console.print(f"[bold green]\u2713[/bold green] Converted: [cyan]{onnx_path}[/cyan]")

    except Exception as e:
        console.print(f"[red]Error during conversion: {e}[/red]")
        raise typer.Exit(1)


@app.command("verify")
def verify_model(
    model_path: str = typer.Argument(..., help="Path to ONNX model"),
):
    """
    Verify ONNX model is valid and print info.

    Example:
        rvc-fast verify model.onnx
    """
    from .convert import ModelConverter

    model_path_obj = Path(model_path)
    if not model_path_obj.exists():
        console.print(f"[red]Error: Model not found: {model_path}[/red]")
        raise typer.Exit(1)

    try:
        converter = ModelConverter()
        converter.verify_onnx(model_path)
        console.print(f"\n[bold green]\u2713[/bold green] Model is valid")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command("info")
def show_info():
    """
    Show system information and available providers.
    """
    from .utils import check_providers

    info = check_providers()

    console.print(Panel(
        "[bold]RVC-Fast System Information[/bold]\n\n"
        f"ONNX Runtime Providers: [cyan]{', '.join(info['providers'])}[/cyan]\n"
        f"CoreML Available: {'[green]Yes[/green]' if info['has_coreml'] else '[yellow]No[/yellow]'}\n"
        f"Recommended Provider: [cyan]{info['recommended']}[/cyan]",
        border_style="blue"
    ))

    # Check for optional dependencies
    console.print("\n[bold]Optional Dependencies:[/bold]")

    deps = [
        ("torch", "PyTorch (for model conversion)"),
        ("onnx", "ONNX (for model verification)"),
        ("onnxsim", "ONNX Simplifier (for optimized models)"),
        ("faiss", "FAISS (for index retrieval)"),
    ]

    for module, desc in deps:
        try:
            __import__(module)
            console.print(f"  [green]\u2713[/green] {desc}")
        except ImportError:
            console.print(f"  [yellow]\u2717[/yellow] {desc} [dim](not installed)[/dim]")


@app.command("benchmark")
def benchmark(
    input_file: str = typer.Argument(..., help="Input audio file"),
    model: str = typer.Option(..., "-m", "--model", help="Path to RVC model"),
    f0_model: Optional[str] = typer.Option(None, "--f0-model", help="Path to RMVPE model"),
    hubert_model: Optional[str] = typer.Option(None, "--hubert", help="Path to HuBERT model"),
    runs: int = typer.Option(3, "-n", "--runs", help="Number of benchmark runs"),
    include_cold: bool = typer.Option(False, "--include-cold", help="Include cold run (CoreML compilation) in results"),
):
    """
    Benchmark voice conversion speed.

    Reports both cold (first run with CoreML compilation) and warm timings.

    Example:
        rvc-fast benchmark input.wav -m model.onnx -n 5
    """
    import time
    import numpy as np

    from .inference import RVCInference
    import tempfile

    from .utils import get_audio_duration, print_provider_info

    input_path = Path(input_file)
    if not input_path.exists():
        console.print(f"[red]Error: Input file not found: {input_file}[/red]")
        raise typer.Exit(1)

    print_provider_info()

    audio_duration = get_audio_duration(str(input_path))
    console.print(f"\nAudio duration: [cyan]{audio_duration:.2f}s[/cyan]")
    console.print(f"Benchmark runs: [cyan]{runs}[/cyan]\n")

    # Load engine
    console.print("Loading models...")
    load_start = time.perf_counter()
    engine = RVCInference()
    engine.load_model(model)
    if f0_model:
        engine.load_f0_model(f0_model)
    if hubert_model:
        engine.load_hubert_model(hubert_model)
    load_time = time.perf_counter() - load_start
    console.print(f"  Models loaded: [cyan]{load_time:.2f}s[/cyan]")

    # Cold run (includes CoreML compilation)
    console.print("\n[yellow]Cold run (CoreML compilation - may take 30-60s)...[/yellow]")
    tmp = tempfile.NamedTemporaryFile(prefix="rvc_fast_benchmark_", suffix=".wav", delete=False)
    tmp.close()
    output_path = tmp.name
    cold_start = time.perf_counter()
    engine.convert(str(input_path), output_path)
    cold_time = time.perf_counter() - cold_start
    console.print(f"  Cold run: [yellow]{cold_time:.2f}s[/yellow] (includes CoreML compilation)")

    # Warm benchmark runs
    times = []
    console.print(f"\n[green]Running {runs} warm benchmark iterations...[/green]")

    for i in range(runs):
        start = time.perf_counter()
        engine.convert(str(input_path), output_path)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        console.print(f"  Run {i+1}: [cyan]{elapsed:.3f}s[/cyan]")

    # Statistics (warm runs only)
    times = np.array(times)
    mean_time = np.mean(times)
    std_time = np.std(times)
    min_time = np.min(times)
    max_time = np.max(times)

    # Real-time factors
    warm_rtf = mean_time / audio_duration
    cold_rtf = cold_time / audio_duration

    console.print(Panel(
        f"[bold]Benchmark Results[/bold]\n\n"
        f"[bold yellow]Cold Run (first run):[/bold yellow]\n"
        f"  Time: [yellow]{cold_time:.2f}s[/yellow]\n"
        f"  Real-time factor: [yellow]{cold_rtf:.2f}x[/yellow]\n"
        f"\n"
        f"[bold green]Warm Runs (subsequent):[/bold green]\n"
        f"  Mean: [cyan]{mean_time:.3f}s[/cyan] \u00b1 {std_time:.3f}s\n"
        f"  Min: [cyan]{min_time:.3f}s[/cyan] / Max: [cyan]{max_time:.3f}s[/cyan]\n"
        f"  Real-time factor: [green]{warm_rtf:.2f}x[/green] ({1/warm_rtf:.1f}x faster than real-time)\n"
        f"\n"
        f"[dim]Note: Cold run includes one-time CoreML compilation.[/dim]\n"
        f"[dim]Warm runs reflect actual conversion speed.[/dim]",
        border_style="green"
    ))

    # Clean up
    try:
        Path(output_path).unlink()
    except Exception:
        pass


# Pre-trained support models. sha256 values are the Hugging Face LFS hashes,
# so a corrupted or tampered download is rejected. Licenses: see
# THIRD_PARTY_NOTICES.md in the VOKL repository.
DOWNLOADS = {
    "rmvpe": {
        "url": "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.onnx",
        "filename": "rmvpe.onnx",
        "sha256": "5370e71ac80af8b4b7c793d27efd51fd8bf962de3a7ede0766dac0befa3660fd",
        "size": "~345 MB",
    },
    "contentvec": {
        "url": "https://huggingface.co/NaruseMioShirakana/MoeSS-SUBModel/resolve/main/vec-768-layer-12.onnx",
        "filename": "vec-768-layer-12.onnx",
        "sha256": "b3886e7dff1495cda514f94f4680a7b1261e05d6929f5c764cdb17934b413c2a",
        "size": "~360 MB",
    },
    "hubert": {
        "url": "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
        "filename": "hubert_base.pt",
        "sha256": "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96",
        "size": "~180 MB",
    },
}

# What `download all` fetches: everything ONNX inference needs.
REQUIRED_DOWNLOADS = ("rmvpe", "contentvec")


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path, expected_sha256: Optional[str]) -> None:
    """Download to a .part file, verify, then move into place (never leaves a
    half-written model behind)."""
    import shutil
    import urllib.request

    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "rvc-fast"})
    with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        last_pct = -1
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            out.write(block)
            done += len(block)
            if total:
                pct = done * 100 // total
                if pct != last_pct:
                    print(f"\r  {pct:3d}%  {done >> 20} / {total >> 20} MB", end="", flush=True)
                    last_pct = pct
    print()
    if expected_sha256:
        actual = _sha256(part)
        if actual != expected_sha256:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"checksum mismatch for {dest.name}: got {actual}")
    shutil.move(str(part), dest)


@app.command("download")
def download_models(
    model_type: str = typer.Argument(
        "all",
        help="What to download: all (rmvpe + contentvec), rmvpe, contentvec, or hubert",
    ),
    output_dir: str = typer.Option(
        "~/.rvc-fast/models",
        "-o", "--output",
        help="Output directory for models",
    ),
):
    """
    Download the pre-trained pitch (RMVPE) and content (ContentVec) models.

    Already-present files that pass the checksum are skipped, so this is safe
    to re-run.

    Example:
        rvc-fast download all
        rvc-fast download all -o ./models
    """
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"Downloading models to: [cyan]{output_dir}[/cyan]\n")

    to_download = REQUIRED_DOWNLOADS if model_type == "all" else (model_type,)
    failed = []

    for name in to_download:
        if name not in DOWNLOADS:
            console.print(f"[red]Unknown model: {name}. Choose from: all, {', '.join(DOWNLOADS)}[/red]")
            raise typer.Exit(2)

        info = DOWNLOADS[name]
        output_path = output_dir / info["filename"]

        if output_path.exists():
            if info["sha256"] is None or _sha256(output_path) == info["sha256"]:
                console.print(f"[dim]{name}: already present, skipping[/dim]")
                continue
            console.print(f"[yellow]{name}: existing file failed checksum, downloading again[/yellow]")

        console.print(f"Downloading {name} ({info['size']}) from {info['url']}")
        try:
            _download(info["url"], output_path, info["sha256"])
            console.print(f"[green]\u2713[/green] {output_path}")
        except Exception as e:  # network errors, checksum mismatch
            console.print(f"[red]Failed to download {name}: {e}[/red]")
            failed.append(name)

    if failed:
        console.print(f"\n[red]Some downloads failed: {', '.join(failed)}. Re-run to retry.[/red]")
        raise typer.Exit(1)
    console.print(f"\n[green]\u2713[/green] Models ready in: [cyan]{output_dir}[/cyan]")


def main():
    """Entry point."""
    app()


if __name__ == "__main__":
    main()
