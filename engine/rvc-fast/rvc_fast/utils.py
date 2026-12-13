"""Utility functions for audio I/O, timing, and memory management."""

import time
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional, Tuple
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass
class TimingStats:
    """Tracks timing for each stage of processing."""

    model_load: float = 0.0
    warmup: float = 0.0  # CoreML compilation time (first run only)
    f0_extract: float = 0.0
    inference: float = 0.0
    save: float = 0.0
    total: float = 0.0
    is_cold_run: bool = False  # True if this was first run (includes CoreML compilation)

    def print_summary(self, audio_duration: float = 0.0):
        """Print timing summary."""
        from rich.console import Console
        from rich.table import Table

        console = Console()

        console.print()
        console.print("[bold green]\u2713[/bold green] Model loaded: [cyan]{:.2f}s[/cyan]".format(self.model_load))
        console.print("[bold green]\u2713[/bold green] F0 extracted: [cyan]{:.2f}s[/cyan]".format(self.f0_extract))
        console.print("[bold green]\u2713[/bold green] Inference: [cyan]{:.2f}s[/cyan]".format(self.inference))
        console.print("[bold green]\u2713[/bold green] Saved: [cyan]{:.2f}s[/cyan]".format(self.save))
        console.print("[dim]\u2500" * 30 + "[/dim]")
        console.print("[bold]Total: [cyan]{:.2f}s[/cyan][/bold]".format(self.total))

        if audio_duration > 0:
            rtf = self.total / audio_duration
            console.print(f"[dim]Real-time factor: {rtf:.2f}x ({1/rtf:.1f}x faster than real-time)[/dim]")


@contextmanager
def timer(stats: TimingStats, stage: str):
    """Context manager for timing code blocks."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        setattr(stats, stage, elapsed)


class Timer:
    """Simple timer for measuring elapsed time."""

    def __init__(self):
        self.start_time = None
        self.elapsed = 0.0

    def start(self):
        self.start_time = time.perf_counter()
        return self

    def stop(self) -> float:
        if self.start_time is not None:
            self.elapsed = time.perf_counter() - self.start_time
            self.start_time = None
        return self.elapsed

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()


def load_audio(
    path: str | Path,
    sr: int = 16000,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Load audio file efficiently.

    Args:
        path: Path to audio file
        sr: Target sample rate (None to keep original)
        mono: Convert to mono

    Returns:
        Tuple of (audio array, sample rate)
    """
    audio, orig_sr = sf.read(Path(path), dtype='float32')

    # Convert to mono if needed
    if mono and len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    # Resample if needed
    if sr is not None and orig_sr != sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)
        return audio, sr

    return audio, orig_sr


def save_audio(
    path: str | Path,
    audio: np.ndarray,
    sr: int,
    format: str = "WAV",
    subtype: str = "PCM_16",
) -> None:
    """
    Save audio file.

    Args:
        path: Output path
        audio: Audio array
        sr: Sample rate
        format: Output format (WAV, FLAC, etc.)
        subtype: Audio subtype (PCM_16, FLOAT, etc.)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Normalize if needed
    if audio.max() > 1.0 or audio.min() < -1.0:
        audio = audio / max(abs(audio.max()), abs(audio.min()))

    sf.write(path, audio, sr, format=format, subtype=subtype)


def get_audio_duration(path: str | Path) -> float:
    """Get audio duration in seconds."""
    info = sf.info(path)
    return info.duration


def torchscript_onnx_export_kwargs() -> dict:
    """Extra torch.onnx.export kwargs that select the TorchScript exporter.

    torch >= 2.9 defaults to the dynamo exporter (which needs onnxscript and
    does not handle these models); the RVC/RMVPE exports are written for the
    TorchScript-based one.
    """
    import inspect

    import torch

    return {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}


def check_providers() -> dict:
    """Check available ONNX Runtime execution providers."""
    import onnxruntime as ort

    available = ort.get_available_providers()
    return {
        "providers": available,
        "has_coreml": "CoreMLExecutionProvider" in available,
        "has_cpu": "CPUExecutionProvider" in available,
        "recommended": "CoreMLExecutionProvider" if "CoreMLExecutionProvider" in available else "CPUExecutionProvider"
    }


def get_optimal_provider() -> list:
    """Get optimal execution provider list for Apple Silicon."""
    info = check_providers()

    providers = []
    if info["has_coreml"]:
        providers.append("CoreMLExecutionProvider")
    providers.append("CPUExecutionProvider")

    return providers


def print_provider_info():
    """Print ONNX Runtime provider information."""
    from rich.console import Console
    from rich.panel import Panel

    console = Console()
    info = check_providers()

    status = "[green]CoreML GPU acceleration available[/green]" if info["has_coreml"] else "[yellow]CPU only[/yellow]"

    console.print(Panel(
        f"Available providers: {', '.join(info['providers'])}\n"
        f"Status: {status}\n"
        f"Using: {info['recommended']}",
        title="ONNX Runtime Configuration",
        border_style="blue"
    ))
