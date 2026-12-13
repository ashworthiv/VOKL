# Parts of this file are adapted from third-party code (see LICENSES/):
#   - The cents mapping, the PyTorch RMVPE loading/inference path (_load_pytorch,
#     _extract_pytorch) and the salience decoding (_decode_f0) follow Applio's
#     rvc/lib/predictors/RMVPE.py at commit 11d13950 (Copyright (c) 2025 AI Hispano, MIT), itself derived
#     from RVC-Project's infer/lib/rmvpe.py (Copyright (c) 2023 liujing04, 源文雨, Ftps, MIT).
#   - The cents constant originates in CREPE (https://github.com/marl/crepe, MIT).
# The ONNX path, NumPy mel front-end and chunking are original to rvc-fast.
"""F0 (pitch) extraction using RMVPE with ONNX acceleration."""

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

# RMVPE constants
N_MELS = 128
N_CLASS = 360
SAMPLE_RATE = 16000
HOP_LENGTH = 160
WIN_LENGTH = 1024


class F0Extractor:
    """
    Fast F0 extraction using RMVPE with ONNX Runtime.

    Supports both ONNX (preferred for speed) and PyTorch models.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cpu",
        use_onnx: bool = True,
    ):
        """
        Initialize F0 extractor.

        Args:
            model_path: Path to RMVPE model (.onnx or .pt)
            device: Device for PyTorch fallback ("cpu", "mps", "cuda")
            use_onnx: Prefer ONNX runtime if available
        """
        self.device = device
        self.use_onnx = use_onnx
        self.model = None
        self.session = None
        self.mel_extractor = None
        self._is_onnx = False

        # Cents mapping for pitch decoding
        cents_mapping = 20 * np.arange(N_CLASS) + 1997.3794084376191
        self.cents_mapping = np.pad(cents_mapping, (4, 4))

        if model_path:
            self.load_model(model_path)

    def load_model(self, model_path: str) -> None:
        """Load RMVPE model (ONNX or PyTorch)."""
        model_path = Path(model_path)

        if model_path.suffix == ".onnx" or (self.use_onnx and model_path.with_suffix(".onnx").exists()):
            self._load_onnx(model_path if model_path.suffix == ".onnx" else model_path.with_suffix(".onnx"))
        elif model_path.suffix == ".pt" or model_path.exists():
            self._load_pytorch(model_path)
        else:
            raise FileNotFoundError(f"Model not found: {model_path}")

    def _load_onnx(self, model_path: Path) -> None:
        """Load ONNX model with CoreML acceleration."""
        import onnxruntime as ort
        from .utils import get_optimal_provider

        # Use CoreML for GPU acceleration
        providers = get_optimal_provider()

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = os.cpu_count()

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=providers
        )

        self._is_onnx = True
        self._init_mel_numpy()

    def _load_pytorch(self, model_path: Path) -> None:
        """Load PyTorch model with MPS acceleration for Apple Silicon."""
        import torch

        # Import RMVPE model architecture
        from .rmvpe_model import E2E, MelSpectrogram

        # Determine device
        if self.device == "mps" and torch.backends.mps.is_available():
            device = torch.device("mps")
        elif self.device == "cuda" and torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        self.torch_device = device

        # Load model
        model = E2E(4, 1, (2, 2))
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt)
        model.eval()
        model = model.to(device)
        self.model = model

        # Initialize mel extractor
        self.mel_extractor = MelSpectrogram(
            N_MELS, SAMPLE_RATE, WIN_LENGTH, HOP_LENGTH, None, 30, 8000
        ).to(device)

        self._is_onnx = False

    def _init_mel_numpy(self) -> None:
        """Initialize mel spectrogram computation for ONNX mode."""
        from scipy.signal import get_window
        from librosa.filters import mel

        # Mel filterbank
        self.mel_basis = mel(
            sr=SAMPLE_RATE,
            n_fft=WIN_LENGTH,
            n_mels=N_MELS,
            fmin=30,
            fmax=8000,
            htk=True,
        ).astype(np.float32)

        # Hann window
        self.window = get_window("hann", WIN_LENGTH, fftbins=True).astype(np.float32)

    def _compute_mel_numpy(self, audio: np.ndarray) -> np.ndarray:
        """Compute mel spectrogram using NumPy (for ONNX mode)."""
        # Pad audio for centering
        pad_length = WIN_LENGTH // 2
        audio_padded = np.pad(audio, (pad_length, pad_length), mode='reflect')

        # STFT
        n_frames = 1 + (len(audio_padded) - WIN_LENGTH) // HOP_LENGTH
        frames = np.zeros((n_frames, WIN_LENGTH), dtype=np.float32)

        for i in range(n_frames):
            start = i * HOP_LENGTH
            frames[i] = audio_padded[start:start + WIN_LENGTH] * self.window

        # FFT
        spectrum = np.fft.rfft(frames, n=WIN_LENGTH)
        magnitude = np.abs(spectrum)

        # Mel filterbank
        mel_spec = np.dot(self.mel_basis, magnitude.T)

        # Log scale
        log_mel = np.log(np.maximum(mel_spec, 1e-5))

        return log_mel.T  # [frames, mels]

    def extract(
        self,
        audio: np.ndarray,
        sr: int = SAMPLE_RATE,
        threshold: float = 0.03,
    ) -> np.ndarray:
        """
        Extract F0 from audio.

        Args:
            audio: Audio signal (mono, float32)
            sr: Sample rate (will resample if not 16kHz)
            threshold: Voicing threshold

        Returns:
            F0 array in Hz (0 for unvoiced frames)
        """
        # Resample if needed
        if sr != SAMPLE_RATE:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)

        # Ensure float32
        audio = audio.astype(np.float32)

        if self._is_onnx:
            return self._extract_onnx(audio, threshold)
        else:
            return self._extract_pytorch(audio, threshold)

    def _extract_onnx(self, audio: np.ndarray, threshold: float) -> np.ndarray:
        """Extract F0 using ONNX model."""
        # Compute mel spectrogram
        mel = self._compute_mel_numpy(audio)

        # CoreML has issues with very long sequences - chunk if longer than 30s worth of frames
        max_frames = 30 * SAMPLE_RATE // HOP_LENGTH  # ~3000 frames for 30s
        if mel.shape[0] > max_frames:
            return self._extract_onnx_chunked(mel, threshold, max_frames)

        # Pad to multiple of 32
        n_frames = mel.shape[0]
        pad_frames = 32 * ((n_frames - 1) // 32 + 1) - n_frames
        if pad_frames > 0:
            mel = np.pad(mel, ((0, pad_frames), (0, 0)), mode='reflect')

        # Add batch dimension and transpose for model: [1, mels, frames]
        mel_input = mel.T[np.newaxis, :, :]  # [1, mels, frames]

        # Run inference
        outputs = self.session.run(None, {"input": mel_input.astype(np.float32)})
        hidden = outputs[0][0, :n_frames, :]  # [frames, classes]

        # Decode to F0
        f0 = self._decode_f0(hidden, threshold)

        return f0

    def _extract_onnx_chunked(self, mel: np.ndarray, threshold: float, chunk_size: int) -> np.ndarray:
        """
        Extract F0 from long audio by processing mel spectrogram in chunks.

        This avoids CoreML's "Error in dynamically resizing for sequence length"
        error that occurs with very long sequences.

        Args:
            mel: Full mel spectrogram [frames, mels]
            threshold: Voicing threshold
            chunk_size: Max frames per chunk

        Returns:
            Full F0 array
        """
        # Use overlapping chunks to avoid boundary artifacts
        overlap = 200  # ~2 seconds of overlap in frames
        step = chunk_size - overlap

        all_f0 = []
        pos = 0
        total_frames = mel.shape[0]

        while pos < total_frames:
            # Get chunk
            end = min(pos + chunk_size, total_frames)
            chunk = mel[pos:end]
            n_frames = chunk.shape[0]

            # Pad to multiple of 32
            pad_frames = 32 * ((n_frames - 1) // 32 + 1) - n_frames
            if pad_frames > 0:
                chunk = np.pad(chunk, ((0, pad_frames), (0, 0)), mode='reflect')

            # Add batch dimension and transpose: [1, mels, frames]
            mel_input = chunk.T[np.newaxis, :, :].astype(np.float32)

            # Run inference
            outputs = self.session.run(None, {"input": mel_input})
            hidden = outputs[0][0, :n_frames, :]  # [frames, classes]

            # Decode to F0
            chunk_f0 = self._decode_f0(hidden, threshold)

            if pos == 0:
                # First chunk: use all frames
                all_f0.append(chunk_f0)
            else:
                # Subsequent chunks: skip overlap frames
                if overlap < len(chunk_f0):
                    all_f0.append(chunk_f0[overlap:])
                else:
                    all_f0.append(chunk_f0)

            pos += step

            # Break if we've processed all frames
            if end >= total_frames:
                break

        return np.concatenate(all_f0)

    def _extract_pytorch(self, audio: np.ndarray, threshold: float) -> np.ndarray:
        """Extract F0 using PyTorch model."""
        import torch
        import torch.nn.functional as F

        # Convert to tensor
        audio_tensor = torch.from_numpy(audio).float().to(self.torch_device).unsqueeze(0)

        # Compute mel spectrogram
        mel = self.mel_extractor(audio_tensor, center=True)

        # Run model
        with torch.no_grad():
            n_frames = mel.shape[-1]
            # Pad to multiple of 32
            mel_padded = F.pad(
                mel, (0, 32 * ((n_frames - 1) // 32 + 1) - n_frames), mode="reflect"
            )
            hidden = self.model(mel_padded)
            hidden = hidden[:, :n_frames]

        hidden = hidden.squeeze(0).cpu().numpy()

        # Decode to F0
        f0 = self._decode_f0(hidden, threshold)

        return f0

    def _decode_f0(self, hidden: np.ndarray, threshold: float) -> np.ndarray:
        """Decode hidden representation to F0 values."""
        # Local average cents computation
        center = np.argmax(hidden, axis=1)
        hidden_padded = np.pad(hidden, ((0, 0), (4, 4)))
        center += 4

        # Compute weighted average around peak
        todo_salience = []
        todo_cents_mapping = []
        starts = center - 4
        ends = center + 5

        for idx in range(hidden.shape[0]):
            todo_salience.append(hidden_padded[idx, starts[idx]:ends[idx]])
            todo_cents_mapping.append(self.cents_mapping[starts[idx]:ends[idx]])

        todo_salience = np.array(todo_salience)
        todo_cents_mapping = np.array(todo_cents_mapping)

        # Weighted average
        product_sum = np.sum(todo_salience * todo_cents_mapping, axis=1)
        weight_sum = np.sum(todo_salience, axis=1)
        cents = product_sum / (weight_sum + 1e-6)

        # Apply threshold
        max_salience = np.max(hidden, axis=1)
        cents[max_salience <= threshold] = 0

        # Convert cents to Hz
        f0 = 10 * (2 ** (cents / 1200))
        f0[cents == 0] = 0

        return f0

    def get_pitch_shift(self, f0: np.ndarray, semitones: float) -> np.ndarray:
        """
        Apply pitch shift to F0 values.

        Args:
            f0: F0 array in Hz
            semitones: Pitch shift in semitones (positive = up)

        Returns:
            Shifted F0 array
        """
        factor = 2 ** (semitones / 12)
        f0_shifted = f0.copy()
        voiced = f0 > 0
        f0_shifted[voiced] = f0[voiced] * factor
        return f0_shifted


def convert_rmvpe_to_onnx(
    pytorch_path: str,
    onnx_path: str,
    opset_version: int = 14,
) -> None:
    """
    Convert RMVPE PyTorch model to ONNX format.

    Args:
        pytorch_path: Path to .pt model
        onnx_path: Output .onnx path
        opset_version: ONNX opset version
    """
    import torch
    from .rmvpe_model import E2E
    from .utils import torchscript_onnx_export_kwargs

    # Load model
    model = E2E(4, 1, (2, 2))
    ckpt = torch.load(pytorch_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt)
    model.eval()

    # Dummy input: log-mel spectrogram [batch, mels, frames] (frames a multiple
    # of 32 for the U-Net), the same layout as the published rmvpe.onnx.
    dummy_input = torch.randn(1, N_MELS, 128)

    # Export
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {2: "time"},
            "output": {1: "time"},
        },
        **torchscript_onnx_export_kwargs(),
    )

    print(f"Converted RMVPE to ONNX: {onnx_path}")
