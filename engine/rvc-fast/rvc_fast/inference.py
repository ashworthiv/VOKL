"""ONNX inference engine for RVC voice conversion."""

import os
from pathlib import Path
from typing import Optional, Tuple, Union
import warnings

import numpy as np

from .utils import (
    TimingStats,
    timer,
    load_audio,
    save_audio,
    get_optimal_provider,
    get_audio_duration,
)
from .f0_extract import F0Extractor



def apply_protect(
    features: np.ndarray,
    features_orig: np.ndarray,
    pitch_float: np.ndarray,
    protect: float,
) -> np.ndarray:
    """RVC's "protect": keep consonants and breaths intelligible.

    On unvoiced frames (pitch below 1 Hz, i.e. consonants, breaths, silence) the
    index-retrieved features are pulled back toward the original content
    features, weighted by ``protect``; voiced frames are untouched. Values of
    0.5 or more disable it. This follows the protect step of RVC-Project's
    inference pipeline (Retrieval-based-Voice-Conversion-WebUI,
    infer/modules/vc/pipeline.py, MIT License), reimplemented here in NumPy.
    It only has an effect when an index is used (otherwise both feature sets
    are identical).

    All arrays are at the pitch frame rate (100 frames/s): features
    ``[frames, dim]``, pitch ``[frames]``.
    """
    if protect >= 0.5:
        return features
    n = min(len(features), len(features_orig), len(pitch_float))
    weight = np.where(pitch_float[:n] < 1.0, protect, 1.0).astype(np.float32)[:, None]
    out = features.copy()
    out[:n] = features[:n] * weight + features_orig[:n] * (1.0 - weight)
    return out

class RVCInference:
    """
    Fast RVC inference using ONNX Runtime with CoreML acceleration.

    This class handles the full voice conversion pipeline:
    1. Load audio
    2. Extract F0 (pitch)
    3. Extract content features (HuBERT/ContentVec)
    4. Run RVC generator model
    5. Save output

    Optimized for Apple Silicon with CoreML acceleration.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        f0_model_path: Optional[str] = None,
        hubert_model_path: Optional[str] = None,
        index_path: Optional[str] = None,
        device: str = "cpu",
    ):
        """
        Initialize RVC inference engine.

        Args:
            model_path: Path to RVC model (.onnx or .pth)
            f0_model_path: Path to RMVPE model for F0 extraction
            hubert_model_path: Path to HuBERT/ContentVec model
            index_path: Path to .index file for feature retrieval
            device: Device for PyTorch operations ("cpu", "mps", "cuda")
        """
        self.device = device
        self.stats = TimingStats()

        # Models
        self.rvc_session = None
        self.f0_extractor = None
        self.hubert_session = None
        self.index = None

        # Model config
        self.sample_rate = 16000
        self.hop_length = 160
        self.version = 2  # RVC v1 or v2
        self.feature_dim = 768  # v2 uses 768, v1 uses 256
        # Output rate depends on the voice model (32k/40k/48k). It is measured
        # from the first inference (warmup) via _note_output_rate.
        self.output_sr = 48000

        # Load models if provided
        if model_path:
            self.load_model(model_path)
        if f0_model_path:
            self.load_f0_model(f0_model_path)
        if hubert_model_path:
            self.load_hubert_model(hubert_model_path)
        if index_path:
            self.load_index(index_path)

    def load_model(self, model_path: str) -> None:
        """Load RVC model (ONNX or PyTorch)."""
        import onnxruntime as ort

        model_path = Path(model_path)

        # Check for ONNX version
        onnx_path = model_path.with_suffix(".onnx") if model_path.suffix != ".onnx" else model_path

        if onnx_path.exists():
            self._load_onnx_model(onnx_path)
        elif model_path.suffix == ".pth" or model_path.exists():
            # Need to convert to ONNX first
            raise ValueError(
                f"PyTorch model found at {model_path}. "
                f"Please convert to ONNX first using: rvc-fast convert-model {model_path}"
            )
        else:
            raise FileNotFoundError(f"Model not found: {model_path}")

    def _load_onnx_model(self, model_path: Path) -> None:
        """Load ONNX model with CoreML acceleration."""
        import onnxruntime as ort

        providers = get_optimal_provider()

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = os.cpu_count()

        # Enable memory pattern optimization
        sess_options.enable_mem_pattern = True
        sess_options.enable_cpu_mem_arena = True

        self.rvc_session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=providers,
        )

        # Detect model version from input shapes
        inputs = {inp.name: inp for inp in self.rvc_session.get_inputs()}
        if "phone" in inputs:
            phone_shape = inputs["phone"].shape
            if len(phone_shape) >= 3:
                self.feature_dim = phone_shape[-1] if phone_shape[-1] is not None else 768
                self.version = 2 if self.feature_dim == 768 else 1

    def load_f0_model(self, model_path: str) -> None:
        """Load F0 extraction model."""
        self.f0_extractor = F0Extractor(
            model_path=model_path,
            device=self.device,
            use_onnx=True,
        )

    def load_hubert_model(self, model_path: str, use_fp16: bool = True) -> None:
        """
        Load HuBERT/ContentVec model for content feature extraction.

        Args:
            model_path: Path to ONNX model
            use_fp16: Use an FP16 sibling file if present (usually a little faster)
        """
        import onnxruntime as ort

        model_path = Path(model_path)

        # Prefer an FP16 sibling (e.g. vec-768-layer-12_fp16.onnx) if one exists
        if use_fp16:
            fp16_path = model_path.with_stem(model_path.stem + "_fp16")
            if fp16_path.exists():
                model_path = fp16_path

        if not model_path.exists():
            raise FileNotFoundError(f"HuBERT model not found: {model_path}")

        providers = get_optimal_provider()

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.hubert_session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_options,
            providers=providers,
        )

    def load_index(self, index_path: str) -> None:
        """Load faiss index for feature retrieval."""
        import faiss

        index_path = Path(index_path)
        if not index_path.exists():
            warnings.warn(f"Index file not found: {index_path}. Quality may be reduced.")
            return

        self.index = faiss.read_index(str(index_path))

        # Build DirectMap for reconstruct() to work with IVF indexes
        if hasattr(self.index, 'make_direct_map'):
            self.index.make_direct_map()

        self.index_rate = 0.5  # Default blend rate

    def warmup(self, verbose: bool = False) -> float:
        """
        Warm up models by running dummy inference.

        CoreML compiles models on first inference, which can take 30-60s.
        Call this after loading models to avoid delays on first real conversion.

        Args:
            verbose: Print warmup progress

        Returns:
            Warmup time in seconds
        """
        import time
        start = time.perf_counter()

        # Small dummy audio (0.5s = 8000 samples at 16kHz)
        dummy_samples = 8000
        dummy_audio = np.random.randn(dummy_samples).astype(np.float32) * 0.1

        # Warm up F0 extractor (RMVPE)
        if self.f0_extractor is not None:
            if verbose:
                print("  Warming up F0 extractor...")
            f0 = self.f0_extractor.extract(dummy_audio, sr=self.sample_rate)
            pitch_encoded, pitch_float = self.encode_pitch(f0)
        else:
            # Create dummy pitch data
            n_frames = dummy_samples // self.hop_length
            pitch_encoded = np.zeros(n_frames, dtype=np.int64)
            pitch_float = np.zeros(n_frames, dtype=np.float32)

        # Warm up HuBERT/ContentVec
        if self.hubert_session is not None:
            if verbose:
                print("  Warming up feature extractor...")
            features = self.extract_features(dummy_audio)
        else:
            n_frames = dummy_samples // self.hop_length
            features = np.random.randn(n_frames, self.feature_dim).astype(np.float32)

        # Warm up RVC generator
        if self.rvc_session is not None:
            if verbose:
                print("  Warming up RVC generator...")
            min_len = min(len(features), len(pitch_encoded))
            features = features[:min_len]
            pitch_encoded = pitch_encoded[:min_len]
            pitch_float = pitch_float[:min_len]

            # Run dummy inference
            self._run_rvc_inference(features, pitch_encoded, pitch_float, protect=0.5)

        warmup_time = time.perf_counter() - start
        if verbose:
            print(f"  Warmup complete: {warmup_time:.1f}s")

        return warmup_time

    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract content features from audio using HuBERT/ContentVec.

        Args:
            audio: Audio signal (16kHz, mono, float32)

        Returns:
            Feature array [frames, feature_dim]
        """
        if self.hubert_session is None:
            raise RuntimeError("HuBERT model not loaded. Call load_hubert_model() first.")

        # CoreML has issues with very long sequences - chunk audio longer than 30s
        max_chunk_samples = 30 * self.sample_rate  # 30 seconds

        if audio.ndim == 1 and len(audio) > max_chunk_samples:
            return self._extract_features_chunked(audio, max_chunk_samples)

        # Ensure proper shape [1, 1, samples] for ContentVec model
        if audio.ndim == 1:
            audio = audio[np.newaxis, np.newaxis, :]  # [1, 1, samples]
        elif audio.ndim == 2:
            audio = audio[:, np.newaxis, :]  # [batch, 1, samples]

        # Run inference
        audio = audio.astype(np.float32)
        outputs = self.hubert_session.run(None, {"source": audio})

        features = outputs[0]  # [batch, frames, features]
        return features[0]  # [frames, features]

    def _extract_features_chunked(self, audio: np.ndarray, chunk_size: int) -> np.ndarray:
        """
        Extract features from long audio by processing in chunks.

        This avoids CoreML's "Error in dynamically resizing for sequence length"
        error that occurs with very long audio files.

        Args:
            audio: Full audio signal (1D, 16kHz, mono, float32)
            chunk_size: Max samples per chunk

        Returns:
            Concatenated feature array [total_frames, feature_dim]
        """
        # Use overlapping chunks to avoid boundary artifacts
        overlap = self.sample_rate * 2  # 2 second overlap
        step = chunk_size - overlap

        all_features = []
        pos = 0

        while pos < len(audio):
            # Get chunk
            end = min(pos + chunk_size, len(audio))
            chunk = audio[pos:end]

            # Shape for ContentVec: [1, 1, samples]
            chunk_input = chunk[np.newaxis, np.newaxis, :].astype(np.float32)

            # Run inference on chunk
            outputs = self.hubert_session.run(None, {"source": chunk_input})
            chunk_features = outputs[0][0]  # [frames, features]

            if pos == 0:
                # First chunk: use all frames
                all_features.append(chunk_features)
            else:
                # Subsequent chunks: skip overlap frames (2s = ~100 frames at 50Hz)
                overlap_frames = overlap // self.hop_length
                if overlap_frames < len(chunk_features):
                    all_features.append(chunk_features[overlap_frames:])
                else:
                    all_features.append(chunk_features)

            pos += step

            # Break if we've processed all audio
            if end >= len(audio):
                break

        return np.concatenate(all_features, axis=0)

    def retrieve_features(
        self,
        features: np.ndarray,
        k: int = 3,
        index_rate: float = 0.5,
    ) -> np.ndarray:
        """
        Retrieve similar features from index to improve quality.

        Args:
            features: Input features [frames, dim]
            k: Number of neighbors to retrieve
            index_rate: Blend rate between input and retrieved features

        Returns:
            Blended features
        """
        if self.index is None:
            return features

        # Search for nearest neighbors
        features_norm = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-6)
        distances, indices = self.index.search(features_norm.astype(np.float32), k)

        # Get retrieved features
        retrieved = np.zeros_like(features)
        for i in range(features.shape[0]):
            weights = 1.0 / (distances[i] + 1e-6)
            weights /= weights.sum()
            for j in range(k):
                idx = indices[i, j]
                if idx >= 0:
                    retrieved[i] += weights[j] * self.index.reconstruct(int(idx))

        # Blend
        blended = (1 - index_rate) * features + index_rate * retrieved
        return blended

    def encode_pitch(self, f0: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encode F0 for model input.

        Args:
            f0: F0 array in Hz

        Returns:
            Tuple of (encoded pitch, pitch float)
        """
        f0_min = 50.0
        f0_max = 1100.0

        # Mel scale encoding
        f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
        f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
        f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)

        # Normalize to 0-255 range
        f0_encoded = np.clip(
            (f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1,
            1,
            255,
        )
        f0_encoded[f0 == 0] = 0

        return f0_encoded.astype(np.int64), f0.astype(np.float32)

    def convert(
        self,
        input_path: str,
        output_path: str,
        pitch_shift: int = 0,
        index_rate: float = 0.5,
        protect: float = 0.5,
        benchmark: bool = False,
    ) -> TimingStats:
        """
        Convert voice in audio file.

        Args:
            input_path: Path to input audio file
            output_path: Path to output audio file
            pitch_shift: Pitch shift in semitones
            index_rate: Index retrieval blend rate (0-1)
            protect: Consonant protection (0-1)
            benchmark: Print detailed timing information

        Returns:
            TimingStats with timing breakdown
        """
        self.stats = TimingStats()
        total_start = __import__("time").perf_counter()

        # Duration, for the real-time factor in the benchmark summary
        audio_duration = get_audio_duration(input_path)

        # Load audio
        audio, sr = load_audio(input_path, sr=self.sample_rate)

        # Model loading timing (if not already loaded, this would be measured)
        with timer(self.stats, "model_load"):
            pass

        # For long audio (>30s), process in chunks to avoid CoreML dynamic shape errors
        max_chunk_samples = 30 * self.sample_rate  # 30 seconds
        if len(audio) > max_chunk_samples:
            output_audio = self._convert_chunked(
                audio, pitch_shift, index_rate, protect, max_chunk_samples
            )
        else:
            output_audio = self._convert_single(
                audio, pitch_shift, index_rate, protect
            )

        # Save at the voice model's own rate (measured during inference)
        output_sr = self.output_sr
        with timer(self.stats, "save"):
            save_audio(output_path, output_audio, output_sr)

        # Total time
        self.stats.total = __import__("time").perf_counter() - total_start

        if benchmark:
            self.stats.print_summary(audio_duration)

        return self.stats

    def _convert_single(
        self,
        audio: np.ndarray,
        pitch_shift: int,
        index_rate: float,
        protect: float,
    ) -> np.ndarray:
        """Convert a single audio segment (short enough to process in one pass)."""
        # F0 extraction
        with timer(self.stats, "f0_extract"):
            if self.f0_extractor is None:
                raise RuntimeError("F0 model not loaded. Call load_f0_model() first.")

            f0 = self.f0_extractor.extract(audio, sr=self.sample_rate)

            if pitch_shift != 0:
                f0 = self.f0_extractor.get_pitch_shift(f0, pitch_shift)

            pitch_encoded, pitch_float = self.encode_pitch(f0)

        # Inference
        with timer(self.stats, "inference"):
            if self.rvc_session is None:
                raise RuntimeError("RVC model not loaded. Call load_model() first.")

            features_orig = None
            if self.hubert_session is not None:
                features = self.extract_features(audio)

                if self.index is not None and index_rate > 0:
                    if protect < 0.5:
                        features_orig = features
                    features = self.retrieve_features(features, index_rate=index_rate)
            else:
                n_frames = len(f0)
                features = np.random.randn(n_frames, self.feature_dim).astype(np.float32)
                warnings.warn("HuBERT model not loaded. Using random features (poor quality).")

            # Run inference
            output_audio = self._run_rvc_inference(
                features, pitch_encoded, pitch_float, protect, features_orig=features_orig
            )

        return output_audio

    def _convert_chunked(
        self,
        audio: np.ndarray,
        pitch_shift: int,
        index_rate: float,
        protect: float,
        chunk_size: int,
    ) -> np.ndarray:
        """
        Convert long audio by processing in chunks with crossfading.

        Each chunk goes through the full pipeline (F0 + features + RVC)
        to avoid frame alignment issues between different models.
        """
        # Overlap in samples (2 seconds for smooth crossfade)
        overlap = 2 * self.sample_rate
        step = chunk_size - overlap

        chunk_outputs = []
        pos = 0

        while pos < len(audio):
            end = min(pos + chunk_size, len(audio))
            chunk = audio[pos:end]

            # Process this chunk through the full pipeline
            # F0 extraction
            f0 = self.f0_extractor.extract(chunk, sr=self.sample_rate)
            if pitch_shift != 0:
                f0 = self.f0_extractor.get_pitch_shift(f0, pitch_shift)
            pitch_encoded, pitch_float = self.encode_pitch(f0)

            # Feature extraction
            features = self.extract_features(chunk)
            features_orig = None
            if self.index is not None and index_rate > 0:
                if protect < 0.5:
                    features_orig = features
                features = self.retrieve_features(features, index_rate=index_rate)

            # RVC inference
            output = self._run_rvc_inference(
                features, pitch_encoded, pitch_float, protect, features_orig=features_orig
            )
            chunk_outputs.append(output)

            pos += step
            if end >= len(audio):
                break

        # Stitch outputs with crossfading
        if len(chunk_outputs) == 1:
            return chunk_outputs[0]

        # Overlap in output samples (input is 16 kHz, output is the model's rate)
        output_overlap = int(round(overlap * self.output_sr / self.sample_rate))

        result_parts = []
        for i, chunk_audio in enumerate(chunk_outputs):
            if i == 0:
                # First chunk: keep all except overlap at end
                if len(chunk_audio) > output_overlap:
                    result_parts.append(chunk_audio[:-output_overlap])
                else:
                    result_parts.append(chunk_audio)
            elif i == len(chunk_outputs) - 1:
                # Last chunk: crossfade at start, keep rest
                prev_audio = chunk_outputs[i - 1]
                actual_overlap = min(output_overlap, len(prev_audio), len(chunk_audio))

                fade_out = np.linspace(1, 0, actual_overlap).astype(np.float32)
                fade_in = np.linspace(0, 1, actual_overlap).astype(np.float32)

                prev_overlap = prev_audio[-actual_overlap:]
                curr_overlap = chunk_audio[:actual_overlap]
                blended = prev_overlap * fade_out + curr_overlap * fade_in

                result_parts.append(blended)
                result_parts.append(chunk_audio[actual_overlap:])
            else:
                # Middle chunks: crossfade at start, exclude overlap at end
                prev_audio = chunk_outputs[i - 1]
                actual_overlap = min(output_overlap, len(prev_audio), len(chunk_audio))

                fade_out = np.linspace(1, 0, actual_overlap).astype(np.float32)
                fade_in = np.linspace(0, 1, actual_overlap).astype(np.float32)

                prev_overlap = prev_audio[-actual_overlap:]
                curr_overlap = chunk_audio[:actual_overlap]
                blended = prev_overlap * fade_out + curr_overlap * fade_in

                result_parts.append(blended)
                # Middle part: skip overlap at start and end
                if len(chunk_audio) > actual_overlap + output_overlap:
                    result_parts.append(chunk_audio[actual_overlap:-output_overlap])

        return np.concatenate(result_parts)

    def _run_rvc_inference(
        self,
        features: np.ndarray,
        pitch_encoded: np.ndarray,
        pitch_float: np.ndarray,
        protect: float = 0.5,
        features_orig: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Run RVC model inference.

        Args:
            features: Content features [frames, dim] (after index retrieval)
            pitch_encoded: Encoded pitch [frames]
            pitch_float: Raw pitch in Hz [frames]
            protect: Consonant/breath protection (< 0.5 enables it, see apply_protect)
            features_orig: Features before index retrieval (needed for protect)

        Returns:
            Output audio array
        """
        # Upsample features 2x to match F0 frame rate (like original RVC)
        # Use simple repeat (duplicate each frame) to avoid interpolation artifacts
        features_upsampled = np.repeat(features, 2, axis=0)

        # Align lengths (features now ~2x original, should match F0)
        min_len = min(len(features_upsampled), len(pitch_encoded))
        features_upsampled = features_upsampled[:min_len]
        pitch_encoded = pitch_encoded[:min_len]
        pitch_float = pitch_float[:min_len]

        if features_orig is not None:
            orig_upsampled = np.repeat(features_orig, 2, axis=0)[:min_len]
            features_upsampled = apply_protect(features_upsampled, orig_upsampled, pitch_float, protect)

        # CoreML has issues with very long sequences - chunk if longer than ~30s (3000 frames)
        max_frames = 3000  # ~30 seconds at 100 frames/sec
        if min_len > max_frames:
            return self._run_rvc_inference_chunked(
                features_upsampled, pitch_encoded, pitch_float, protect, max_frames
            )

        # Add batch dimension
        features_batch = features_upsampled[np.newaxis, :, :].astype(np.float32)
        pitch = pitch_encoded[np.newaxis, :].astype(np.int64)
        pitchf = pitch_float[np.newaxis, :].astype(np.float32)
        phone_lengths = np.array([min_len], dtype=np.int64)

        # Speaker ID (typically 0 for single-speaker models)
        sid = np.array([0], dtype=np.int64)

        # Random noise input: [1, 192, seq_len]
        rnd = np.random.randn(1, 192, min_len).astype(np.float32)

        # Get input names from model
        input_names = [inp.name for inp in self.rvc_session.get_inputs()]

        # Build input dict based on model requirements
        inputs = {}
        for name in input_names:
            if name == "phone" or name == "feats":
                inputs[name] = features_batch
            elif name == "phone_lengths" or name == "feats_lengths":
                inputs[name] = phone_lengths
            elif name == "pitch":
                inputs[name] = pitch
            elif name == "pitchf":
                inputs[name] = pitchf
            elif name in ("ds", "sid", "speaker_id"):
                inputs[name] = sid
            elif name in ("rnd", "noise", "rand"):
                inputs[name] = rnd

        # Run inference
        outputs = self.rvc_session.run(None, inputs)
        audio = outputs[0]

        # Squeeze output
        if audio.ndim > 1:
            audio = audio.squeeze()

        self._note_output_rate(len(audio), min_len)
        return audio

    def _note_output_rate(self, n_samples: int, n_frames: int) -> None:
        """Derive the model's sample rate from its output length.

        Features run at 100 frames/s (10 ms), so samples-per-frame * 100 is the
        rate: 400 -> 40 kHz, 480 -> 48 kHz, 320 -> 32 kHz.
        """
        if n_frames <= 0 or n_samples <= 0:
            return
        measured = n_samples / n_frames * 100
        self.output_sr = min((32000, 40000, 48000), key=lambda sr: abs(sr - measured))

    def _run_rvc_inference_chunked(
        self,
        features: np.ndarray,
        pitch_encoded: np.ndarray,
        pitch_float: np.ndarray,
        protect: float,
        chunk_size: int,
    ) -> np.ndarray:
        """
        Run RVC inference in chunks for long audio to avoid CoreML errors.

        Uses crossfading between chunks to avoid clicks at boundaries.

        Args:
            features: Content features at the pitch frame rate [frames, dim]
                (already upsampled 2x and protected by _run_rvc_inference)
            pitch_encoded: Encoded pitch [frames]
            pitch_float: Raw pitch in Hz [frames]
            protect: Unused here (already applied); kept for signature stability
            chunk_size: Max frames per chunk

        Returns:
            Full output audio array
        """
        # Align with pitch
        min_len = min(len(features), len(pitch_encoded))
        features = features[:min_len]
        pitch_encoded = pitch_encoded[:min_len]
        pitch_float = pitch_float[:min_len]

        # Overlap in frames (2 seconds = 200 frames at 100fps)
        overlap_frames = 200
        step = chunk_size - overlap_frames

        total_frames = len(features)

        # Get input names once
        input_names = [inp.name for inp in self.rvc_session.get_inputs()]
        sid = np.array([0], dtype=np.int64)

        # First, process all chunks and store the full audio for each
        chunk_audios = []
        chunk_positions = []  # Track frame positions for each chunk
        pos = 0

        while pos < total_frames:
            end = min(pos + chunk_size, total_frames)
            chunk_len = end - pos

            chunk_features = features[pos:end]
            chunk_pitch = pitch_encoded[pos:end]
            chunk_pitchf = pitch_float[pos:end]

            # Add batch dimensions
            chunk_features = chunk_features[np.newaxis, :, :].astype(np.float32)
            chunk_pitch = chunk_pitch[np.newaxis, :].astype(np.int64)
            chunk_pitchf = chunk_pitchf[np.newaxis, :].astype(np.float32)
            phone_lengths = np.array([chunk_len], dtype=np.int64)
            rnd = np.random.randn(1, 192, chunk_len).astype(np.float32)

            # Build inputs
            inputs = {}
            for name in input_names:
                if name == "phone" or name == "feats":
                    inputs[name] = chunk_features
                elif name == "phone_lengths" or name == "feats_lengths":
                    inputs[name] = phone_lengths
                elif name == "pitch":
                    inputs[name] = chunk_pitch
                elif name == "pitchf":
                    inputs[name] = chunk_pitchf
                elif name in ("ds", "sid", "speaker_id"):
                    inputs[name] = sid
                elif name in ("rnd", "noise", "rand"):
                    inputs[name] = rnd

            # Run inference
            outputs = self.rvc_session.run(None, inputs)
            chunk_audio = outputs[0]
            if chunk_audio.ndim > 1:
                chunk_audio = chunk_audio.squeeze()

            chunk_audios.append(chunk_audio)
            chunk_positions.append((pos, end))

            pos += step
            if end >= total_frames:
                break

        first_frames = chunk_positions[0][1] - chunk_positions[0][0]
        self._note_output_rate(len(chunk_audios[0]), first_frames)

        # Now stitch chunks together with crossfading
        if len(chunk_audios) == 1:
            return chunk_audios[0]

        # Calculate samples per frame from first chunk
        first_chunk_frames = chunk_positions[0][1] - chunk_positions[0][0]
        samples_per_frame = len(chunk_audios[0]) / first_chunk_frames
        overlap_samples = int(overlap_frames * samples_per_frame)

        # Build final audio
        result_parts = []

        for i, chunk_audio in enumerate(chunk_audios):
            if i == 0:
                # First chunk: use all except overlap region at end
                result_parts.append(chunk_audio[:-overlap_samples])
            elif i == len(chunk_audios) - 1:
                # Last chunk: crossfade at beginning, use rest
                prev_audio = chunk_audios[i - 1]

                # Create crossfade
                fade_out = np.linspace(1, 0, overlap_samples).astype(np.float32)
                fade_in = np.linspace(0, 1, overlap_samples).astype(np.float32)

                prev_overlap = prev_audio[-overlap_samples:]
                curr_overlap = chunk_audio[:overlap_samples]
                blended = prev_overlap * fade_out + curr_overlap * fade_in

                result_parts.append(blended)
                result_parts.append(chunk_audio[overlap_samples:])
            else:
                # Middle chunks: crossfade at beginning, exclude overlap at end
                prev_audio = chunk_audios[i - 1]

                fade_out = np.linspace(1, 0, overlap_samples).astype(np.float32)
                fade_in = np.linspace(0, 1, overlap_samples).astype(np.float32)

                prev_overlap = prev_audio[-overlap_samples:]
                curr_overlap = chunk_audio[:overlap_samples]
                blended = prev_overlap * fade_out + curr_overlap * fade_in

                result_parts.append(blended)
                # Keep middle part (after overlap, before next overlap)
                result_parts.append(chunk_audio[overlap_samples:-overlap_samples])

        return np.concatenate(result_parts)

    def convert_stream(
        self,
        audio_chunk: np.ndarray,
        pitch_shift: int = 0,
        crossfade_samples: int = 1600,
    ) -> np.ndarray:
        """
        Convert audio chunk for streaming (low latency).

        Args:
            audio_chunk: Audio chunk (16kHz, mono, float32)
            pitch_shift: Pitch shift in semitones
            crossfade_samples: Samples for crossfade

        Returns:
            Converted audio chunk
        """
        # Extract F0
        f0 = self.f0_extractor.extract(audio_chunk)
        if pitch_shift != 0:
            f0 = self.f0_extractor.get_pitch_shift(f0, pitch_shift)

        pitch_encoded, pitch_float = self.encode_pitch(f0)

        # Extract features
        features = self.extract_features(audio_chunk)

        # Run inference
        output = self._run_rvc_inference(features, pitch_encoded, pitch_float)

        return output


def create_inference_engine(
    model_path: str,
    f0_model_path: Optional[str] = None,
    hubert_model_path: Optional[str] = None,
    index_path: Optional[str] = None,
    device: str = "cpu",
) -> RVCInference:
    """
    Factory function to create a configured inference engine.

    Args:
        model_path: Path to RVC model
        f0_model_path: Path to RMVPE model
        hubert_model_path: Path to HuBERT model
        index_path: Path to .index file
        device: Device for PyTorch operations

    Returns:
        Configured RVCInference instance
    """
    engine = RVCInference(device=device)

    engine.load_model(model_path)

    if f0_model_path:
        engine.load_f0_model(f0_model_path)

    if hubert_model_path:
        engine.load_hubert_model(hubert_model_path)

    if index_path:
        engine.load_index(index_path)

    return engine
