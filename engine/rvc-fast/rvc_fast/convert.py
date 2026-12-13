"""Convert RVC PyTorch models to ONNX format."""

from pathlib import Path
from typing import Optional

# Opset of known-good RVC voice exports used with ONNX Runtime + CoreML.
RVC_ONNX_OPSET = 16


class ModelConverter:
    """
    Convert RVC models from PyTorch to ONNX format for fast inference.

    Supports:
    - RVC v1 (256-dim) and v2 (768-dim) voice models trained with pitch guidance
    - The RMVPE pitch model (rmvpe.pt)

    HuBERT/ContentVec export is not implemented; download the ready-made ONNX
    with `rvc-fast download contentvec`.
    """

    def __init__(self, opset_version: int = 14):
        """
        Initialize converter.

        Args:
            opset_version: ONNX opset version (14+ recommended)
        """
        self.opset_version = opset_version

    def convert_rvc_model(
        self,
        pth_path: str,
        onnx_path: Optional[str] = None,
        simplify: bool = False,
    ) -> str:
        """
        Convert an RVC voice model (.pth) to ONNX.

        Uses the ONNX-exportable synthesizer from RVC-Project (vendored under
        rvc_fast/vendor/rvc_project, MIT) and the same input layout as
        RVC-Project's own exporter: phone, phone_lengths, pitch, pitchf, ds, rnd.

        Only models trained with pitch guidance (f0=1, the norm for singing)
        are supported.

        Args:
            pth_path: Path to the small inference .pth (from RVC's weights/ folder)
            onnx_path: Output .onnx path (default: same name with .onnx extension)
            simplify: Run onnx-simplifier after conversion (needs `onnxsim`)

        Returns:
            Path to converted ONNX model
        """
        import torch

        from .utils import torchscript_onnx_export_kwargs
        from .vendor.rvc_project.models_onnx import SynthesizerTrnMsNSFsidM

        pth_path = Path(pth_path)
        onnx_path = pth_path.with_suffix(".onnx") if onnx_path is None else Path(onnx_path)

        # RVC checkpoints store config lists and strings next to the tensors, so
        # they need full unpickling. Only convert models from sources you trust.
        checkpoint = torch.load(pth_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict) or "weight" not in checkpoint or "config" not in checkpoint:
            raise ValueError(
                "Not an RVC inference model (missing 'weight'/'config'). Use the small .pth "
                "from RVC's weights folder, not a G_*.pth/D_*.pth training checkpoint."
            )
        if int(checkpoint.get("f0", 1)) == 0:
            raise ValueError("Models trained without pitch guidance (f0=0) are not supported.")

        version = checkpoint.get("version", "v1")
        config = list(checkpoint["config"])
        # Same fix-up as RVC-Project's exporter: speaker count from the embedding.
        config[-3] = checkpoint["weight"]["emb_g.weight"].shape[0]
        vec_channels = 256 if version == "v1" else 768
        print(f"Detected RVC {version} model, {config[-1]} Hz, {vec_channels}-dim features")

        net_g = SynthesizerTrnMsNSFsidM(*config, is_half=False, version=version)
        result = net_g.load_state_dict(checkpoint["weight"], strict=False)
        # enc_q (posterior encoder) is training-only and absent from inference
        # checkpoints; anything else missing means the architecture does not match.
        missing = [k for k in result.missing_keys if not k.startswith("enc_q.")]
        if missing:
            raise ValueError(f"Checkpoint does not match the RVC architecture; missing: {missing[:5]}")
        net_g.eval()

        frames = 200
        dummy_inputs = (
            torch.rand(1, frames, vec_channels),            # phone (content features)
            torch.tensor([frames]).long(),                  # phone_lengths
            torch.randint(size=(1, frames), low=5, high=255),  # pitch (coarse)
            torch.rand(1, frames),                          # pitchf (Hz)
            torch.LongTensor([0]),                          # ds (speaker id)
            torch.rand(1, 192, frames),                     # rnd (noise)
        )
        export_kwargs = dict(
            dynamic_axes={"phone": [1], "pitch": [1], "pitchf": [1], "rnd": [2]},
            do_constant_folding=False,
            opset_version=max(self.opset_version, RVC_ONNX_OPSET),
            input_names=["phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd"],
            output_names=["audio"],
        )
        # RVC-Project's exporter targets the TorchScript-based ONNX exporter.
        export_kwargs.update(torchscript_onnx_export_kwargs())

        print("Exporting to ONNX...")
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            torch.onnx.export(net_g, dummy_inputs, str(onnx_path), **export_kwargs)

        if simplify:
            try:
                import onnx
                from onnxsim import simplify as onnx_simplify

                print("Simplifying ONNX model...")
                model_onnx = onnx.load(str(onnx_path))
                model_simplified, check = onnx_simplify(model_onnx)
                if check:
                    onnx.save(model_simplified, str(onnx_path))
                    print("Simplified successfully")
                else:
                    print("Simplification check failed, keeping original")
            except ImportError:
                print("onnx-simplifier not installed, skipping simplification")

        print(f"Converted: {onnx_path}")
        return str(onnx_path)

    def convert_rmvpe(
        self,
        pth_path: str,
        onnx_path: Optional[str] = None,
    ) -> str:
        """
        Convert RMVPE model to ONNX.

        Args:
            pth_path: Path to rmvpe.pt
            onnx_path: Output path

        Returns:
            Path to converted model
        """
        from .f0_extract import convert_rmvpe_to_onnx

        pth_path = Path(pth_path)
        if onnx_path is None:
            onnx_path = pth_path.with_suffix(".onnx")

        convert_rmvpe_to_onnx(str(pth_path), str(onnx_path), self.opset_version)

        return str(onnx_path)

    def convert_hubert(
        self,
        pth_path: str,
        onnx_path: Optional[str] = None,
    ) -> str:
        """
        Convert HuBERT/ContentVec model to ONNX.

        Args:
            pth_path: Path to HuBERT .pt file
            onnx_path: Output path

        Returns:
            Path to converted model
        """
        raise NotImplementedError(
            "HuBERT/ContentVec export is not implemented. Download the ready-made ONNX "
            "with `rvc-fast download contentvec` instead."
        )

    def verify_onnx(self, onnx_path: str) -> bool:
        """
        Verify ONNX model is valid and runnable.

        Args:
            onnx_path: Path to ONNX model

        Returns:
            True if valid
        """
        import onnx
        import onnxruntime as ort

        # Check model validity
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
        print(f"ONNX model check passed: {onnx_path}")

        # Try to create session
        session = ort.InferenceSession(onnx_path)

        # Print model info
        print("\nModel inputs:")
        for inp in session.get_inputs():
            print(f"  {inp.name}: {inp.shape} ({inp.type})")

        print("\nModel outputs:")
        for out in session.get_outputs():
            print(f"  {out.name}: {out.shape} ({out.type})")

        return True


def auto_convert_model(pth_path: str, output: Optional[str] = None, simplify: bool = False) -> str:
    """
    Detect the model type from its filename and convert it to ONNX.

    Args:
        pth_path: Path to .pth/.pt file
        output: Output .onnx path (default: next to the input)
        simplify: Run onnx-simplifier (RVC voice models only)

    Returns:
        Path to ONNX file
    """
    pth_path = Path(pth_path)
    converter = ModelConverter()
    filename = pth_path.name.lower()

    if "rmvpe" in filename:
        return converter.convert_rmvpe(str(pth_path), output)
    if "hubert" in filename or "contentvec" in filename:
        return converter.convert_hubert(str(pth_path), output)
    # Anything else is treated as an RVC voice model.
    return converter.convert_rvc_model(str(pth_path), output, simplify)
