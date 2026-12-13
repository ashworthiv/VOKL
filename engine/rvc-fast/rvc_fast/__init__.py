"""rvc-fast: RVC voice conversion on ONNX Runtime with CoreML acceleration for Apple Silicon."""

__version__ = "0.1.0"

from .inference import RVCInference
from .f0_extract import F0Extractor
from .convert import ModelConverter

__all__ = ["RVCInference", "F0Extractor", "ModelConverter", "__version__"]
