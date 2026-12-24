"""Per-package availability flags for the export toolchain (non-negotiable 18).

Each optional package gets its own ``try`` so one missing package never disables another's flag.
Cost class: host-side, once at import.
"""

import logging

logger = logging.getLogger(__name__)

try:
    import onnx  # noqa: F401

    HAVE_ONNX = True
except ImportError:
    HAVE_ONNX = False
    logger.warning("onnx is not installed; ONNX graph checks are unavailable.")

try:
    import onnxscript  # noqa: F401

    HAVE_ONNXSCRIPT = True
except ImportError:
    HAVE_ONNXSCRIPT = False
    logger.warning("onnxscript is not installed; dynamo=True ONNX export is unavailable.")

try:
    import onnxruntime  # noqa: F401

    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False
    logger.warning("onnxruntime is not installed; exported graphs cannot be run or verified.")

try:
    import tensorrt  # noqa: F401

    HAVE_TENSORRT = True
except ImportError:
    HAVE_TENSORRT = False
    logger.warning("tensorrt is not installed; TensorRT engine building is unavailable.")

try:
    import modelopt  # noqa: F401

    HAVE_MODELOPT = True
except ImportError:
    HAVE_MODELOPT = False
    logger.warning("modelopt is not installed; quantization tooling is unavailable.")
