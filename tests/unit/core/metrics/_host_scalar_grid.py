"""Input-type grid shared by the ``host_scalars`` consumer tests.

Each consumer of validation metrics (``host_scalars``, ``PerCallMetricSink``,
``feed_from_validation_loop``, ``feed_report_case_recorder``) is checked against
the same expected outcome per input type.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.core.metrics.outcome import NotApplicableSample

NOT_APPLICABLE = "not_applicable"
_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

#: (factory, expected): a float, NOT_APPLICABLE, or TypeError.
VALUE_GRID = [
    pytest.param(lambda: 2.5, 2.5, id="python_float"),
    pytest.param(lambda: 3, 3.0, id="python_int"),
    pytest.param(lambda: np.float32(1.5), 1.5, id="numpy_scalar"),
    pytest.param(lambda: torch.tensor(0.25), 0.25, id="tensor_0d_cpu"),
    pytest.param(lambda: torch.tensor(0.75, device="cuda"), 0.75, id="tensor_0d_cuda", marks=_CUDA),
    pytest.param(lambda: torch.tensor([4.0]), 4.0, id="tensor_1_element"),
    pytest.param(lambda: True, TypeError, id="bool"),
    pytest.param(lambda: "x", TypeError, id="str"),
    pytest.param(lambda: NotApplicableSample("no_mask"), NOT_APPLICABLE, id="not_applicable"),
    pytest.param(lambda: torch.ones(2, 2), TypeError, id="tensor_multi_element"),
]
