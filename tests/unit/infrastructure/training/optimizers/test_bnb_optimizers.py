"""bitsandbytes is imported when an 8-bit optimizer is built, not when it is registered.

The optimizer registry imports this module on every launch, and importing
bitsandbytes there cost ~1-1.5 s whether or not the arm used it. The subprocess
checks run in a clean interpreter because sibling tests may already have imported it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest
import torch
from torch import nn

from spectramr.infrastructure.training.optimizer_registry import OptimizerRegistry

pytestmark = pytest.mark.unit


def _run(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    env.setdefault("SPECTRAMR_SUPPRESS_CLINICAL_WARNING", "1")
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )


def test_registration_does_not_import_bitsandbytes() -> None:
    result = _run(
        """
        import sys
        from spectramr.infrastructure.training.optimizer_registry import OptimizerRegistry

        assert OptimizerRegistry.get('adam8bit') is not None
        assert OptimizerRegistry.get('adamw8bit') is not None
        assert 'bitsandbytes' not in sys.modules, 'registration imported bitsandbytes'
        from spectramr.infrastructure.training.optimizers import bnb_optimizers
        assert bnb_optimizers.HAVE_BITSANDBYTES is None
        print('OK')
        """
    )
    assert result.returncode == 0, result.stderr


def test_missing_bitsandbytes_raises_the_install_hint_at_construction() -> None:
    result = _run(
        """
        import sys
        sys.modules['bitsandbytes'] = None  # `import bitsandbytes` now raises ImportError
        import torch
        from spectramr.infrastructure.training.optimizer_registry import create_optimizer

        for name in ('adam8bit', 'adamw8bit'):
            try:
                create_optimizer(name, [torch.nn.Parameter(torch.zeros(2))], lr=1e-3)
            except ImportError as exc:
                message = str(exc)
                assert name in message and 'pip install' in message, message
                assert 'Refusing to fall back' in message, message
            else:
                raise AssertionError(f'{name} was built without bitsandbytes')
        print('OK')
        """
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("name", "bnb_name"), [("adam8bit", "Adam8bit"), ("adamw8bit", "AdamW8bit")]
)
def test_construction_builds_the_bitsandbytes_optimizer(name: str, bnb_name: str) -> None:
    bnb = pytest.importorskip("bitsandbytes")
    cls = OptimizerRegistry.get(name)
    bnb_cls = getattr(bnb.optim, bnb_name)
    kwargs = {"lr": 1e-3, "betas": (0.9, 0.99), "weight_decay": 0.01}

    opt = cls([nn.Parameter(torch.zeros(4096))], **kwargs)
    reference = bnb_cls([nn.Parameter(torch.zeros(4096))], **kwargs)

    assert isinstance(opt, bnb_cls)
    assert type(opt) is bnb_cls
    assert opt.defaults == reference.defaults
    with pytest.raises(TypeError):
        cls([nn.Parameter(torch.zeros(2))], 1e-3)  # keyword-only, as before


def test_the_built_optimizer_pickles_and_deep_copies() -> None:
    pytest.importorskip("bitsandbytes")
    import copy
    import pickle

    cls = OptimizerRegistry.get("adamw8bit")
    opt = cls([nn.Parameter(torch.zeros(4096))], lr=1e-3)
    for clone in (pickle.loads(pickle.dumps(opt)), copy.deepcopy(opt)):
        assert type(clone) is type(opt)
        assert type(clone).__module__.startswith("bitsandbytes")
        assert clone.param_groups[0]["lr"] == opt.param_groups[0]["lr"]
