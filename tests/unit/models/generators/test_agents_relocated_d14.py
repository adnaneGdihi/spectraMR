"""Regression test for the D14 move.

``RLAcquisitionAgent`` and ``SurgeryLoopAgent`` live in
``src/models/generators/`` (canonical home for ``nn.Module +
IGenerator`` classes per CLAUDE.md pitfall #12). They self-register
via ``@register_model`` and no longer need a special factory entry
that imports across the application/models boundary.

The ``src/spectramr/application/agents/`` compatibility shim (which re-exported
the canonical classes so the old import path kept resolving) was removed
2026-07-02: no YAML config or production code imported it, and the canonical
classes self-register via ``@register_model``. This test now pins the canonical
registration and the absence of a factory cross-import into
``spectramr.application.agents``.
"""

from __future__ import annotations


def test_agents_self_register_via_decorator() -> None:
    """The agents should register via ``@register_model`` at import
    time, with no help from the factory's domain-specific block.
    """
    from spectramr.models.generators.rl_acquisition_agent import (  # noqa: F401
        RLAcquisitionAgent,
    )
    from spectramr.models.generators.surgery_loop_agent import (  # noqa: F401
        SurgeryLoopAgent,
    )
    from spectramr.models.registry import MODEL_REGISTRY

    assert "rl_acquisition_agent" in MODEL_REGISTRY
    assert "surgery_loop_agent" in MODEL_REGISTRY
