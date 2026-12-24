"""Regression: builder correctness fixes (2026-06-11 infrastructure audit).

* ``ModelBuilder`` read ``config.training.gan.discriminator`` directly, raising
  AttributeError whenever ``training.gan`` was set (the schema has no such
  field). Now uses getattr → safe no-op.
* ``LossBuilder`` built ``_fallback_registry_map`` but never consulted it, so a
  migrated config using a legacy alias (``edge``/``l2``/``ffl``/``dc``) whose
  registry twin is in the declarative lists was falsely rejected as unmigrated.
"""

from __future__ import annotations

import inspect
import re

from spectramr.infrastructure.training.builders import loss_builder as lb_mod
from spectramr.infrastructure.training.builders import model_builder as mb_mod


def test_model_builder_gan_discriminator_branch_uses_getattr():
    # The schema (GANSubConfigSchema) has no ``discriminator`` field, so direct
    # attribute access crashed. The fix must read it defensively.
    src = inspect.getsource(mb_mod)
    assert re.search(r'getattr\(\s*self\._config\.training\.gan,\s*"discriminator",\s*None\s*\)', src)
    assert "and self._config.training.gan.discriminator\n" not in src


def test_loss_builder_consults_fallback_registry_map():
    src = inspect.getsource(lb_mod.LossBuilder)
    # The previously-dead map must now translate before the membership check.
    assert "_fallback_registry_map.get(loss_name" in src
    assert "effective in self._losses" in src
