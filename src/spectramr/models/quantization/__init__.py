"""Quantization and pinned-precision primitives (SPEC-LIFECYCLE-001 Q1/Q2/Q3/Q4/Q7).

Importing the package registers the built-in quant rules (``rules``); the model-registry walk
lists it so a cold ``populate_model_registry`` reaches it.
"""

from spectramr.models.quantization import rules  # noqa: F401  (fires the built-in registrations)
