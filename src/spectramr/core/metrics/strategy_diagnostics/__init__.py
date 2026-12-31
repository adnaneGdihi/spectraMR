"""Diagnostics that training strategies compute from their own tensors.

Every class here is ``strategy_only``: its arguments are not the validation
``(prediction, target)`` pair, so a strategy calls it through
``registry.shared_metric`` and a config metrics list cannot name it.
"""
