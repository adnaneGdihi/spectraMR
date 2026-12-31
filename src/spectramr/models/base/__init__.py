#!/usr/bin/env python3
"""Base Models Package
===================

This package contains base model classes and interfaces
following SOLID principles.
"""

from .base_model import BaseDiscriminator, BaseGenerator

__all__ = [
    "BaseDiscriminator",
    "BaseGenerator",
]
