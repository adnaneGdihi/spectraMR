"""Vector Quantized VAE Package

This package contains implementations of Vector Quantized Variational
Autoencoders for learning discrete latent representations.
"""


from .quantizer import VQQuantizer
from .vqvae import VQVAE

__all__ = ["VQVAE", "VQQuantizer"]
