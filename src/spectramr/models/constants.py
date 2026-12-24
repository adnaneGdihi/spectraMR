"""Model Architecture Constants
=============================

Centralized definition of magic numbers used across model implementations.
This ensures consistency and easy experimentation with different architectures.

All constants follow UPPER_SNAKE_CASE naming convention.
"""

# ============================================================================
# Channel Progression Constants
# ============================================================================

# Standard channel progression for encoder-decoder architectures
DEFAULT_CHANNEL_PROGRESSION = [64, 128, 256, 512]

# ============================================================================
# VAE & Latent Space Constants
# ============================================================================

# Default latent dimension for VAE models
DEFAULT_VAE_LATENT_DIM = 256

# ============================================================================
# KAN (Kolmogorov-Arnold Network) Constants
# ============================================================================

# Default number of KAN wavelet bases
DEFAULT_KAN_NUM_BASES = 8

# Wavelet families supported by KAN layers
DEFAULT_WAVELET_FAMILY = "haar"

# Fourier KAN maximum frequency
DEFAULT_FOURIER_MAX_FREQUENCY = 1.0

# ============================================================================
# Bias Field & Field Simulation Constants
# ============================================================================

BIAS_FIELD_POLYNOMIAL_COEFFICIENTS = 10  # (order+1) * (order+2) / 2 for 2D

# Bias field value range (multiplicative factor)
BIAS_FIELD_MIN_VALUE = 0.3
BIAS_FIELD_MAX_VALUE = 3.0

# Gaussian smoothing kernel parameters
BIAS_FIELD_SMOOTHING_SIGMA = 2.0
BIAS_FIELD_SMOOTHING_KERNEL_SIZE = 7

# ============================================================================
# Spatial Dimensions & Pooling Constants
# ============================================================================

# Pooling stride for downsampling
DEFAULT_POOL_STRIDE = 2

# ============================================================================
# Diffusion Constants
# ============================================================================

# Default timesteps for diffusion models
DEFAULT_DIFFUSION_TIMESTEPS = 1000
