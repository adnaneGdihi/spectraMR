"""k-space crop and zero-pad with a Tukey taper."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class KSpaceCrop(nn.Module):
    """Downsamples spatial resolution by center-cropping frequencies in k-space."""

    def __init__(self, scale_factor: int = 2):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x: torch.Tensor, target_shape: tuple[int, int] | None = None) -> torch.Tensor:
        B, C, H, W = x.shape  # noqa: RUF059
        if target_shape is not None:
            new_H, new_W = target_shape  # noqa: N806
        else:
            new_H = H // self.scale_factor  # noqa: N806
            new_W = W // self.scale_factor  # noqa: N806

        if new_H == H and new_W == W:
            return x

        if new_H > H or new_W > W:
            raise ValueError(f"KSpaceCrop cannot increase size from ({H},{W}) to ({new_H},{new_W})")

        # fft2c puts DC at N // 2; keep it there ((H - new_H) // 2 is one short for H = 2 mod 4).
        start_h = H // 2 - new_H // 2
        start_w = W // 2 - new_W // 2

        # Due to norm="ortho", shrinking k-space size multiplies spatial amplitude by scale_factor.
        # We divide by scale_factor to preserve spatial amplitude variance.
        cropped = x[..., start_h : start_h + new_H, start_w : start_w + new_W]
        return cropped / self.scale_factor


class KSpacePad(nn.Module):
    """Upsamples spatial resolution by zero-padding high frequencies in k-space.

    Applies a smooth Tukey apodization window before zero-padding to prevent
    hard frequency-domain step functions that cause Sinc ringing artifacts
    (crosshair patterns) in the spatial domain.
    """

    def __init__(self, scale_factor: int = 2, taper_fraction: float = 0.3):
        super().__init__()
        self.scale_factor = scale_factor
        self.taper_fraction = taper_fraction
        self._windows: dict[tuple, torch.Tensor] = {}

    @staticmethod
    def _tukey_1d(N: int, alpha: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Generate 1D Tukey window: flat about DC with a cosine taper at the edges.

        alpha=0: rectangular (no taper), alpha=1: Hann window.
        """
        if N <= 1:
            return torch.ones(N, device=device, dtype=dtype)
        if alpha <= 0:
            return torch.ones(N, device=device, dtype=dtype)
        if alpha >= 1:
            return torch.hann_window(N, periodic=N % 2 == 0, device=device, dtype=dtype)

        width = int(alpha * N / 2)
        if width < 1:
            return torch.ones(N, device=device, dtype=dtype)

        # Tapered on the distance to DC (index N // 2, the fft2c centre), so +k and -k
        # weigh alike and the unpaired Nyquist sample of an even grid is zeroed.
        centre = N // 2
        index = torch.arange(N, device=device, dtype=dtype)
        to_edge = torch.minimum(index, 2 * centre - index)
        return 0.5 * (1 - torch.cos(torch.pi * (to_edge / width).clamp(max=1.0)))

    def forward(self, x: torch.Tensor, target_shape: tuple[int, int] | None = None) -> torch.Tensor:
        B, C, H, W = x.shape  # noqa: RUF059
        if target_shape is not None:
            new_H, new_W = target_shape  # noqa: N806
            current_scale = new_W / W
        else:
            new_H = H * self.scale_factor  # noqa: N806
            new_W = W * self.scale_factor  # noqa: N806
            current_scale = float(self.scale_factor)

        if new_H == H and new_W == W:
            return x

        if new_H < H or new_W < W:
            raise ValueError(f"KSpacePad cannot decrease size from ({H},{W}) to ({new_H},{new_W})")

        # Apply Tukey apodization BEFORE padding to smooth the crop boundary.
        # This prevents the hard rectangular step function that causes
        # 2D Sinc ringing (crosshair artifacts) in the spatial domain.
        # A power-of-two amplitude scale folds into the window exactly, saving a full pass.
        exact = math.frexp(current_scale)[0] == 0.5
        x = x * self._window(H, W, current_scale if exact else 1.0, x.device, x.dtype)

        pad_H_total = new_H - H  # noqa: N806
        pad_W_total = new_W - W  # noqa: N806

        # DC moves from H // 2 to new_H // 2, the fft2c centre of the padded grid.
        pad_top = new_H // 2 - H // 2
        pad_bottom = pad_H_total - pad_top
        pad_left = new_W // 2 - W // 2
        pad_right = pad_W_total - pad_left

        padded = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)

        # Due to norm="ortho", expanding k-space size divides spatial amplitude by scale_factor.
        # We multiply by scale_factor to preserve spatial amplitude variance.
        return padded if exact else padded * current_scale

    def _window(self, h: int, w: int, scale: float, device, dtype) -> torch.Tensor:
        """The ``[1, 1, H, W]`` Tukey window times ``scale``, built once per shape."""
        key = (h, w, scale, device, dtype)
        window = self._windows.get(key)
        if window is None:
            window_h = self._tukey_1d(h, self.taper_fraction, device, dtype)
            window_w = self._tukey_1d(w, self.taper_fraction, device, dtype)
            window = torch.outer(window_h, window_w).view(1, 1, h, w)
            if scale != 1.0:
                window = window * scale
            if not torch.is_inference_mode_enabled():  # an inference tensor cannot enter autograd later
                self._windows[key] = window
        return window
