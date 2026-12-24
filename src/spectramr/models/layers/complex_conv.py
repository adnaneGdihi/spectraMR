"""
Complex Convolution Layers.

Provides complex-valued 2D convolution operations optimized for performance using
fused kernels and block-matrix operations. Essential for processing MRI k-space data.
"""

import math
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.layers.circular_pad import circular_pad2d


def _interleaved_block(w_r: torch.Tensor, w_i: torch.Tensor, *, transpose: bool) -> torch.Tensor:
    """The complex block weight with its channels in interleaved [R1, I1, R2, I2, ...] order.

    Conv weight ``[Cout, Cin, k, k]``: entry ``[2o + a, 2i + b]`` is W_r, -W_i, W_i, W_r for
    (a, b) = (re, re), (re, im), (im, re), (im, im). A transposed-conv weight ``[Cin, Cout, k, k]``
    holds the transpose of that block. Same sums as the stacked block, in another channel order.
    """
    if transpose:
        rows = (torch.stack([w_r, w_i], dim=2), torch.stack([-w_i, w_r], dim=2))
    else:
        rows = (torch.stack([w_r, -w_i], dim=2), torch.stack([w_i, w_r], dim=2))
    block = torch.stack(rows, dim=1)  # [A, 2, B, 2, k, k]
    return block.reshape(2 * w_r.shape[0], 2 * w_r.shape[1], *w_r.shape[2:])


def _to_interleaved(real: torch.Tensor, imag: torch.Tensor) -> torch.Tensor:
    return torch.stack([real, imag], dim=2).flatten(1, 2)


def _interleaved_bias(b_r: torch.Tensor | None, b_i: torch.Tensor | None) -> torch.Tensor | None:
    return None if b_r is None else torch.stack([b_r, b_i], dim=1).flatten()


#: Assembled block weights by module, for the length of a ``fixed_complex_weights`` scope.
_FIXED_BLOCKS: ContextVar[dict[int, torch.Tensor] | None] = ContextVar(
    "fixed_complex_weights", default=None
)


@contextmanager
def fixed_complex_weights() -> Generator[None, None, None]:
    """Within the scope, each complex conv assembles its block weight once.

    For a sampling loop that calls one network many times with the same weights. The
    caller must not change any weight inside the scope. Calls that record a gradient
    ignore it. It holds about twice the network's complex-conv parameters until it closes.
    """
    token = _FIXED_BLOCKS.set({})
    try:
        yield
    finally:
        _FIXED_BLOCKS.reset(token)


def _block_weight(
    owner: nn.Module, w_r: torch.Tensor, w_i: torch.Tensor, *, transpose: bool
) -> torch.Tensor:
    # A compiled graph would guard on the memo's contents and recompile as it fills.
    blocks = None if torch.compiler.is_compiling() else _FIXED_BLOCKS.get()
    if blocks is None or torch.is_grad_enabled():
        return _interleaved_block(w_r, w_i, transpose=transpose)
    block = blocks.get(id(owner))
    if block is None:
        block = _interleaved_block(w_r, w_i, transpose=transpose)
        blocks[id(owner)] = block
    return block


class _GroupedLayoutMark:
    """Grouped complex convs carry a layout mark; a state dict without it predates the true complex conv."""

    def _mark_grouped_layout(self) -> None:
        if self.groups > 1:
            self.register_buffer("grouped_layout_version", torch.tensor(1))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if (
            self.groups > 1
            and prefix + "weight_real" in state_dict
            and prefix + "grouped_layout_version" not in state_dict
        ):
            raise RuntimeError(
                f"{prefix}weight_real: grouped complex conv (groups={self.groups}) checkpoint "
                "predates #5060, which made it a true complex conv; the same weights now compute "
                "a different function. Retrain or convert the checkpoint."
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class ComplexConv2d(_GroupedLayoutMark, nn.Module):
    """
    Complex-valued 2D Convolution optimized for arithmetic intensity.

    Performs convolution on complex inputs (real, imag) using a single fused kernel
    launch via block-matrix convolution:

    [Y_r]   [W_r  -W_i]   [X_r]
    [   ] = [         ] * [   ]
    [Y_i]   [W_i   W_r]   [X_i]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (
            kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        )
        self.stride = stride
        self.padding = (
            padding if padding_mode == "zeros" else 0
        )  # Use manual padding for non-zero modes
        self.manual_padding = padding if padding_mode != "zeros" else None
        self.padding_mode = padding_mode
        self.dilation = dilation
        self.groups = groups

        # Define weights manually for block construction
        self.weight_real = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups, *self.kernel_size)
        )
        self.weight_imag = nn.Parameter(
            torch.Tensor(out_channels, in_channels // groups, *self.kernel_size)
        )

        if bias:
            self.bias_real = nn.Parameter(torch.Tensor(out_channels))
            self.bias_imag = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias_real", None)
            self.register_parameter("bias_imag", None)

        self._mark_grouped_layout()
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize as complex weights
        # Standard Kaiming init for complex numbers: scale by 1/sqrt(2)
        nn.init.kaiming_uniform_(self.weight_real, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.weight_imag, a=math.sqrt(5))
        with torch.no_grad():
            self.weight_real.div_(math.sqrt(2))
            self.weight_imag.div_(math.sqrt(2))

        if self.bias_real is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight_real)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias_real, -bound, bound)
            nn.init.uniform_(self.bias_imag, -bound, bound)

    def forward(
        self, input_real: torch.Tensor, input_imag: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """
        Forward pass using fused kernel."""
        # Interleaved [R1, I1, R2, I2, ...] runs as one conv whose weight carries the channel
        # order. Grouped convs always take it: in the stacked [real | imag] layout a group would
        # pair real channels of different complex channels, which is not a complex conv.
        if not torch.is_complex(input_real) and input_imag is None:
            return self._interleaved_conv(input_real)
        if self.groups > 1:
            if torch.is_complex(input_real):
                return self._interleaved_conv(_to_interleaved(input_real.real, input_real.imag))
            out = self._interleaved_conv(_to_interleaved(input_real, input_imag))
            return out[:, 0::2], out[:, 1::2]

        if torch.is_complex(input_real):
            cat_input = torch.cat([input_real.real, input_real.imag], dim=1)
            input_imag = None  # complex input returns the interleaved layout
        else:
            cat_input = torch.cat([input_real, input_imag], dim=1)
        return self._stacked_conv(self._pad(cat_input), input_imag)

    def _interleaved_conv(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            self._pad(x),
            _block_weight(self, self.weight_real, self.weight_imag, transpose=False),
            _interleaved_bias(self.bias_real, self.bias_imag),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        """Manual padding for the non-zero modes (circular, reflect, ...)."""
        if self.manual_padding is not None and self.manual_padding > 0:
            pad_amount = self.manual_padding
            if isinstance(pad_amount, int):
                pad_amount = (pad_amount, pad_amount, pad_amount, pad_amount)
            else:
                # Convert tuple (pad_h, pad_w) to (pad_left, pad_right, pad_top, pad_bottom)
                pad_amount = (
                    pad_amount[1],
                    pad_amount[1],
                    pad_amount[0],
                    pad_amount[0],
                )
            if self.padding_mode == "circular":
                return circular_pad2d(x, pad_amount)
            x = F.pad(x, pad_amount, mode=self.padding_mode)
        return x

    def _stacked_conv(self, cat_input: torch.Tensor, input_imag: torch.Tensor | None):
        """The [real | imag] stacked layout, for complex or split input with ``groups == 1``."""
        # 2. Construct Block Weight Matrix: [2*Cout, 2*Cin, K, K]
        # [W_r, -W_i]
        # [W_i,  W_r]
        w_row1 = torch.cat([self.weight_real, -self.weight_imag], dim=1)
        w_row2 = torch.cat([self.weight_imag, self.weight_real], dim=1)
        cat_weights = torch.cat([w_row1, w_row2], dim=0)

        # 3. Construct Bias: [2*Cout]
        if self.bias_real is not None:
            cat_bias = torch.cat([self.bias_real, self.bias_imag], dim=0)
        else:
            cat_bias = None

        # 4. Single Fused Convolution (use padding=0 if manual padding applied)
        out = F.conv2d(
            cat_input,
            cat_weights,
            cat_bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

        # 5. Return
        if input_imag is None:
            # Return interleaved for combined output path
            out_real = out[:, : self.out_channels, ...]
            out_imag = out[:, self.out_channels :, ...]
            # Use flatten(1, 2) for TorchScript compatibility instead of unpacking shape
            return torch.stack([out_real, out_imag], dim=2).flatten(1, 2)
        else:
            channels = out.shape[1] // 2
            return out[:, :channels, ...], out[:, channels:, ...]


class ComplexConvTranspose2d(_GroupedLayoutMark, nn.Module):
    """
    Complex-valued 2D Transposed Convolution.

    Performs transposed convolution (upsampling) on complex inputs.
    Uses block-matrix construction similar to ComplexConv2d but adapted for
    transposed convolution weight layout [In, Out, K, K].

    y_r = x_r *^T w_r - x_i *^T w_i
    y_i = x_r *^T w_i + x_i *^T w_r
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        output_padding: int | tuple[int, int] = 0,
        groups: int = 1,
        bias: bool = True,
        dilation: int | tuple[int, int] = 1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (
            kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        )
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.dilation = dilation

        # Weights for TransposeConv are [In, Out/groups, K, K]
        # We declare them this way to match PyTorch convention
        self.weight_real = nn.Parameter(
            torch.Tensor(in_channels, out_channels // groups, *self.kernel_size)
        )
        self.weight_imag = nn.Parameter(
            torch.Tensor(in_channels, out_channels // groups, *self.kernel_size)
        )

        if bias:
            self.bias_real = nn.Parameter(torch.Tensor(out_channels))
            self.bias_imag = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias_real", None)
            self.register_parameter("bias_imag", None)

        self._mark_grouped_layout()
        self.reset_parameters()

    def reset_parameters(self):
        # Scale for complex initialization
        nn.init.kaiming_uniform_(self.weight_real, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.weight_imag, a=math.sqrt(5))
        with torch.no_grad():
            self.weight_real.div_(math.sqrt(2))
            self.weight_imag.div_(math.sqrt(2))

        if self.bias_real is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight_real)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias_real, -bound, bound)
            nn.init.uniform_(self.bias_imag, -bound, bound)

    def forward(
        self, input_real: torch.Tensor, input_imag: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        if not torch.is_complex(input_real) and input_imag is None:
            return self._interleaved_conv(input_real)
        if self.groups > 1:  # see ComplexConv2d.forward
            if torch.is_complex(input_real):
                return self._interleaved_conv(_to_interleaved(input_real.real, input_real.imag))
            out = self._interleaved_conv(_to_interleaved(input_real, input_imag))
            return out[:, 0::2], out[:, 1::2]
        if torch.is_complex(input_real):
            cat_input = torch.cat([input_real.real, input_real.imag], dim=1)
            input_imag = None
        else:
            cat_input = torch.cat([input_real, input_imag], dim=1)

        # 2. Construct Block Weight Matrix for Transpose Conv: [2*Cin, 2*Cout, K, K]
        # Input Real (Row 1): Maps to Out Real (Wr) and Out Imag (Wi) -> [Wr, Wi]
        # Input Imag (Row 2): Maps to Out Real (-Wi) and Out Imag (Wr) -> [-Wi, Wr]

        # Note: dim=1 is Output Channel dimension in TransposeConv weights [In, Out, K, K]

        w_input_real = torch.cat([self.weight_real, self.weight_imag], dim=1)  # [Cin, 2*Cout]
        w_input_imag = torch.cat([-self.weight_imag, self.weight_real], dim=1)  # [Cin, 2*Cout]

        # Concatenate along dim=0 (Input Channel dimension)
        cat_weights = torch.cat([w_input_real, w_input_imag], dim=0)  # [2*Cin, 2*Cout]

        # 3. Construct Bias
        if self.bias_real is not None:
            cat_bias = torch.cat([self.bias_real, self.bias_imag], dim=0)
        else:
            cat_bias = None

        # 4. Convolution
        out = F.conv_transpose2d(
            cat_input,
            cat_weights,
            cat_bias,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.dilation,
        )

        # 5. Return
        if input_imag is None:
            # Return interleaved for combined output path
            out_real = out[:, : self.out_channels, ...]
            out_imag = out[:, self.out_channels :, ...]
            # Use flatten(1, 2) for TorchScript compatibility instead of unpacking shape
            return torch.stack([out_real, out_imag], dim=2).flatten(1, 2)
        else:
            channels = out.shape[1] // 2
            return out[:, :channels, ...], out[:, channels:, ...]

    def _interleaved_conv(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv_transpose2d(
            x,
            _block_weight(self, self.weight_real, self.weight_imag, transpose=True),
            _interleaved_bias(self.bias_real, self.bias_imag),
            self.stride,
            self.padding,
            self.output_padding,
            self.groups,
            self.dilation,
        )


class ComplexConv2dReflectPad(nn.Module):
    """
    Complex-valued 2D convolution with reflect padding to eliminate boundary ringing.

    Wraps ComplexConv2d while applying torch.nn.functional.pad with reflect mode
    before convolution. Eliminates Gibbs ringing artifacts that occur with zero-
    padding, which creates box artifacts in the Fourier domain.

    Reflect padding mirrors boundary values:
        Zero-pad (BAD):  [x, 0, 0, y] -> Fourier -> box artifact
        Reflect-pad:     [x, y, x, y] -> Fourier -> natural boundary

    Args:
        Same as ComplexConv2d, see that class for details.
        Note: padding parameter is interpreted as the amount of reflect padding
              to apply before convolution, NOT as Conv2d's padding parameter.

    Shape:
        - Input: (B, 2*C_in, H, W) complex stacked as real/imaginary
        - Output: (B, 2*C_out, H, W)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.reflect_padding = padding
        self.conv = ComplexConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,  # No padding in underlying conv; we apply padding explicitly
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(
        self, input_real: torch.Tensor, input_imag: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        """
        Forward pass with reflect padding.

        Args:
            input_real (torch.Tensor): Real component [B, C_in, H, W] or stacked [B, 2*C_in, H, W].
            input_imag (torch.Tensor): Imaginary component [B, C_in, H, W], or None if stacked.

        Returns:
            Same as ComplexConv2d.forward()."""
        # Convert padding to tuple if int
        if isinstance(self.reflect_padding, int):
            pad_tuple = (
                self.reflect_padding,
                self.reflect_padding,
                self.reflect_padding,
                self.reflect_padding,
            )
        else:
            # Assume (pad_h, pad_w) tuple
            pad_h, pad_w = self.reflect_padding
            pad_tuple = (pad_w, pad_w, pad_h, pad_h)  # (left, right, top, bottom)

        # Apply reflect padding
        padded_real = F.pad(input_real, pad_tuple, mode="reflect")
        if input_imag is not None:
            padded_imag = F.pad(input_imag, pad_tuple, mode="reflect")
        else:
            padded_imag = None

        # Convolution without additional padding
        return self.conv(padded_real, padded_imag)


class ComplexRepetitionFusion(nn.Module):
    """
    Learns to dynamically fuse multiple repetitions (NEX) in complex k-space
    without naively averaging them (which destroys independent phase distributions and noise realizations).
    """

    def __init__(self, num_physical_coils=4, num_repetitions=4):
        super().__init__()
        # 1x1 Complex Convolution across the Rep * Coil dimension
        # Maps [Reps * Coils] -> [Coils] without touching spatial kx, ky
        self.fusion = ComplexConv2d(
            in_channels=num_physical_coils * num_repetitions,
            out_channels=num_physical_coils,
            kernel_size=1,
            bias=False,
        )

    def forward(self, x_reps):
        """
        x_reps: [B_flat, Reps, Coils, Ky, Kx]"""
        B, R, C, Ky, Kx = x_reps.shape

        # 1. Flatten Repetitions and Coils into a single channel dimension
        # Shape: [B_flat, Reps * Coils, Ky, Kx]
        x_flat = x_reps.view(B, R * C, Ky, Kx)

        # 2. Learnable Temporal/NEX Fusion natively in k-space
        # Shape: [B_flat, Coils, Ky, Kx]
        x_optimal = self.fusion(x_flat)

        return x_optimal
