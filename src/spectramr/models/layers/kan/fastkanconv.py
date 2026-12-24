import torch
import torch.nn.functional as F
from torch import nn

from spectramr.core.volume_layout import fold_depth_into_batch, unfold_depth_from_batch
from spectramr.models.initialization import kan_layer


class PolynomialFunction(nn.Module):
    """PolynomialFunction class."""

    def __init__(self, degree: int = 3):
        super().__init__()
        self.degree = degree

    def forward(self, x):
        return torch.stack([x**i for i in range(self.degree)], dim=-1)

    @property
    def num_grids(self):
        return self.degree


class BSplineFunction(nn.Module):
    """BSplineFunction class."""

    def __init__(
        self,
        grid_min: float = -2.0,
        grid_max: float = 2.0,
        degree: int = 3,
        num_basis: int = 8,
    ):
        super().__init__()
        self.degree = degree
        self.num_basis = num_basis
        self.knots = torch.linspace(
            grid_min,
            grid_max,
            num_basis + degree + 1,
        )  # Uniform knots

    def basis_function(self, i, k, t):
        if k == 0:
            return ((self.knots[i] <= t) & (t < self.knots[i + 1])).float()
        left_num = (t - self.knots[i]) * self.basis_function(i, k - 1, t)
        left_den = self.knots[i + k] - self.knots[i]
        left = left_num / left_den if left_den != 0 else torch.zeros_like(left_num)

        right_num = (self.knots[i + k + 1] - t) * self.basis_function(
            i + 1,
            k - 1,
            t,
        )
        right_den = self.knots[i + k + 1] - self.knots[i + 1]
        right = right_num / right_den if right_den != 0 else torch.zeros_like(right_num)

        return left + right

    def forward(self, x):
        # x = x.squeeze()  # Removed to support broadcasting for arbitrary shapes
        basis_functions = torch.stack(  # type: ignore
            [self.basis_function(i, self.degree, x) for i in range(self.num_basis)],
            dim=-1,
        )
        return basis_functions

    @property
    def num_grids(self):
        return self.num_basis


class ChebyshevFunction(nn.Module):
    """ChebyshevFunction class."""

    def __init__(self, degree: int = 4):
        super().__init__()
        self.degree = degree

    def forward(self, x):
        chebyshev_polynomials = [torch.ones_like(x), x]
        for _n in range(2, self.degree):
            chebyshev_polynomials.append(
                2 * x * chebyshev_polynomials[-1] - chebyshev_polynomials[-2],
            )
        return torch.stack(chebyshev_polynomials, dim=-1)

    @property
    def num_grids(self):
        return self.degree


class FourierBasisFunction(nn.Module):
    """FourierBasisFunction class."""

    def __init__(self, num_frequencies: int = 4, period: float = 1.0):
        super().__init__()
        assert num_frequencies % 2 == 0, "num_frequencies must be even"
        self.num_frequencies = num_frequencies
        self.period = nn.Parameter(torch.Tensor([period]), requires_grad=False)

    def forward(self, x):
        frequencies = torch.arange(1, self.num_frequencies // 2 + 1, device=x.device)
        sin_components = torch.sin(
            2 * torch.pi * frequencies * x[..., None] / self.period,
        )
        cos_components = torch.cos(
            2 * torch.pi * frequencies * x[..., None] / self.period,
        )
        basis_functions = torch.cat(  # type: ignore
            [sin_components, cos_components],
            dim=-1,
        )
        return basis_functions

    @property
    def num_grids(self):
        return self.num_frequencies


class RadialBasisFunction(nn.Module):
    """RadialBasisFunction class."""

    def __init__(
        self,
        grid_min: float = -2.0,
        grid_max: float = 2.0,
        num_grids: int = 4,
        denominator: float = None,
    ):
        super().__init__()
        grid = torch.linspace(grid_min, grid_max, num_grids)
        self.grid = torch.nn.Parameter(grid, requires_grad=False)
        self.denominator = denominator or (grid_max - grid_min) / (num_grids - 1)

    def forward(self, x):
        return torch.exp(-(((x[..., None] - self.grid) / self.denominator) ** 2))

    @property
    def num_grids(self):
        return len(self.grid)


@kan_layer
class SplineConv2D(nn.Conv2d):
    """SplineConv2D class."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        init_scale: float = 0.1,
        padding_mode: str = "zeros",
        **kw,
    ) -> None:
        self.init_scale = init_scale
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode,
            **kw,
        )

    def reset_parameters(self) -> None:
        """Truncated normal at ``init_scale``, zero bias.

        Drawn from a private generator: ``FastKANConvLayer`` re-initialises this
        weight straight after construction, so a draw from the global stream
        would only shift the seeded weights of every layer built after it.
        """
        nn.init.trunc_normal_(
            self.weight, mean=0.0, std=self.init_scale, generator=torch.Generator().manual_seed(0)
        )
        if self.bias is not None:
            nn.init.zeros_(self.bias)


@kan_layer
class FastKANConvLayer(nn.Module):
    """FastKANConvLayer class."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] | str = "same",
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        grid_min: float = -2.0,
        grid_max: float = 2.0,
        num_grids: int = 4,
        use_base_update: bool = True,
        base_activation=F.silu,
        spline_weight_init_scale: float = 0.1,
        padding_mode: str = "zeros",
        kan_type: str = "RBF",
        dropout=0.0,
    ) -> None:
        super().__init__()

        # Handle "same" padding
        if isinstance(padding, str) and padding == "same":
            if isinstance(kernel_size, int):
                padding = kernel_size // 2
            else:
                padding = tuple(k // 2 for k in kernel_size)

        if kan_type == "RBF":
            self.rbf = RadialBasisFunction(grid_min, grid_max, num_grids)
        elif kan_type == "Fourier":
            self.rbf = FourierBasisFunction(num_grids)
        elif kan_type == "Poly":
            self.rbf = PolynomialFunction(num_grids)
        elif kan_type == "Chebyshev":
            self.rbf = ChebyshevFunction(num_grids)
        elif kan_type == "BSpline":
            self.rbf = BSplineFunction(grid_min, grid_max, 3, num_grids)
        else:
            raise ValueError(
                f"Invalid kan_type: {kan_type}. Must be one of: RBF, Fourier, Poly, Chebyshev, BSpline"
            )

        self.spline_conv = SplineConv2D(
            in_channels * num_grids,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            spline_weight_init_scale,
            padding_mode,
        )

        self.use_base_update = use_base_update
        if use_base_update:
            self.base_activation = base_activation
            self.base_conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                dilation,
                groups,
                bias,
                padding_mode,
            )

        # Add layer normalization for input normalization before RBF
        self.layer_norm = nn.InstanceNorm2d(in_channels)

        # Initialize weights only for layers that exist
        conv_layers = [self.spline_conv]
        if use_base_update:
            conv_layers.append(self.base_conv)

        for conv_layer in conv_layers:
            # Initialize weights properly
            nn.init.kaiming_normal_(conv_layer.weight, nonlinearity="linear")
            if conv_layer.bias is not None:
                nn.init.zeros_(conv_layer.bias)

        self.dropout = None
        if dropout > 0:
            self.dropout = nn.Dropout2d(p=dropout)
        # nn.init.kaiming_normal_(self.base_conv.weight, nonlinearity='linear')  # Commented out - WeightInitializationManager will handle this
        # nn.init.kaiming_normal_(self.spline_conv.weight, nonlinearity='linear')
        # # Commented out - WeightInitializationManager will handle this

    def forward(self, x):
        # Handle 5D multi-coil/volumetric input: [B, C, H, W, D] → [B*D, C, H, W]
        original_shape = x.shape
        if x.ndim == 5:
            (x,), _ = fold_depth_into_batch(x)

        batch_size, channels, height, width = x.shape

        # Apply dropout first if specified
        if self.dropout is not None:
            x = self.dropout(x)

        # Apply layer normalization to normalize input before RBF
        x_norm = self.layer_norm(x)

        # Apply RBF globally using broadcasting (Vectorized)
        # Input: (B, C, H, W)
        # Output: (B, C, H, W, num_grids)
        x_rbf = self.rbf(x_norm)

        # Permute to: (batch, channels, num_grids, height, width)
        x_rbf = x_rbf.permute(0, 1, 4, 2, 3)

        # Flatten grids and channels: (batch, channels * num_grids, height, width)
        x_rbf = x_rbf.contiguous().view(batch_size, -1, height, width)

        # Apply spline convolution
        ret = self.spline_conv(x_rbf)

        if self.use_base_update:
            base = self.base_conv(self.base_activation(x))
            ret = ret + base

        # Restore 5D shape if input was 5D
        if len(original_shape) == 5:
            ret = unfold_depth_from_batch(ret, original_shape)

        return ret

    def update_grid_size(self, new_num_grids: int):
        """
        Update the grid size of the KAN layer (Spectral Continuation).
        Re-initializes the RBF/Basis functions and the Spline Convolution with new dimensions.
        """
        if self.rbf.num_grids == new_num_grids:
            return

        # 1. Update RBF/Basis Function
        if isinstance(self.rbf, RadialBasisFunction):
            # Preserve grid range
            grid_min = self.rbf.grid[0].item()
            grid_max = self.rbf.grid[-1].item()
            self.rbf = RadialBasisFunction(grid_min, grid_max, new_num_grids)
        elif isinstance(self.rbf, FourierBasisFunction):
            self.rbf = FourierBasisFunction(new_num_grids)
        elif isinstance(self.rbf, PolynomialFunction):
            self.rbf = PolynomialFunction(new_num_grids)
        elif isinstance(self.rbf, ChebyshevFunction):
            self.rbf = ChebyshevFunction(new_num_grids)
        elif isinstance(self.rbf, BSplineFunction):
            grid_min = self.rbf.knots[0].item()
            grid_max = self.rbf.knots[-1].item()
            self.rbf = BSplineFunction(grid_min, grid_max, self.rbf.degree, new_num_grids)

        # 2. Update Spline Convolution
        # Input channels for spline conv = in_channels * num_grids
        in_channels = (
            self.base_conv.in_channels if self.use_base_update else self.layer_norm.num_features
        )
        out_channels = self.spline_conv.out_channels

        new_in_channels_spline = in_channels * new_num_grids

        # Create new convolution provided it matches the old configuration
        new_spline_conv = SplineConv2D(
            new_in_channels_spline,
            out_channels,
            self.spline_conv.kernel_size,
            self.spline_conv.stride,
            self.spline_conv.padding,
            self.spline_conv.dilation,
            self.spline_conv.groups,
            self.spline_conv.bias is not None,
            self.spline_conv.init_scale,
            self.spline_conv.padding_mode,
        ).to(self.spline_conv.weight.device)

        # Initialize
        nn.init.kaiming_normal_(new_spline_conv.weight, nonlinearity="linear")
        if new_spline_conv.bias is not None:
            nn.init.zeros_(new_spline_conv.bias)

        self.spline_conv = new_spline_conv
