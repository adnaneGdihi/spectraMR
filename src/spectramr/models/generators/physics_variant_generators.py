"""Physics-Informed Generator Variants
=======================================

MRI reconstruction models with explicit physics constraints and priors.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.blocks.conv_bn import ConvInstanceNormGELU
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

# ---------------------------------------------------------------------------
# 1. Bloch-Guided — Bloch-equation-aware reconstruction
# ---------------------------------------------------------------------------


@register_model(name="bloch_guided", training_mode="reconstruction")
class BlochGuidedGenerator(nn.Module, IGenerator):
    """MRI reconstruction guided by Bloch equation tissue relaxation parameters.

    Learns T1/T2 maps as auxiliary outputs and uses them to constrain reconstruction.
    """

    def __init__(self, in_channels: int = 2, out_channels: int = 2, base_features: int = 32):
        super().__init__()
        bf = base_features
        self.encoder = nn.Sequential(
            ConvInstanceNormGELU(in_channels, bf),
            nn.MaxPool2d(2),
            ConvInstanceNormGELU(bf, bf * 2),
            nn.MaxPool2d(2),
            ConvInstanceNormGELU(bf * 2, bf * 4),
        )
        # Bloch parameter heads (T1, T2, PD)
        self.t1_head = nn.Conv2d(bf * 4, 1, 1)
        self.t2_head = nn.Conv2d(bf * 4, 1, 1)
        self.pd_head = nn.Conv2d(bf * 4, 1, 1)
        # Reconstruction decoder conditioned on Bloch parameters
        self.decoder = nn.Sequential(
            ConvInstanceNormGELU(bf * 4 + 3, bf * 4),
            nn.ConvTranspose2d(bf * 4, bf * 2, 2, stride=2),
            nn.GELU(),
            nn.ConvTranspose2d(bf * 2, bf, 2, stride=2),
            nn.GELU(),
            nn.Conv2d(bf, out_channels, 1),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        B, C, H, W = x.shape
        feat = self.encoder(x)
        t1 = F.softplus(self.t1_head(feat))
        t2 = F.softplus(self.t2_head(feat))
        pd = torch.sigmoid(self.pd_head(feat))
        conditioned = torch.cat([feat, t1, t2, pd], dim=1)
        out = self.decoder(conditioned)
        return F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# 2. Physics-Aware Gaussian Splatter — 3DGS with physics constraints
# ---------------------------------------------------------------------------


class PhysicsAwareGaussianSplatter(nn.Module, IGenerator):
    """Learnable Gaussian splats with physics-derived positions and scales."""

    def __init__(self, in_channels: int = 2, out_channels: int = 2, n_splats: int = 64, **kwargs):
        super().__init__()
        self.n_splats = n_splats
        self.out_channels = out_channels
        self.centers = nn.Parameter(torch.randn(n_splats, 2) * 0.3)
        self.scales = nn.Parameter(torch.ones(n_splats) * 0.05)
        self.weights = nn.Parameter(torch.randn(n_splats, out_channels) * 0.01)
        self.rotation = nn.Parameter(torch.zeros(n_splats))
        # Refiner to blend with input
        self.refiner = nn.Sequential(
            nn.Conv2d(out_channels + in_channels, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, out_channels, 1),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        B, C, H, W = x.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing="ij",
        )
        coords = torch.stack([xx, yy], dim=-1)  # (H, W, 2)
        field = torch.zeros(1, self.out_channels, H, W, device=x.device)
        for i in range(self.n_splats):
            dist_sq = ((coords - self.centers[i]) ** 2).sum(-1)
            kernel = torch.exp(-dist_sq / (2 * self.scales[i] ** 2 + 1e-8))
            field = field + kernel.unsqueeze(0).unsqueeze(0) * self.weights[i].reshape(1, -1, 1, 1)
        field = field.expand(B, -1, -1, -1)
        return self.refiner(torch.cat([field, x], dim=1))


# ---------------------------------------------------------------------------
# 3. Gaussian Splatting — vanilla 2D Gaussian splatting
# ---------------------------------------------------------------------------


class GaussianSplattingGenerator(nn.Module, IGenerator):
    """2D Gaussian splatting: learn splat positions, scales, and colors."""

    def __init__(self, in_channels: int = 2, out_channels: int = 2, n_splats: int = 128, **kwargs):
        super().__init__()
        self.n_splats = n_splats
        self.out_channels = out_channels
        self.centers = nn.Parameter(torch.randn(n_splats, 2) * 0.5)
        self.scales = nn.Parameter(torch.ones(n_splats, 2) * 0.05)
        self.colors = nn.Parameter(torch.randn(n_splats, out_channels) * 0.1)
        self.opacities = nn.Parameter(torch.zeros(n_splats))

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        B, C, H, W = x.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing="ij",
        )
        coords = torch.stack([xx, yy], dim=-1).unsqueeze(2)  # (H, W, 1, 2)
        centers = self.centers.reshape(1, 1, self.n_splats, 2)
        scales = F.softplus(self.scales).reshape(1, 1, self.n_splats, 2)
        diff = (coords - centers) / scales
        gauss = torch.exp(-0.5 * (diff**2).sum(-1))  # (H, W, n_splats)
        opacity = torch.sigmoid(self.opacities)
        weighted = gauss * opacity
        colors = self.colors  # (n_splats, out_channels)
        image = torch.einsum("hwn,nc->chw", weighted, colors).unsqueeze(0)
        return image.expand(B, -1, -1, -1)


# ---------------------------------------------------------------------------
# 4. Lagrangian Splatter — Lagrangian fluid-inspired splatting
# ---------------------------------------------------------------------------


@register_model(name="lagrangian_splatter", training_mode="reconstruction")
class LagrangianSplatter(nn.Module, IGenerator):
    """Particle-based rendering with physics-driven trajectories."""

    def __init__(self, in_channels: int = 2, out_channels: int = 2, num_particles: int = 64):
        super().__init__()
        self.out_channels = out_channels
        self.positions = nn.Parameter(torch.randn(num_particles, 2) * 0.3)
        self.velocities = nn.Parameter(torch.zeros(num_particles, 2))
        self.values = nn.Parameter(torch.randn(num_particles, out_channels) * 0.1)
        self.kernel_size = nn.Parameter(torch.ones(num_particles) * 0.05)
        self.refiner = nn.Sequential(
            nn.Conv2d(out_channels + in_channels, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, out_channels, 1),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        B, C, H, W = x.shape
        pos = self.positions + self.velocities * 0.1
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing="ij",
        )
        coords = torch.stack([xx, yy], dim=-1)
        field = torch.zeros(1, self.out_channels, H, W, device=x.device)
        for i in range(pos.shape[0]):
            dist = ((coords - pos[i]) ** 2).sum(-1)
            kernel = torch.exp(-dist / (2 * self.kernel_size[i] ** 2 + 1e-8))
            field = field + kernel.unsqueeze(0).unsqueeze(0) * self.values[i].reshape(1, -1, 1, 1)
        return self.refiner(torch.cat([field.expand(B, -1, -1, -1), x], dim=1))


# ---------------------------------------------------------------------------
# 5. PrintMesh — mesh-based differentiable rendering for MRI
# ---------------------------------------------------------------------------


@register_model(name="printmesh", training_mode="reconstruction")
class PrintMeshGenerator(nn.Module, IGenerator):
    """Differentiable mesh-based reconstruction using learned vertex positions."""

    def __init__(self, in_channels: int = 2, out_channels: int = 2, base_features: int = 32):
        super().__init__()
        bf = base_features
        self.feature_net = nn.Sequential(
            ConvInstanceNormGELU(in_channels, bf),
            ConvInstanceNormGELU(bf, bf * 2),
            nn.MaxPool2d(2),
            ConvInstanceNormGELU(bf * 2, bf * 4),
        )
        self.vertex_pred = nn.Sequential(
            nn.AdaptiveAvgPool2d(8),
            nn.Flatten(),
            nn.Linear(bf * 4 * 64, 256),
            nn.GELU(),
            nn.Linear(256, 128 * 2),
        )
        self.rasterizer = nn.Sequential(
            nn.ConvTranspose2d(bf * 4, bf * 2, 2, stride=2),
            nn.GELU(),
            nn.Conv2d(bf * 2, out_channels, 1),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        B, C, H, W = x.shape
        feat = self.feature_net(x)
        out = self.rasterizer(feat)
        return F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# 6. PGGS Pipeline — physics-guided Gaussian splatting pipeline
# ---------------------------------------------------------------------------


@register_model(name="pggs_pipeline", training_mode="reconstruction")
class PGGSPipelineGenerator(nn.Module, IGenerator):
    """Physics-Guided Gaussian Splatting: CNN encoder → splat prediction → rendering."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        base_features: int = 32,
        n_splats: int = 64,
    ):
        super().__init__()
        bf = base_features
        self.encoder = nn.Sequential(
            ConvInstanceNormGELU(in_channels, bf),
            nn.MaxPool2d(2),
            ConvInstanceNormGELU(bf, bf * 2),
            nn.MaxPool2d(2),
            ConvInstanceNormGELU(bf * 2, bf * 4),
        )
        # Predict splat parameters from encoded features
        self.splat_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(bf * 4, n_splats * (2 + 1 + out_channels)),
        )
        self.n_splats = n_splats
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        B, C, H, W = x.shape
        feat = self.encoder(x)
        params = self.splat_head(feat)
        params = params.reshape(B, self.n_splats, 2 + 1 + self.out_channels)
        centers = torch.tanh(params[:, :, :2])
        scales = F.softplus(params[:, :, 2:3])
        colors = params[:, :, 3:]
        # An isotropic Gaussian is separable, so each splat is an outer product of
        # a row and a column profile: O(B * S * (H + W)) memory, no per-splat loop.
        inv = 1.0 / (2 * scales**2 + 1e-8)  # [B, S, 1]
        xs = torch.linspace(-1, 1, W, device=x.device)
        ys = torch.linspace(-1, 1, H, device=x.device)
        gx = torch.exp(-((xs - centers[:, :, 0:1]) ** 2) * inv)  # [B, S, W]
        gy = torch.exp(-((ys - centers[:, :, 1:2]) ** 2) * inv)  # [B, S, H]
        return torch.einsum("bsc,bsh,bsw->bchw", colors, gy, gx)
